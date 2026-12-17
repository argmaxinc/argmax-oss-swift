//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import Accelerate
import CoreML
import Foundation

public protocol LogitsFiltering {
    func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray
}

open class SuppressTokensFilter: LogitsFiltering {
    let suppressTokens: [Int]
    private let suppressTokenIndexes: [[Int]]

    public init(suppressTokens: [Int]) {
        self.suppressTokens = suppressTokens
        // Out-of-range ids are ignored by `fill`'s bounds check, including the
        // `-1` sentinel ("suppress the default non-speech tokens"), which is
        // not supported here.
        if suppressTokens.contains(where: { $0 < 0 }) {
            Logging.debug("SuppressTokensFilter: ignoring negative ids in suppressTokens; the -1 sentinel (suppress default non-speech tokens) is not supported")
        }
        self.suppressTokenIndexes = suppressTokens.map { [0, 0, $0] }
    }

    public func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray {
        logits.fill(indexes: suppressTokenIndexes, with: -FloatType.infinity)
        return logits
    }
}

open class SuppressBlankFilter: LogitsFiltering {
    let specialTokens: SpecialTokens
    let sampleBegin: Int
    private let suppressTokenIndexes: [[Int]]

    public init(
        specialTokens: SpecialTokens,
        sampleBegin: Int
    ) {
        self.specialTokens = specialTokens
        self.sampleBegin = sampleBegin
        self.suppressTokenIndexes = [
            [0, 0, specialTokens.whitespaceToken],
            [0, 0, specialTokens.endToken],
        ]
    }

    public func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray {
        guard tokens.count == sampleBegin else {
            return logits
        }
        logits.fill(indexes: suppressTokenIndexes, with: -FloatType.infinity)
        return logits
    }
}

/// Implementation based on https://github.com/openai/whisper/blob/master/whisper/decoding.py#L441
open class TimestampRulesFilter: LogitsFiltering {
    let specialTokens: SpecialTokens
    let sampleBegin: Int
    let maxInitialTimestampIndex: Int?
    let isModelMultilingual: Bool

    public init(
        specialTokens: SpecialTokens,
        sampleBegin: Int,
        maxInitialTimestampIndex: Int?,
        isModelMultilingual: Bool
    ) {
        self.specialTokens = specialTokens
        self.sampleBegin = sampleBegin
        self.maxInitialTimestampIndex = maxInitialTimestampIndex
        self.isModelMultilingual = isModelMultilingual
    }

    public func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray {
        guard let sampleBegin = sampleBegin(for: tokens),
              sampleBegin <= tokens.count
        else {
            // Early return if we are still prefilling the prompt
            return logits
        }

        // suppress <|notimestamps|> which is handled by `withoutTimestamps`
        logits.fill(indexes: [[0, 0, specialTokens.noTimestampsToken]], with: -FloatType.infinity)

        if tokens.count > sampleBegin {
            // timestamps have to appear in pairs, except directly before EOT; mask logits accordingly
            let sampledTokens = tokens[sampleBegin...]
            let lastWasTimestamp = sampledTokens.count >= 1 && sampledTokens.last! >= specialTokens.timeTokenBegin
            let penultimateWasTimestamp = sampledTokens.count < 2 || sampledTokens.dropLast().last! >= specialTokens.timeTokenBegin
            if lastWasTimestamp {
                if penultimateWasTimestamp {
                    // has to be non-timestamp
                    logits.fillLastDimension(indexes: specialTokens.timeTokenBegin..<logits.count, with: -FloatType.infinity)
                } else {
                    // cannot be normal text tokens
                    logits.fillLastDimension(indexes: 0..<specialTokens.endToken, with: -FloatType.infinity)
                }
            }

            let timestamps = sampledTokens.filter { $0 >= specialTokens.timeTokenBegin }
            if let lastTimestamp = timestamps.last {
                // timestamps shouldn't decrease; forbid timestamp tokens smaller than the last
                // also force each segment to have a nonzero length, to prevent infinite looping
                let timestampLast =
                    if lastWasTimestamp && !penultimateWasTimestamp {
                        lastTimestamp
                    } else {
                        lastTimestamp + 1
                    }
                logits.fillLastDimension(indexes: specialTokens.timeTokenBegin..<timestampLast, with: -FloatType.infinity)
            }
        }

        // Suppress timestamps later than maxInitialTimestamp after a prompt without a timestamp
        // Reference: https://github.com/openai/whisper/blob/ba3f3cd54b0e5b8ce1ab3de13e32122d0d5f98ab/whisper/decoding.py#L490
        let startTokens = [specialTokens.startOfTranscriptToken, specialTokens.transcribeToken, specialTokens.translateToken]
        if tokens.count == sampleBegin, let lastToken = tokens.last, startTokens.contains(lastToken), let maxInitialTimestampIndex {
            let firstSuppressedTimestamp = specialTokens.timeTokenBegin + max(0, maxInitialTimestampIndex) + 1
            if firstSuppressedTimestamp < logits.count {
                logits.fillLastDimension(indexes: firstSuppressedTimestamp..<logits.count, with: -FloatType.infinity)
            }
        }

        // if sum of probability over timestamps is above any other token, sample timestamp
        if sumOfProbabilityOverTimestampsIsAboveAnyOtherToken(logits: logits, timeTokenBegin: specialTokens.timeTokenBegin) {
            logits.fillLastDimension(indexes: 0..<specialTokens.timeTokenBegin, with: -FloatType.infinity)
        }
        return logits
    }

    private func sampleBegin(for tokens: [Int]) -> Int? {
        if isModelMultilingual {
            // NOTE: for multilingual model we don't want to suppress "<|transcribe|>" or "<|translate|>" tokens
            if let taskTokenIndex = tokens.firstIndex(where: { $0 == specialTokens.transcribeToken || $0 == specialTokens.translateToken }) {
                return max(taskTokenIndex + 1, sampleBegin)
            } else {
                return nil
            }
        } else {
            return sampleBegin
        }
    }

    private func sumOfProbabilityOverTimestampsIsAboveAnyOtherToken(logits: MLMultiArray, timeTokenBegin: Int) -> Bool {
        // Log-softmax subtracts the same constant from every logit, so comparing raw logits gives the same answer
        let scores = logits.toFloatArray()
        let timestampLogSumExp = Array(scores[timeTokenBegin...]).logSumExp()
        return timestampLogSumExp > vDSP.maximum(scores[..<timeTokenBegin])
    }
}

/// Allows only the transcribe and translate tokens at the position after a predicted language token
open class TaskTokenFilter: LogitsFiltering {
    let specialTokens: SpecialTokens
    let allLanguageTokens: Set<Int>
    let sampleBegin: Int

    public init(specialTokens: SpecialTokens, allLanguageTokens: Set<Int>, sampleBegin: Int) {
        self.specialTokens = specialTokens
        self.allLanguageTokens = allLanguageTokens
        self.sampleBegin = sampleBegin
    }

    public func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray {
        guard tokens.count == sampleBegin + 1, let lastToken = tokens.last, allLanguageTokens.contains(lastToken) else {
            return logits
        }
        let firstTaskToken = min(specialTokens.transcribeToken, specialTokens.translateToken)
        let lastTaskToken = max(specialTokens.transcribeToken, specialTokens.translateToken)
        logits.fillLastDimension(indexes: 0..<firstTaskToken, with: -FloatType.infinity)
        logits.fillLastDimension(indexes: (firstTaskToken + 1)..<lastTaskToken, with: -FloatType.infinity)
        logits.fillLastDimension(indexes: (lastTaskToken + 1)..<logits.count, with: -FloatType.infinity)
        return logits
    }
}

open class LanguageLogitsFilter: LogitsFiltering {
    let allLanguageTokens: Set<Int>
    let logitsDim: Int
    let sampleBegin: Int
    let nonLanguageTokenIndexes: [[Int]]

    public init(allLanguageTokens: Set<Int>, logitsDim: Int, sampleBegin: Int) {
        self.allLanguageTokens = allLanguageTokens
        self.logitsDim = logitsDim
        self.sampleBegin = sampleBegin
        self.nonLanguageTokenIndexes = LanguageLogitsFilter.getNonLanguageTokenIndexes(logitsDim: self.logitsDim, allLanguageTokens: self.allLanguageTokens)
    }

    /// Retain the logits that correspond to language tokens and suppress non-language tokens
    public func filterLogits(_ logits: MLMultiArray, withTokens tokens: [Int]) -> MLMultiArray {
        guard tokens.count >= sampleBegin else {
            return logits
        }
        logits.fill(indexes: nonLanguageTokenIndexes, with: -FloatType.infinity)
        return logits
    }

    private static func getNonLanguageTokenIndexes(logitsDim: Int, allLanguageTokens: Set<Int>) -> [[Int]] {
        var indexes: [[Int]] = []
        for i in 0..<logitsDim {
            if !allLanguageTokens.contains(i) {
                indexes.append([0, 0, i])
            }
        }
        return indexes
    }
}
