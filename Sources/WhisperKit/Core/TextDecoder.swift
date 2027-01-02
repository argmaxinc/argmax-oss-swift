//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import Accelerate
import ArgmaxCore
import CoreML

public protocol TextDecoderTensorType {}
public protocol TextDecoderInputType {}
public protocol TextDecoderOutputType {}
extension MLMultiArray: TextDecoderTensorType {}
extension MLMultiArray: TextDecoderInputType {}

public struct TextDecoderMLMultiArrayInputType: TextDecoderInputType {
    public var inputIds: MLMultiArray
    public var cacheLength: MLMultiArray
    public var keyCache: MLMultiArray
    public var valueCache: MLMultiArray
    public var kvCacheUpdateMask: MLMultiArray
    public var encoderOutputEmbeds: MLMultiArray
    public var decoderKeyPaddingMask: MLMultiArray

    public init(
        inputIds: MLMultiArray,
        cacheLength: MLMultiArray,
        keyCache: MLMultiArray,
        valueCache: MLMultiArray,
        kvCacheUpdateMask: MLMultiArray,
        encoderOutputEmbeds: MLMultiArray,
        decoderKeyPaddingMask: MLMultiArray
    ) {
        self.inputIds = inputIds
        self.cacheLength = cacheLength
        self.keyCache = keyCache
        self.valueCache = valueCache
        self.kvCacheUpdateMask = kvCacheUpdateMask
        self.encoderOutputEmbeds = encoderOutputEmbeds
        self.decoderKeyPaddingMask = decoderKeyPaddingMask
    }
}

public struct TextDecoderMLMultiArrayOutputType: TextDecoderOutputType {
    public var logits: MLMultiArray?
    public var cache: DecodingCache?

    public init(logits: MLMultiArray? = nil, cache: DecodingCache? = nil) {
        self.logits = logits
        self.cache = cache
    }
}

public protocol DecodingInputsType {
    var initialPrompt: [Int] { get set }
    var inputIds: MLMultiArray { get set }
    var cacheLength: MLMultiArray { get set }

    func reset(maxTokenContext: Int)
}

public protocol TextDecoding {
    var tokenizer: WhisperTokenizer? { get set }
    var isModelMultilingual: Bool { get set }
    var supportsWordTimestamps: Bool { get }
    var logitsSize: Int? { get }
    var logitsFilters: [any LogitsFiltering]? { get set }
    var kvCacheEmbedDim: Int? { get }
    var kvCacheMaxSequenceLength: Int? { get }
    var windowSize: Int? { get }
    var embedSize: Int? { get }

    func predictLogits(
        _ inputs: any TextDecoderInputType
    ) async throws -> TextDecoderOutputType?

    func prepareDecoderInputs(withPrompt initialPrompt: [Int]) throws -> any DecodingInputsType

    func prefillDecoderInputs(
        _ decoderInputs: any DecodingInputsType,
        withOptions options: DecodingOptions?
    ) async throws -> any DecodingInputsType

    func decodeText(
        from encoderOutput: any AudioEncoderOutputType,
        using decoderInputs: any DecodingInputsType,
        sampler tokenSampler: TokenSampling,
        options decoderOptions: DecodingOptions,
        callback: TranscriptionCallback?
    ) async throws -> DecodingResult

    func detectLanguage(
        from encoderOutput: any AudioEncoderOutputType,
        using decoderInputs: any DecodingInputsType,
        sampler tokenSampler: TokenSampling,
        options: DecodingOptions,
        temperature: FloatType
    ) async throws -> DecodingResult

    static func updateKVCache(
        keyTensor: MLMultiArray,
        keySlice: MLMultiArray,
        valueTensor: MLMultiArray,
        valueSlice: MLMultiArray,
        insertAtIndex index: Int
    )
}

public extension TextDecoding {

    func prepareDecoderInputs(withPrompt initialPrompt: [Int]) throws -> any DecodingInputsType {
        let tokenShape = [NSNumber(value: 1), NSNumber(value: initialPrompt.count)]

        // Initialize MLMultiArray for tokens
        let tokenMultiArray = try MLMultiArray(shape: tokenShape, dataType: .int32)

        // Assign token values to the MLMultiArray
        for (index, token) in initialPrompt.enumerated() {
            tokenMultiArray[index] = NSNumber(value: token)
        }

        guard let kvCacheEmbedDim = self.kvCacheEmbedDim else {
            throw WhisperError.prepareDecoderInputsFailed("Unable to determine kvCacheEmbedDim")
        }

        guard let kvCacheMaxSequenceLength = self.kvCacheMaxSequenceLength else {
            throw WhisperError.prepareDecoderInputsFailed("Unable to determine kvCacheMaxSequenceLength")
        }

        guard let encoderOutputDim = self.windowSize else {
            throw WhisperError.prepareDecoderInputsFailed("Unable to determine encoderOutputDim")
        }

        // Initialize each MLMultiArray
        let kvCacheEmbedDimValue = NSNumber(value: kvCacheEmbedDim)
        let kvCacheMaxSequenceLengthValue = NSNumber(value: kvCacheMaxSequenceLength)
        let encoderOutputDimValue = NSNumber(value: encoderOutputDim)

        let inputIds = try MLMultiArray(shape: [1], dataType: .int32, initialValue: Int32(0))
        let cacheLength = try MLMultiArray(shape: [1], dataType: .int32, initialValue: Int32(0))
        let keyCache = try MLMultiArray(shape: [1, kvCacheEmbedDimValue, 1, kvCacheMaxSequenceLengthValue], dataType: .float16, initialValue: FloatType(0))
        let valueCache = try MLMultiArray(shape: [1, kvCacheEmbedDimValue, 1, kvCacheMaxSequenceLengthValue], dataType: .float16, initialValue: FloatType(0))
        let alignmentWeights = try MLMultiArray(shape: [kvCacheMaxSequenceLengthValue, encoderOutputDimValue], dataType: .float16, initialValue: FloatType(0))
        let kvCacheUpdateMask = try MLMultiArray(shape: [1, kvCacheMaxSequenceLengthValue], dataType: .int32, initialValue: Int32(0))
        let decoderKeyPaddingMask = try MLMultiArray(shape: [1, kvCacheMaxSequenceLengthValue], dataType: .float16, initialValue: FloatType(-10000))

        // Initialize default masks
        kvCacheUpdateMask[0] = 1.0
        decoderKeyPaddingMask[0] = 0.0

        let decoderInputs = DecodingInputs(
            initialPrompt: initialPrompt,
            inputIds: inputIds,
            cacheLength: cacheLength,
            keyCache: keyCache,
            valueCache: valueCache,
            alignmentWeights: alignmentWeights,
            kvCacheUpdateMask: kvCacheUpdateMask,
            decoderKeyPaddingMask: decoderKeyPaddingMask
        )

        return decoderInputs
    }

    func prefillDecoderInputs(
        _ decoderInputs: any DecodingInputsType,
        withOptions options: DecodingOptions?
    ) async throws -> any DecodingInputsType {
        guard let tokenizer = tokenizer else {
            // Tokenizer required for prefill
            throw WhisperError.tokenizerUnavailable()
        }

        guard let prefilledDecoderInputs = decoderInputs as? DecodingInputs else {
            throw WhisperError.prepareDecoderInputsFailed("Unable to cast decoderInputs to DecodingInputs")
        }

        // Setup prefill tokens based on task and language
        var prefillTokens: [Int] = [tokenizer.specialTokens.startOfTranscriptToken] // SOT

        // Multilingual models require language and task tokens
        if let options = options {
            if isModelMultilingual {
                // Set languageToken
                let languageTokenString = "<|\(options.language ?? Constants.defaultLanguageCode)|>"
                let languageToken = tokenizer.convertTokenToId(languageTokenString) ?? tokenizer.specialTokens.englishToken
                prefillTokens.append(languageToken)

                // Set taskToken
                let taskTokenString = "<|\(options.task)|>"
                let taskToken = tokenizer.convertTokenToId(taskTokenString) ?? tokenizer.specialTokens.transcribeToken
                prefillTokens.append(taskToken)
            }

            // withoutTimestamps true in order to disable timestamps
            let timestampsToken = options.withoutTimestamps ? tokenizer.specialTokens.noTimestampsToken : tokenizer.specialTokens.timeTokenBegin
            prefillTokens.append(timestampsToken)

            // Add prompt tokens
            if let promptTokens = options.promptTokens {
                let maxPromptLen = (Constants.maxTokenContext / 2) - 1
                let trimmedPromptTokens = Array(promptTokens.suffix(maxPromptLen)).filter { $0 < tokenizer.specialTokens.specialTokenBegin }
                // If nothing is left after trimming, skip the prompt entirely.
                // A bare <|startofprev|> with no content tokens biases the model
                // toward ending the segment early.
                if !trimmedPromptTokens.isEmpty {
                    prefillTokens = [tokenizer.specialTokens.startOfPreviousToken] + trimmedPromptTokens + prefillTokens
                }
            }

            // Add prefix tokens
            if let prefixTokens = options.prefixTokens {
                // Cap prefix so combined prefill leaves room for at least one sampled token.
                let maxPrefixLen = min(Constants.maxTokenContext / 2, Constants.maxTokenContext - 2 - prefillTokens.count)
                let trimmedPrefixTokens = Array(prefixTokens.suffix(max(0, maxPrefixLen))).filter { $0 < tokenizer.specialTokens.specialTokenBegin }
                prefillTokens.append(contentsOf: trimmedPrefixTokens)
            }
        }

        prefilledDecoderInputs.initialPrompt = prefillTokens
        prefilledDecoderInputs.kvCacheUpdateMask[0] = 1.0
        prefilledDecoderInputs.decoderKeyPaddingMask[0] = 0.0

        return prefilledDecoderInputs
    }

    static func updateKVCache(keyTensor: MLMultiArray, keySlice: MLMultiArray,
                              valueTensor: MLMultiArray, valueSlice: MLMultiArray,
                              insertAtIndex index: Int)
    {
        let tensorShape = keyTensor.shape.map { $0.intValue }
        let sliceShape = keySlice.shape.map { $0.intValue }
        let sliceStrides = keySlice.strides.map { $0.intValue } // same for val
        let bytesPerSample = MemoryLayout<FloatType>.size

        keyTensor.withUnsafeMutableBytes { keyTensorPointer, keyTargetStrides in
            keySlice.withUnsafeBytes { keySlicePointer in
                valueTensor.withUnsafeMutableBytes { valueTensorPointer, valueTargetStrides in
                    valueSlice.withUnsafeBytes { valueSlicePointer in
                        // Hoist base addresses out of the parallel loop so they're
                        // computed once. Each iteration writes to a disjoint slice
                        // (offsets computed from j), so concurrent access is safe
                        // even though the pointer types aren't Sendable.
                        guard
                            let keyDestBaseAddress = keyTensorPointer.baseAddress,
                            let keySrcBaseAddress = keySlicePointer.baseAddress,
                            let valDestBaseAddress = valueTensorPointer.baseAddress,
                            let valSrcBaseAddress = valueSlicePointer.baseAddress
                        else { return }
                        nonisolated(unsafe) let keyDestBase = keyDestBaseAddress
                        nonisolated(unsafe) let keySrcBase = keySrcBaseAddress
                        nonisolated(unsafe) let valDestBase = valDestBaseAddress
                        nonisolated(unsafe) let valSrcBase = valSrcBaseAddress
                        // Assuming batch size is always 1
                        DispatchQueue.concurrentPerform(iterations: tensorShape[1]) { j in
                            // Slice size is 3 for prefill and 1 for decode loops
                            for k in 0..<sliceShape[3] {
                                // Equivalent to:
                                // `tensor[0, j, 0, k + index] = slice[0, j, 0, k + index]`
                                let keyDestIndex = j * keyTargetStrides[1] + (index + k) * keyTargetStrides[3]
                                let keyDest = keyDestBase + keyDestIndex * bytesPerSample

                                let keySliceIndex = j * sliceStrides[1] + k * sliceStrides[3]
                                let keySrc = keySrcBase + keySliceIndex * bytesPerSample
                                memcpy(keyDest, keySrc, bytesPerSample)

                                let valDestIndex = j * valueTargetStrides[1] + (index + k) * valueTargetStrides[3]
                                let valDest = valDestBase + valDestIndex * bytesPerSample

                                let valSliceIndex = j * sliceStrides[1] + k * sliceStrides[3]
                                let valSrc = valSrcBase + valSliceIndex * bytesPerSample
                                memcpy(valDest, valSrc, bytesPerSample)
                            }
                        }
                    }
                }
            }
        }
    }

    static func updateAlignmentWeights(
        alignmentTensor: MLMultiArray,
        alignmentSlice: MLMultiArray,
        insertAtIndex tokenIndex: Int
    ) {
        let tensorShape = alignmentTensor.shape.map { $0.intValue }
        let sliceStrides = alignmentSlice.strides.map { $0.intValue }
        let bytesPerSample = MemoryLayout<FloatType>.size

        alignmentTensor.withUnsafeMutableBytes { alignmentPointer, alignmentStrides in
            alignmentSlice.withUnsafeBytes { slicePointer in
                // Process each column
                for column in 0..<tensorShape[1] {
                    // Calculate source and destination indices
                    let destIndex = (tokenIndex + 1) * alignmentStrides[0] + column * alignmentStrides[1]
                    let sourceIndex = column * sliceStrides[1]

                    // Copy the weight value
                    let dest = alignmentPointer.baseAddress! + destIndex * bytesPerSample
                    let source = slicePointer.baseAddress! + sourceIndex * bytesPerSample
                    memcpy(dest, source, bytesPerSample)
                }
            }
        }
    }
}

open class TextDecoder: TextDecoding, WhisperMLModel {
    @Protected public var model: MLModel?
    public var tokenizer: WhisperTokenizer?
    public var isModelMultilingual: Bool = false
    public var logitsFilters: [any LogitsFiltering]? = []
    /// Runs up to four predictions at once by default on macOS, and two elsewhere.
    /// Core ML keeps an internal queue that lowers the QoS to default when this limit is exceeded, which can
    /// cause timeouts. `predictionQueue` keeps predictions within the limit to prevent priority inversion.
    /// Assign a new `ConcurrencyLimitedQueue` to change the limit.
    @Protected public var predictionQueue = ConcurrencyLimitedQueue(limit: TextDecoder.defaultPredictionLimit)
    /// The measured number of async predictions per model that Core ML runs at the caller's QoS.
    static var defaultPredictionLimit: Int {
        #if os(macOS) || targetEnvironment(macCatalyst)
        return 4
        #else
        return 2
        #endif
    }
    private var languageLogitsFilter: LanguageLogitsFilter?

    public init() {}

    public var supportsWordTimestamps: Bool {
        return ModelUtilities.getModelOutputDimension(model, named: "alignment_heads_weights", position: 0) != nil
    }

    public var logitsSize: Int? {
        return ModelUtilities.getModelOutputDimension(model, named: "logits", position: 2)
    }

    public var kvCacheEmbedDim: Int? {
        return ModelUtilities.getModelInputDimension(model, named: "key_cache", position: 1)
    }

    public var kvCacheMaxSequenceLength: Int? {
        return ModelUtilities.getModelInputDimension(model, named: "key_cache", position: 3)
    }

    public var windowSize: Int? {
        return ModelUtilities.getModelInputDimension(model, named: "encoder_output_embeds", position: 3)
    }

    public var embedSize: Int? {
        return ModelUtilities.getModelInputDimension(model, named: "encoder_output_embeds", position: 1)
    }

    public func unloadModel() {
        model = nil
        languageLogitsFilter = nil
    }

    func debugCaches(decoderInputs: DecodingInputs, tokenIndex: Int) {
        Logging.debug("--------------- DECODER INPUTS DEBUG ---------------")
        Logging.debug(
            String(
                format: "Cache Length: %2.0f Input Token: %4.0f",
                decoderInputs.cacheLength[0].floatValue,
                decoderInputs.inputIds[0].floatValue
            )
        )
        Logging.debug("Key Cache | Val Cache | Align Cache | Update Mask | Decoder Mask | Position")

        // First 4 positions only; alignment stride is hardcoded to 1500 frames.
        for i in 0..<4 {
            let formattedString = String(format: "%9.6f | %9.6f | %9.6f | %11.0f | %12.0f | %d",
                                         decoderInputs.keyCache[i].floatValue,
                                         decoderInputs.valueCache[i].floatValue,
                                         decoderInputs.alignmentWeights[i * 1500].floatValue,
                                         decoderInputs.kvCacheUpdateMask[i].floatValue,
                                         decoderInputs.decoderKeyPaddingMask[i].floatValue,
                                         i)
            Logging.debug(formattedString)
        }
    }

    public func predictLogits(
        _ inputs: TextDecoderInputType
    ) async throws -> TextDecoderOutputType? {
        guard let inputs = inputs as? TextDecoderMLMultiArrayInputType else {
            throw WhisperError.transcriptionFailed("Input must be TextDecoderMLMultiArrayInputType")
        }

        let result = try await predictLogits(
            inputIds: inputs.inputIds,
            cacheLength: inputs.cacheLength,
            keyCache: inputs.keyCache,
            valueCache: inputs.valueCache,
            kvCacheUpdateMask: inputs.kvCacheUpdateMask,
            encoderOutputEmbeds: inputs.encoderOutputEmbeds,
            decoderKeyPaddingMask: inputs.decoderKeyPaddingMask
        )

        return TextDecoderMLMultiArrayOutputType(logits: result?.logits, cache: result?.cache)
    }

    public func predictLogits(
        inputIds: MLMultiArray,
        cacheLength: MLMultiArray,
        keyCache: MLMultiArray,
        valueCache: MLMultiArray,
        kvCacheUpdateMask: MLMultiArray,
        encoderOutputEmbeds: MLMultiArray,
        decoderKeyPaddingMask: MLMultiArray
    ) async throws -> (logits: MLMultiArray?, cache: DecodingCache?)? {
        guard let model = model else {
            return nil
        }

        let modelInputs = TextDecoderInput(
            input_ids: inputIds,
            cache_length: cacheLength,
            key_cache: keyCache,
            value_cache: valueCache,
            kv_cache_update_mask: kvCacheUpdateMask,
            encoder_output_embeds: encoderOutputEmbeds,
            decoder_key_padding_mask: decoderKeyPaddingMask
        )

        try Task.checkCancellation()

        let outputFeatures = try await predictionQueue.run {
            try Task.checkCancellation()
            return try await model.asyncPrediction(from: modelInputs, options: MLPredictionOptions())
        }

        let output = TextDecoderOutput(features: outputFeatures)

        let logits = output.logits
        let cache = DecodingCache(
            keyCache: output.key_cache_updates,
            valueCache: output.value_cache_updates,
            alignmentWeights: output.alignment_heads_weights
        )

        return (logits, cache)
    }

    public func detectLanguage(
        from encoderOutput: any AudioEncoderOutputType,
        using decoderInputs: any DecodingInputsType,
        sampler tokenSampler: TokenSampling,
        options: DecodingOptions,
        temperature: FloatType
    ) async throws -> DecodingResult {
        // Predict logits for 1 iteration with sot
        // 1. LanguageLogitsFilter for only language tokens
        // 2. GreedyTokenSampler for most likely language
        guard let tokenizer = tokenizer else {
            // Tokenizer required for decoding
            throw WhisperError.tokenizerUnavailable()
        }
        guard let logitsSize = logitsSize else {
            throw WhisperError.modelsUnavailable("Failed to read logits size from model")
        }

        var timings = TranscriptionTimings()
        let currentTokens: [Int] = [tokenizer.specialTokens.startOfTranscriptToken]
        var logProbs: [Float] = [0.0]

        // Logits filters
        let languageLogitsFilter = self.languageLogitsFilter ?? LanguageLogitsFilter(
            allLanguageTokens: tokenizer.allLanguageTokens,
            logitsDim: logitsSize,
            sampleBegin: 0
        )
        self.languageLogitsFilter = languageLogitsFilter

        let tokenIndex = 0
        let prefillToken = currentTokens[tokenIndex]
        var nextToken = prefillToken

        // Set the current token as model input
        decoderInputs.inputIds[0] = NSNumber(value: nextToken)
        decoderInputs.cacheLength[0] = NSNumber(value: tokenIndex)

        // MARK: Decoding Inference

        // Predict next token
        let inferenceTime = Date()

        Logging.debug("Detecting language...")
        guard let encoderOutput = encoderOutput as? MLMultiArray else {
            throw WhisperError.prepareDecoderInputsFailed("Input must be MLMultiArray")
        }
        guard let decoderInputs = decoderInputs as? DecodingInputs else {
            throw WhisperError.prepareDecoderInputsFailed("DecodingInputsType must be DecodingInputs")
        }
        let predictedLogits = try await self.predictLogits(
            TextDecoderMLMultiArrayInputType(
                inputIds: decoderInputs.inputIds,
                cacheLength: decoderInputs.cacheLength,
                keyCache: decoderInputs.keyCache,
                valueCache: decoderInputs.valueCache,
                kvCacheUpdateMask: decoderInputs.kvCacheUpdateMask,
                encoderOutputEmbeds: encoderOutput,
                decoderKeyPaddingMask: decoderInputs.decoderKeyPaddingMask
            )
        ) as? TextDecoderMLMultiArrayOutputType

        guard let decoderLogits = predictedLogits?.logits else {
            Logging.error("Unable to decode logits")
            throw WhisperError.decodingLogitsFailed()
        }

        let decodingInferenceTime = Date().timeIntervalSince(inferenceTime)
        timings.decodingPredictions += decodingInferenceTime

        // MARK: Non-inference

        // Update predicted token as current
        let logits = languageLogitsFilter.filterLogits(decoderLogits, withTokens: currentTokens)

        // MARK: Sampling

        let samplingStartTime = Date()

        let sampleResult = await tokenSampler.update(tokens: currentTokens, logits: logits, logProbs: logProbs)

        guard let sampledToken = sampleResult.tokens.last else {
            throw WhisperError.decodingFailed("Token sampler returned no tokens")
        }
        nextToken = sampledToken
        logProbs = sampleResult.logProbs

        let samplingTime = Date().timeIntervalSince(samplingStartTime)
        timings.decodingSampling += samplingTime

        var languageProbs = [String: Float]()
        for (tokenIndex, token) in sampleResult.tokens.enumerated() {
            if tokenizer.allLanguageTokens.contains(token) {
                let language = tokenizer.decode(tokens: [token]).trimmingSpecialTokenCharacters()
                languageProbs[language] = sampleResult.logProbs[tokenIndex]
            }
        }

        let sampledLanguage = tokenizer.decode(tokens: [nextToken]).trimmingSpecialTokenCharacters()
        let detectedLanguage: String
        if Constants.languageCodes.contains(sampledLanguage) {
            detectedLanguage = sampledLanguage
            Logging.debug("Detected language: \(sampledLanguage)")
        } else {
            detectedLanguage = Constants.defaultLanguageCode
            Logging.error("Detected language \(sampledLanguage) is not supported, defaulting to \(Constants.defaultLanguageCode)")
        }
        return DecodingResult(
            language: detectedLanguage,
            languageProbs: languageProbs,
            tokens: [],
            tokenLogProbs: [],
            text: "",
            avgLogProb: 0.0,
            noSpeechProb: 0.0,
            temperature: 0.0,
            compressionRatio: 0.0,
            cache: nil,
            timings: timings,
            fallback: nil
        )
    }

    public func decodeText(
        from encoderOutput: any AudioEncoderOutputType,
        using decoderInputs: any DecodingInputsType,
        sampler tokenSampler: TokenSampling,
        options: DecodingOptions,
        callback: TranscriptionCallback? = nil
    ) async throws -> DecodingResult {
        try await decodeText(
            from: encoderOutput,
            using: decoderInputs,
            sampler: tokenSampler,
            options: options,
            callback: callback,
            earlyStopActor: EarlyStopActor()
        )
    }

    func decodeText(
        from encoderOutput: any AudioEncoderOutputType,
        using decoderInputs: any DecodingInputsType,
        sampler tokenSampler: TokenSampling,
        options: DecodingOptions,
        callback: TranscriptionCallback? = nil,
        earlyStopActor: EarlyStopActor
    ) async throws -> DecodingResult {
        guard let tokenizer else {
            // Tokenizer required for decoding
            throw WhisperError.tokenizerUnavailable()
        }

        guard let lastPromptToken = decoderInputs.initialPrompt.last else {
            throw WhisperError.prepareDecoderInputsFailed("Initial prompt must not be empty")
        }

        // Single loop variables
        var timings = TranscriptionTimings()
        let initialPromptIndex = decoderInputs.initialPrompt.count
        var currentTokens: [Int] = decoderInputs.initialPrompt
        var nextToken: Int = lastPromptToken
        var logProbs: [Float] = Array(repeating: 0, count: currentTokens.count)

        // Logits filters
        let logitsFilters = createLogitsFilters(options: options, initialPromptIndex: initialPromptIndex, tokenizer: tokenizer)

        // Alignment rows are read by a token's index in the segment (SegmentSeeker.addWordTimestamps),
        // and the segment is cut from <|startoftranscript|> when this loop finishes, so rows are
        // written from that token too. The <|startofprev|> and prompt tokens ahead of it have no row.
        let alignmentRowOffset = decoderInputs.initialPrompt.firstIndex(of: tokenizer.specialTokens.startOfTranscriptToken) ?? 0

        // MARK: Main loop

        // sampleLength counts sampled tokens only, not prefill steps.
        let loopCount = min(initialPromptIndex - 1 + options.sampleLength, Constants.maxTokenContext - 1)
        Logging.debug("Running main loop for a maximum of \(loopCount) iterations")
        var hasAlignment = false
        var isFirstTokenLogProbTooLow = false
        var noSpeechProb: Float = 0
        let windowUUID = UUID()
        await earlyStopActor.set(false, for: windowUUID)

        for tokenIndex in 0..<loopCount {
            let loopStart = Date()

            let isPrefill = tokenIndex < initialPromptIndex - 1 // Prefill stops at the last token of the initial prompt
            let isLastPrefillToken = tokenIndex == initialPromptIndex - 1
            let isFirstToken = tokenIndex == max(0, initialPromptIndex - 1)

            // Check if current index is part of the initial prompt
            if tokenIndex < initialPromptIndex {
                let isTimestampToken = currentTokens[tokenIndex] >= tokenizer.specialTokens.timeTokenBegin
                let modelPredictedTimestamp = nextToken >= tokenizer.specialTokens.timeTokenBegin

                // Force the token unless it's the last prefill token and both are timestamps
                if !(isLastPrefillToken && isTimestampToken && modelPredictedTimestamp) {
                    nextToken = currentTokens[tokenIndex]
                    Logging.debug("Forcing prompt tokenIndex: \(tokenIndex), token: \(nextToken), text: \(tokenizer.decode(tokens: [nextToken]))")
                } else {
                    // Last prefill was a timestamp but the model predicted a timestamp
                    currentTokens[tokenIndex] = nextToken
                    Logging.debug("Skipping prompt tokenIndex: \(tokenIndex), token: \(nextToken), text: \(tokenizer.decode(tokens: [nextToken]))")
                }
            }

            guard let decoderInputs = decoderInputs as? DecodingInputs else {
                throw WhisperError.prepareDecoderInputsFailed("DecodingInputsType must be DecodingInputs")
            }

            // Set the current token as model input
            decoderInputs.inputIds[0] = NSNumber(value: nextToken)
            decoderInputs.cacheLength[0] = NSNumber(value: tokenIndex)

            if tokenIndex <= 3 {
                debugCaches(decoderInputs: decoderInputs, tokenIndex: tokenIndex)
            }

            // MARK: Decoding Inference

            // Predict next token
            let inferenceTime = Date()

            guard let encoderOutput = encoderOutput as? MLMultiArray else {
                throw WhisperError.prepareDecoderInputsFailed("Input must be MLMultiArray")
            }
            let predictedLogits = try await self.predictLogits(
                TextDecoderMLMultiArrayInputType(
                    inputIds: decoderInputs.inputIds,
                    cacheLength: decoderInputs.cacheLength,
                    keyCache: decoderInputs.keyCache,
                    valueCache: decoderInputs.valueCache,
                    kvCacheUpdateMask: decoderInputs.kvCacheUpdateMask,
                    encoderOutputEmbeds: encoderOutput,
                    decoderKeyPaddingMask: decoderInputs.decoderKeyPaddingMask
                )
            ) as? TextDecoderMLMultiArrayOutputType

            guard let decoderOutput = predictedLogits, var logits = decoderOutput.logits else {
                throw WhisperError.decodingLogitsFailed("Unable to decode logits")
            }

            let decodingInferenceTime = Date().timeIntervalSince(inferenceTime)
            timings.decodingPredictions += decodingInferenceTime

            // MARK: Non-inference

            let nonInferenceStartTime = Date()

            // Read the no-speech probability from the unfiltered logits after the start-of-transcript token
            // Reference: https://github.com/openai/whisper/blob/ba3f3cd54b0e5b8ce1ab3de13e32122d0d5f98ab/whisper/decoding.py#L692
            if tokenIndex < initialPromptIndex, nextToken == tokenizer.specialTokens.startOfTranscriptToken {
                noSpeechProb = logits.softmaxProbability(of: tokenizer.specialTokens.noSpeechToken)
            }

            // Update predicted token as current
            for filter in logitsFilters {
                logits = filter.filterLogits(logits, withTokens: currentTokens)
            }

            // Suppress timestamps later than maxInitialTimestamp when the prompt ends with a timestamp
            // Reference: https://github.com/openai/whisper/blob/ba3f3cd54b0e5b8ce1ab3de13e32122d0d5f98ab/whisper/decoding.py#L490
            if tokenIndex == initialPromptIndex - 2,
               let maxInitialTimestamp = options.maxInitialTimestamp,
               currentTokens[initialPromptIndex - 1] >= tokenizer.specialTokens.timeTokenBegin
            {
                let maxInitialTimestampIndex = Int(maxInitialTimestamp / WhisperKit.secondsPerTimeToken)
                let firstSuppressedTimestamp = tokenizer.specialTokens.timeTokenBegin + max(0, maxInitialTimestampIndex) + 1
                if firstSuppressedTimestamp < logits.count {
                    logits.fillLastDimension(indexes: firstSuppressedTimestamp..<logits.count, with: -FloatType.infinity)
                }
            }

            let filteringTime = Date().timeIntervalSince(nonInferenceStartTime)
            timings.decodingFiltering += filteringTime

            // MARK: Sampling

            let samplingStartTime = Date()

            let sampleResult = await tokenSampler.update(tokens: currentTokens, logits: logits, logProbs: logProbs)

            guard let sampledToken = sampleResult.tokens.last, let nextTokenLogProb = sampleResult.logProbs.last else {
                throw WhisperError.decodingFailed("Token sampler returned no tokens or log probabilities")
            }
            nextToken = sampledToken

            Logging.debug("Predicted next tokenIndex: \(tokenIndex + 1), token: \(nextToken), text: \(tokenizer.decode(tokens: [nextToken]))")

            let samplingTime = Date().timeIntervalSince(samplingStartTime)
            timings.decodingSampling += samplingTime

            isFirstTokenLogProbTooLow =
                if isFirstToken, let firstTokenLogProbThreshold = options.firstTokenLogProbThreshold, nextTokenLogProb < firstTokenLogProbThreshold {
                    true
                } else {
                    false
                }
            // Ignore an EOT sampled while the prompt is still being force-fed: that
            // prediction is discarded anyway, and stopping on it would return an empty
            // transcription. An EOT sampled at or after the last prefill token is a
            // real prediction and ends the segment as usual.
            let isSegmentCompleted =
                (sampleResult.completed && !isPrefill) ||
                currentTokens.count >= Constants.maxTokenContext - 1 ||
                isFirstTokenLogProbTooLow

            // Found the next token, store it
            if !isPrefill, !isSegmentCompleted || sampleResult.completed {
                currentTokens.append(nextToken)
                logProbs.append(nextTokenLogProb)
            }

            if isSegmentCompleted {
                // Completed segment, stop the loop
                timings.decodingNonPrediction += Date().timeIntervalSince(nonInferenceStartTime)
                timings.decodingLoop += Date().timeIntervalSince(loopStart)
                timings.totalDecodingLoops += 1
                break
            } else {
                // MARK: KV Caching

                // Update KV cache for this token
                guard let decoderCache = decoderOutput.cache,
                      let newKeyCache = decoderCache.keyCache,
                      let newValueCache = decoderCache.valueCache
                else {
                    fatalError("Invalid model output")
                }

                // tensor: [1, kvCacheEmbedDim, 1, kvCacheMaxSequenceLength], slice: [1, kvCacheEmbedDim, 1, 1]
                let kvStartTime = Date()
                TextDecoder.updateKVCache(keyTensor: decoderInputs.keyCache,
                                          keySlice: newKeyCache,
                                          valueTensor: decoderInputs.valueCache,
                                          valueSlice: newValueCache,
                                          insertAtIndex: tokenIndex)

                decoderInputs.decoderKeyPaddingMask[tokenIndex + 1] = 0

                decoderInputs.kvCacheUpdateMask[tokenIndex] = 0
                decoderInputs.kvCacheUpdateMask[tokenIndex + 1] = 1

                // Update alignment weights for token if present
                if let newAlignmentWeights = decoderOutput.cache?.alignmentWeights, tokenIndex >= alignmentRowOffset {
                    hasAlignment = true
                    TextDecoder.updateAlignmentWeights(
                        alignmentTensor: decoderInputs.alignmentWeights,
                        alignmentSlice: newAlignmentWeights,
                        insertAtIndex: tokenIndex - alignmentRowOffset
                    )
                }

                let kvTime = Date().timeIntervalSince(kvStartTime)
                timings.decodingKvCaching += kvTime
                timings.totalKVUpdateRuns += 1

                // Prepare results
                let wordTokens = currentTokens.filter { $0 < tokenizer.specialTokens.specialTokenBegin }
                let slicedTextTokens = options.skipSpecialTokens ? wordTokens : currentTokens
                let currentTranscript = tokenizer.decode(tokens: slicedTextTokens)
                let averageLogProb = logProbs.reduce(0, +) / Float(logProbs.count)
                let compressionRatio = TextUtilities.compressionRatio(of: currentTokens)

                let result = TranscriptionProgress(timings: timings, text: currentTranscript, tokens: currentTokens, avgLogprob: averageLogProb, compressionRatio: compressionRatio)

                // Call the callback if it is provided on a background thread
                if let callback = callback {
                    Task.detached(priority: .low) { [earlyStopActor] in
                        let shouldContinue = callback(result)
                        if let shouldContinue = shouldContinue, !shouldContinue, !isPrefill {
                            Logging.debug("Early stopping")
                            await earlyStopActor.set(true, for: windowUUID)
                        }
                    }
                }
            }

            timings.decodingNonPrediction += Date().timeIntervalSince(nonInferenceStartTime)
            timings.decodingLoop += Date().timeIntervalSince(loopStart)
            timings.totalDecodingLoops += 1

            if tokenIndex == 0 {
                Logging.debug("Found first token at: \(Date())")
                timings.firstTokenTime = CFAbsoluteTimeGetCurrent()
            }

            // Check if early stopping is triggered
            if await earlyStopActor.get(for: windowUUID) {
                break
            }
        }

        // Cleanup after loop completion
        if await earlyStopActor.remove(for: windowUUID) == nil {
            Logging.error("Early stop flag not found for window: \(windowUUID)")
        }

        var cache: DecodingCache?
        if let inputs = decoderInputs as? DecodingInputs {
            let textIndices = (initialPromptIndex..<currentTokens.count).filter { currentTokens[$0] < tokenizer.specialTokens.specialTokenBegin }
            if options.noSpeechThreshold != nil, hasAlignment, let firstTextIndex = textIndices.first,
               isTextWithoutSpeech(
                   noSpeechProb: noSpeechProb,
                   firstTextLogProb: logProbs[firstTextIndex],
                   alignmentWeights: inputs.alignmentWeights,
                   rows: textIndices.map { $0 - alignmentRowOffset }
               )
            {
                Logging.debug("Dropping hallucinated text: \(tokenizer.decode(tokens: textIndices.map { currentTokens[$0] }))")
                currentTokens.removeSubrange(initialPromptIndex...)
                logProbs.removeSubrange(initialPromptIndex...)
            }

            cache = DecodingCache(
                keyCache: inputs.keyCache,
                valueCache: inputs.valueCache,
                alignmentWeights: hasAlignment ? inputs.alignmentWeights : nil
            )
        }

        // NOTE:
        // While `currentTokens` and `logProbs` are usually the same length
        // `currentTokens` does not always contain an end of text token at the end (it is added by this finalize function),
        let finalSamplingResult = tokenSampler.finalize(tokens: currentTokens, logProbs: logProbs)
        let segmentTokens = finalSamplingResult.tokens
        let segmentLogProbs = finalSamplingResult.logProbs

        let startIndex = segmentTokens.firstIndex(of: tokenizer.specialTokens.startOfTranscriptToken) ?? 0
        let endIndex = segmentTokens.firstIndex(of: tokenizer.specialTokens.endToken) ?? segmentTokens.count
        let filteredTokens = Array(segmentTokens[startIndex...endIndex])
        let filteredLogProbs = Array(segmentLogProbs[startIndex...endIndex])

        // Only measure log probs of tokens that were sampled
        let sampledLogProbs = filteredLogProbs.dropFirst(max(0, initialPromptIndex - startIndex))
        let sumLogProbs = sampledLogProbs.reduce(0, +)
        let avgLogProbs = sampledLogProbs.isEmpty ? 0 : sumLogProbs / Float(sampledLogProbs.count)

        var tokenProbs = [[Int: Float]]()
        for (index, token) in filteredTokens.enumerated() {
            tokenProbs.append([token: filteredLogProbs[index]])
        }

        let wordTokens = filteredTokens.filter { $0 < tokenizer.specialTokens.specialTokenBegin }
        let finalCompressionRatio = TextUtilities.compressionRatio(of: wordTokens)

        var temperature = options.temperature
        if let sampler = tokenSampler as? GreedyTokenSampler {
            // Convert Float16 temperature to Float with 3 decimal places
            temperature = Float(sampler.temperature).rounded(3)
        }

        // If language is still nil here, check language can be inferred from tokens
        var language = options.language ?? Constants.defaultLanguageCode
        var languageProbs = [String: Float]()
        if options.language == nil {
            // Find the first token that is a recognized language token
            if let predictedLanguageIndex = filteredTokens.firstIndex(where: { tokenizer.allLanguageTokens.contains($0) }),
               predictedLanguageIndex < tokenProbs.count
            {
                let predictedLanguageToken = filteredTokens[predictedLanguageIndex]
                // Decode the predicted language token to get the language
                language = tokenizer.decode(tokens: [predictedLanguageToken]).trimmingSpecialTokenCharacters()

                // Fetch the corresponding probability for the predicted language
                let probsDict = tokenProbs[predictedLanguageIndex]
                languageProbs[language] = probsDict[predictedLanguageToken] ?? 0.0
            } else {
                // Set default values if no language token is found
                languageProbs[language] = 0.0
            }
        } else {
            // If language is provided, set the logprob to 0.0
            languageProbs[language] = 0.0
        }

        let transcript = tokenizer.decode(tokens: filteredTokens)

        Logging.debug("Completed window: \(transcript)")

        let decodingFallback = DecodingFallback(
            options: options,
            isFirstTokenLogProbTooLow: isFirstTokenLogProbTooLow,
            noSpeechProb: noSpeechProb,
            compressionRatio: finalCompressionRatio,
            avgLogProb: avgLogProbs
        )

        let decodingResult = DecodingResult(
            language: language,
            languageProbs: languageProbs,
            tokens: filteredTokens,
            tokenLogProbs: tokenProbs,
            text: transcript,
            avgLogProb: avgLogProbs,
            noSpeechProb: noSpeechProb,
            temperature: temperature,
            compressionRatio: finalCompressionRatio,
            cache: cache,
            timings: timings,
            fallback: decodingFallback
        )
        return decodingResult
    }
    
    /// Creates the filters that the decoder applies to the logits of each prediction.
    open func createLogitsFilters(
        options: DecodingOptions,
        initialPromptIndex: Int,
        tokenizer: WhisperTokenizer
    ) -> [any LogitsFiltering] {
        // Start with custom logits filters
        var allFilters: [any LogitsFiltering] = logitsFilters ?? []

        // Add built-in filters based on options
        if options.suppressBlank {
            allFilters.append(
                SuppressBlankFilter(
                    specialTokens: tokenizer.specialTokens,
                    // The first sampled token comes after the initial prompt
                    sampleBegin: initialPromptIndex
                )
            )
        }

        if !options.suppressTokens.isEmpty {
            let filteredSuppressTokens = options.suppressTokens.filter { $0 < tokenizer.specialTokens.specialTokenBegin }
            allFilters.append(SuppressTokensFilter(suppressTokens: filteredSuppressTokens))
        }

        if !options.usePrefillPrompt, isModelMultilingual {
            allFilters.append(
                TaskTokenFilter(
                    specialTokens: tokenizer.specialTokens,
                    allLanguageTokens: tokenizer.allLanguageTokens,
                    sampleBegin: initialPromptIndex
                )
            )
        }

        if !options.withoutTimestamps {
            let maxInitialTimestampIndex: Int? =
                if let maxInitialTimestamp = options.maxInitialTimestamp {
                    Int(maxInitialTimestamp / WhisperKit.secondsPerTimeToken)
                } else {
                    nil
                }
            allFilters.append(
                TimestampRulesFilter(
                    specialTokens: tokenizer.specialTokens,
                    sampleBegin: initialPromptIndex,
                    maxInitialTimestampIndex: maxInitialTimestampIndex,
                    isModelMultilingual: isModelMultilingual
                )
            )
        }
        
        return allFilters
    }

    /// Returns true if text was predicted during a likely silence.
    /// Identified when every text token is attending to the same audio as a previous token.
    open func isTextWithoutSpeech(noSpeechProb: Float, firstTextLogProb: Float, alignmentWeights: MLMultiArray, rows: [Int]) -> Bool {
        // firstTextLimit is the maximum log probability of the first text token
        // attentionLimit is the minimum attention, from 0 to 1, that each text token shares with the token before the text
        // firstTextLimit and attentionLimit are chosen heuristically
        let firstTextLimit: Float
        let attentionLimit: Float
        if noSpeechProb < 1e-6 {
            firstTextLimit = -1
            attentionLimit = 0.5
        } else {
            firstTextLimit = -1.5
            attentionLimit = 0.7
        }
        guard let firstRow = rows.first, firstRow > 0, firstTextLogProb < firstTextLimit else { return false }
        let columnCount = alignmentWeights.shape[1].intValue
        let rowStride = alignmentWeights.strides[0].intValue
        return alignmentWeights.withUnsafeBytes { bytes in
            let weights = bytes.bindMemory(to: FloatType.self)
            let startRow = (firstRow - 1) * rowStride
            return rows.allSatisfy { row in
                let sharedAttention = (0..<columnCount).reduce(Float(0)) { sum, column in
                    sum + Float(min(weights[row * rowStride + column], weights[startRow + column]))
                }
                return sharedAttention > attentionLimit
            }
        }
    }
}
