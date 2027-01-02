//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import CoreML
import Foundation
import os.lock
import XCTest

@testable import ArgmaxCore
@testable import WhisperKit

final class TextDecoderEarlyStopTests: XCTestCase {
    func testPublicDecodeTextDoesNotStoreEarlyStopActorOnDecoder() async throws {
        let (decoder, inputs, sampler, encoderOutput, options) = try await makeDecodingContext()
        let endToken = decoder.tokenizer!.specialTokens.endToken
        decoder.onPredict = { _, _ in .token(endToken) }

        let result = try await decoder.decodeText(
            from: encoderOutput,
            using: inputs,
            sampler: sampler,
            options: options
        )

        XCTAssertEqual(result.tokens.last, endToken)
        XCTAssertFalse(hasEarlyStopActorProperty(on: decoder))
    }

    func testThrownErrorReleasesEarlyStopActorWhileDecoderLives() async throws {
        let (decoder, inputs, sampler, encoderOutput, options) = try await makeDecodingContext()
        decoder.onPredict = { _, _ in .unloaded }

        weak var weakActor: EarlyStopActor?
        do {
            let actor = EarlyStopActor()
            weakActor = actor
            _ = try await decoder.decodeText(
                from: encoderOutput,
                using: inputs,
                sampler: sampler,
                options: options,
                earlyStopActor: actor
            )
            XCTFail("Expected decodingLogitsFailed")
        } catch let error as WhisperError {
            guard case .decodingLogitsFailed = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }

        let actorReleased = await waitForDeallocation { weakActor == nil }
        XCTAssertTrue(actorReleased)
        XCTAssertFalse(hasEarlyStopActorProperty(on: decoder))
    }

    func testTaskCancellationReleasesEarlyStopActorWhileDecoderLives() async throws {
        let (decoder, inputs, sampler, encoderOutput, options) = try await makeDecodingContext()
        let (enteredStream, enteredContinuation) = AsyncStream<Void>.makeStream()
        decoder.onPredict = { _, _ in
            enteredContinuation.yield()
            enteredContinuation.finish()
            try await Task.sleep(nanoseconds: 10_000_000_000)
            return .token(100)
        }

        let box = UncheckedSendableBox((decoder: decoder, inputs: inputs, sampler: sampler, encoderOutput: encoderOutput, options: options))
        let weakActor = WeakSendableWrapper<EarlyStopActor>(nil)
        let task = Task { () throws -> Void in
            let actor = EarlyStopActor()
            weakActor.value = actor
            _ = try await box.value.decoder.decodeText(
                from: box.value.encoderOutput,
                using: box.value.inputs,
                sampler: box.value.sampler,
                options: box.value.options,
                earlyStopActor: actor
            )
        }

        for await _ in enteredStream { break }
        task.cancel()

        do {
            try await task.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // Expected cancellation path
        }

        let actorReleased = await waitForDeallocation { weakActor.value == nil }
        XCTAssertTrue(actorReleased)
        XCTAssertFalse(hasEarlyStopActorProperty(on: decoder))
    }

    func testEarlyStopCallbackStillStopsDecodingAndReleasesActor() async throws {
        let (decoder, inputs, sampler, encoderOutput, options) = try await makeDecodingContext(sampleLength: 20)
        let prefillSteps = inputs.initialPrompt.count - 1
        let firstContentStep = prefillSteps
        let targetTokenCount = inputs.initialPrompt.count + 1
        let (callbackDoneStream, callbackDoneContinuation) = AsyncStream<Void>.makeStream()
        let stopRequested = OSAllocatedUnfairLock(initialState: false)
        let decoderBox = UncheckedSendableBox(decoder)

        decoder.onPredict = { callIndex, _ in
            // Cooperatively wait for the detached early-stop callback after the first content token so
            // the low-priority task can set `shouldStop = true` before the decode loop finishes.
            if callIndex == firstContentStep + 1 {
                for await _ in callbackDoneStream { break }
                try? await Task.sleep(nanoseconds: 20_000_000)
            } else if callIndex > firstContentStep + 1 {
                try? await Task.sleep(nanoseconds: 20_000_000)
            }
            return .token(100)
        }

        weak var weakActor: EarlyStopActor?
        let result: DecodingResult
        do {
            let actor = EarlyStopActor()
            weakActor = actor
            result = try await decoder.decodeText(
                from: encoderOutput,
                using: inputs,
                sampler: sampler,
                options: options,
                callback: { progress in
                    guard progress.tokens.count == targetTokenCount else {
                        return true
                    }
                    stopRequested.withLock { $0 = true }
                    defer {
                        callbackDoneContinuation.yield()
                        callbackDoneContinuation.finish()
                    }
                    return false
                },
                earlyStopActor: actor
            )
        }

        XCTAssertTrue(stopRequested.withLock { $0 })
        XCTAssertLessThan(
            decoderBox.value.predictionCount,
            prefillSteps + options.sampleLength,
            "Early stop should terminate decoding before sampleLength is exhausted"
        )
        XCTAssertFalse(result.tokens.isEmpty)
        let actorReleased = await waitForDeallocation { weakActor == nil }
        XCTAssertTrue(actorReleased)
    }

    func testDelayedCallbackAfterCompletionReleasesActorAndDoesNotAffectReuse() async throws {
        let (decoder, inputs, sampler, encoderOutput, options) = try await makeDecodingContext(sampleLength: 5)
        let endToken = decoder.tokenizer!.specialTokens.endToken
        let targetTokenCount = inputs.initialPrompt.count + 1
        let firstContentStep = inputs.initialPrompt.count - 1
        decoder.onPredict = { callIndex, _ in
            if callIndex == firstContentStep {
                return .token(100)
            }
            return .token(endToken)
        }

        let (callbackEnteredStream, callbackEnteredContinuation) = AsyncStream<Void>.makeStream()
        let allowCallbackToFinish = DispatchSemaphore(value: 0)
        let (callbackDoneStream, callbackDoneContinuation) = AsyncStream<Void>.makeStream()

        weak var weakActor: EarlyStopActor?
        let firstResult: DecodingResult
        do {
            let actor = EarlyStopActor()
            weakActor = actor
            firstResult = try await decoder.decodeText(
                from: encoderOutput,
                using: inputs,
                sampler: sampler,
                options: options,
                callback: { progress in
                    guard progress.tokens.count == targetTokenCount else {
                        return true
                    }
                    callbackEnteredContinuation.yield()
                    callbackEnteredContinuation.finish()
                    allowCallbackToFinish.wait()
                    defer {
                        callbackDoneContinuation.yield()
                        callbackDoneContinuation.finish()
                    }
                    return false
                },
                earlyStopActor: actor
            )
        }

        XCTAssertEqual(firstResult.tokens.last, endToken)
        for await _ in callbackEnteredStream { break }
        XCTAssertNotNil(weakActor, "Outstanding callback should keep its own decode's actor alive")

        allowCallbackToFinish.signal()
        for await _ in callbackDoneStream { break }
        let actorReleased = await waitForDeallocation { weakActor == nil }
        XCTAssertTrue(actorReleased)
        XCTAssertFalse(hasEarlyStopActorProperty(on: decoder))

        // Reuse the same decoder via the public entry point
        let secondInputs = try await makePreparedInputs(on: decoder, options: options)
        decoder.onPredict = { _, _ in .token(endToken) }
        let secondResult = try await decoder.decodeText(
            from: encoderOutput,
            using: secondInputs,
            sampler: sampler,
            options: options
        )
        XCTAssertEqual(secondResult.tokens.last, endToken)
    }

    func testConcurrentDecodesHaveIsolatedEarlyStopStateAndReleaseBothActors() async throws {
        let (decoder, inputsA, samplerA, _, options) = try await makeDecodingContext(sampleLength: 20)
        let inputsB = try await makePreparedInputs(on: decoder, options: options)
        let endToken = decoder.tokenizer!.specialTokens.endToken
        let samplerB = GreedyTokenSampler(temperature: 0, eotToken: endToken, decodingOptions: options)
        let prefillSteps = inputsA.initialPrompt.count - 1
        let targetTokenCount = inputsA.initialPrompt.count + 1

        // Use distinct content tokens and encoder output markers so each prediction identifies its stream.
        let tokenA = 101
        let tokenB = 102
        let markerA = 201
        let markerB = 202
        let encoderA = try MLMultiArray(shape: [1, 2, 1, 4], dataType: .float16, initialValue: FloatType(markerA))
        let encoderB = try MLMultiArray(shape: [1, 2, 1, 4], dataType: .float16, initialValue: FloatType(markerB))

        let (callbackADoneStream, callbackADoneContinuation) = AsyncStream<Void>.makeStream()
        let stepCounts = OSAllocatedUnfairLock(initialState: (a: 0, b: 0))

        decoder.onPredict = { _, input in
            guard let tensorInput = input as? TextDecoderMLMultiArrayInputType else {
                return .unloaded
            }
            let isStreamA = tensorInput.encoderOutputEmbeds[0].intValue == markerA
            let step = stepCounts.withLock { counts -> Int in
                if isStreamA {
                    defer { counts.a += 1 }
                    return counts.a
                } else {
                    defer { counts.b += 1 }
                    return counts.b
                }
            }

            if isStreamA {
                if step == prefillSteps + 1 {
                    for await _ in callbackADoneStream { break }
                    try? await Task.sleep(nanoseconds: 20_000_000)
                } else if step > prefillSteps + 1 {
                    try? await Task.sleep(nanoseconds: 20_000_000)
                }
                return .token(step >= prefillSteps + options.sampleLength - 1 ? endToken : tokenA)
            } else {
                return .token(step >= prefillSteps + 3 ? endToken : tokenB)
            }
        }

        let actorA = WeakSendableWrapper<EarlyStopActor>(nil)
        let actorB = WeakSendableWrapper<EarlyStopActor>(nil)
        let box = UncheckedSendableBox((
            decoder: decoder,
            inputsA: inputsA,
            inputsB: inputsB,
            encoderA: encoderA,
            encoderB: encoderB,
            samplerA: samplerA,
            samplerB: samplerB,
            options: options
        ))

        let (tokensA, tokensB) = try await withThrowingTaskGroup(of: (Bool, [Int]).self) { group in
            group.addTask {
                let actor = EarlyStopActor()
                actorA.value = actor
                let result = try await box.value.decoder.decodeText(
                    from: box.value.encoderA,
                    using: box.value.inputsA,
                    sampler: box.value.samplerA,
                    options: box.value.options,
                    callback: { progress in
                        guard progress.tokens.count == targetTokenCount else { return true }
                        defer {
                            callbackADoneContinuation.yield()
                            callbackADoneContinuation.finish()
                        }
                        return false
                    },
                    earlyStopActor: actor
                )
                return (true, result.tokens)
            }
            group.addTask {
                let actor = EarlyStopActor()
                actorB.value = actor
                let result = try await box.value.decoder.decodeText(
                    from: box.value.encoderB,
                    using: box.value.inputsB,
                    sampler: box.value.samplerB,
                    options: box.value.options,
                    callback: { _ in true },
                    earlyStopActor: actor
                )
                return (false, result.tokens)
            }

            var resA: [Int]?
            var resB: [Int]?
            for try await (isA, tokens) in group {
                if isA { resA = tokens } else { resB = tokens }
            }
            return (try XCTUnwrap(resA), try XCTUnwrap(resB))
        }

        let finalCounts = stepCounts.withLock { $0 }
        XCTAssertLessThan(finalCounts.a, prefillSteps + options.sampleLength, "Stream A should stop early")
        XCTAssertEqual(tokensB.last, endToken, "Stream B should complete normally despite Stream A stopping")
        XCTAssertEqual(tokensB.filter { $0 == tokenB }.count, 3)
        XCTAssertFalse(tokensA.isEmpty)
        let bothReleased = await waitForDeallocation { actorA.value == nil && actorB.value == nil }
        XCTAssertTrue(bothReleased)
    }

    // MARK: - Helpers

    private func makeDecodingContext(
        sampleLength: Int = 20
    ) async throws -> (
        decoder: ScriptedTextDecoder,
        inputs: any DecodingInputsType,
        sampler: GreedyTokenSampler,
        encoderOutput: MLMultiArray,
        options: DecodingOptions
    ) {
        let options = DecodingOptions(
            sampleLength: sampleLength,
            withoutTimestamps: true,
            maxInitialTimestamp: 1.0
        )
        let decoder = ScriptedTextDecoder()
        decoder.isModelMultilingual = true
        decoder.tokenizer = CustomTokenizer(specialTokenBegin: 1000)

        let inputs = try await makePreparedInputs(on: decoder, options: options)
        let sampler = GreedyTokenSampler(
            temperature: 0,
            eotToken: decoder.tokenizer!.specialTokens.endToken,
            decodingOptions: options
        )
        let encoderOutput = try MLMultiArray(shape: [1, 2, 1, 4], dataType: .float16, initialValue: FloatType(0))
        return (decoder, inputs, sampler, encoderOutput, options)
    }

    private func makePreparedInputs(
        on decoder: ScriptedTextDecoder,
        options: DecodingOptions
    ) async throws -> any DecodingInputsType {
        let sotPrompt = try decoder.prepareDecoderInputs(withPrompt: [decoder.tokenizer!.specialTokens.startOfTranscriptToken])
        return try await decoder.prefillDecoderInputs(sotPrompt, withOptions: options)
    }

    private func hasEarlyStopActorProperty(on decoder: TextDecoder) -> Bool {
        var mirror: Mirror? = Mirror(reflecting: decoder)
        while let current = mirror {
            if current.children.contains(where: { $0.label == "earlyStopActor" }) {
                return true
            }
            mirror = current.superclassMirror
        }
        return false
    }

    private func waitForDeallocation(
        timeout: TimeInterval = 5.0,
        _ isDeallocated: @escaping () -> Bool
    ) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if isDeallocated() {
                return true
            }
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
        return isDeallocated()
    }
}

private struct UncheckedSendableBox<Value>: @unchecked Sendable {
    let value: Value
    init(_ value: Value) { self.value = value }
}

private final class ScriptedTextDecoder: TextDecoder, @unchecked Sendable {
    enum Step {
        case token(Int)
        case unloaded
    }

    private let state = OSAllocatedUnfairLock(initialState: 0)
    private let handlerLock = OSAllocatedUnfairLock<(@Sendable (Int, TextDecoderInputType) async throws -> Step)?>(initialState: nil)
    private let vocabSize = 1024

    var onPredict: (@Sendable (Int, TextDecoderInputType) async throws -> Step)? {
        get { handlerLock.withLock { $0 } }
        set { handlerLock.withLock { $0 = newValue } }
    }

    var predictionCount: Int {
        state.withLock { $0 }
    }

    override var logitsSize: Int? { vocabSize }
    override var kvCacheEmbedDim: Int? { 2 }
    override var kvCacheMaxSequenceLength: Int? { 64 }
    override var windowSize: Int? { 1500 }
    override var embedSize: Int? { 2 }

    override func predictLogits(_ inputs: TextDecoderInputType) async throws -> TextDecoderOutputType? {
        let index = state.withLock { count -> Int in
            defer { count += 1 }
            return count
        }
        guard let handler = onPredict else {
            throw WhisperError.decodingLogitsFailed("ScriptedTextDecoder.onPredict is nil")
        }
        switch try await handler(index, inputs) {
        case .unloaded:
            return TextDecoderMLMultiArrayOutputType()
        case .token(let token):
            let logits = try MLMultiArray(shape: [1, 1, NSNumber(value: vocabSize)], dataType: .float16, initialValue: FloatType(0))
            logits[token] = NSNumber(value: 10.0)
            let cache = DecodingCache(
                keyCache: try MLMultiArray(shape: [1, 2, 1, 1], dataType: .float16, initialValue: FloatType(0)),
                valueCache: try MLMultiArray(shape: [1, 2, 1, 1], dataType: .float16, initialValue: FloatType(0)),
                alignmentWeights: nil
            )
            return TextDecoderMLMultiArrayOutputType(logits: logits, cache: cache)
        }
    }
}
