//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import CoreML
import os.lock
import XCTest

@testable import ArgmaxCore
@testable import WhisperKit

@available(macOS 14, iOS 17, watchOS 10, visionOS 1, *)
final class ConcurrencyTests: XCTestCase {
    /// More predictions than Core ML's limit, forcing some to wait
    private static let predictionCount = 12
    private let timeoutError = NSError(
        domain: MLModelErrorDomain,
        code: 0,
        userInfo: [
            NSLocalizedDescriptionKey: "Timeout occurred while computing the asynchronous prediction using ML Program.",
            NSUnderlyingErrorKey: NSError(
                domain: MLModelErrorDomain,
                code: 0,
                userInfo: [NSLocalizedDescriptionKey: "E5RT: Submit Async failed for [3:4]: ANE op async execution has timed out. @ SubmitAsync_block_invoke (10)"]
            ),
        ]
    )

    func testQueueRunsAtMostLimitOperationsAtOnce() async {
        let queue = ConcurrencyLimitedQueue(limit: 2)
        let counter = OSAllocatedUnfairLock(initialState: (running: 0, maxRunning: 0))

        await withTaskGroup(of: Void.self) { group in
            // More operations than the limit, forcing some to wait
            for _ in 0..<8 {
                group.addTask {
                    await queue.run {
                        counter.withLock { state in
                            state.running += 1
                            state.maxRunning = max(state.maxRunning, state.running)
                        }
                        try? await Task.sleep(nanoseconds: 10_000_000)
                        counter.withLock { $0.running -= 1 }
                    }
                }
            }
        }

        XCTAssertEqual(counter.withLock { $0.maxRunning }, 2)
    }

    func testQueueStartsNextOperationAfterOneThrows() async {
        struct OperationError: Error {}
        let queue = ConcurrencyLimitedQueue(limit: 1)

        do {
            try await queue.run { throw OperationError() }
            XCTFail("Expected the operation's error")
        } catch {
            XCTAssertTrue(error is OperationError)
        }

        let started = expectation(description: "Operation started after a throwing operation")
        Task {
            await queue.run { started.fulfill() }
        }
        await fulfillment(of: [started], timeout: 1)
    }

    func testQueueStartsWaitingOperationsInArrivalOrder() async {
        let queue = ConcurrencyLimitedQueue(limit: 1)
        let order = OSAllocatedUnfairLock(initialState: [Int]())
        let (release, releaseContinuation) = AsyncStream<Void>.makeStream()

        let holder = Task {
            await queue.run {
                for await _ in release { break }
            }
        }
        while queue.state.withLock({ $0.running }) == 0 {
            await Task.yield()
        }

        var waiters = [Task<Void, Never>]()
        for index in 0..<3 {
            waiters.append(Task {
                await queue.run { order.withLock { $0.append(index) } }
            })
            while queue.state.withLock({ $0.waiters.count }) <= index {
                await Task.yield()
            }
        }

        releaseContinuation.yield()
        await holder.value
        for waiter in waiters {
            await waiter.value
        }

        XCTAssertEqual(order.withLock { $0 }, [0, 1, 2])
    }

    func testIsPredictionTimeoutMatchesOnlyCoreMLTimeouts() {
        XCTAssertTrue(timeoutError.isPredictionTimeout)
        XCTAssertFalse(NSError(domain: MLModelErrorDomain, code: 0, userInfo: [NSLocalizedDescriptionKey: "Invalid input"]).isPredictionTimeout)
        XCTAssertFalse(NSError(domain: NSURLErrorDomain, code: NSURLErrorTimedOut, userInfo: [NSLocalizedDescriptionKey: "The request timed out."]).isPredictionTimeout)
    }

    func testWithTimeoutRetryRetriesTimeoutOnce() async throws {
        var attempts = 0
        let result = try await MLModel.withTimeoutRetry {
            attempts += 1
            if attempts == 1 {
                throw timeoutError
            }
            return attempts
        }

        XCTAssertEqual(result, 2)
    }

    func testWithTimeoutRetryDoesNotRetryOtherErrors() async {
        var attempts = 0
        do {
            _ = try await MLModel.withTimeoutRetry {
                attempts += 1
                throw CancellationError()
            }
            XCTFail("Expected CancellationError")
        } catch {
            XCTAssertEqual(attempts, 1)
        }
    }

    func testEncoderKeepsPredictionsWithinLimit() async throws {
        let (encoder, model) = try await makeEncoder()
        encoder.predictionQueue = ConcurrencyLimitedQueue(limit: 1)

        try await encodeConcurrently(with: encoder)

        XCTAssertEqual(model.maxRunning, 1)
    }

    func testDecoderKeepsPredictionsWithinLimit() async throws {
        let model = try await loadModel("TextDecoder", computeUnits: ModelComputeOptions().textDecoderCompute)
        let decoder = TextDecoder()
        decoder.model = model
        decoder.predictionQueue = ConcurrencyLimitedQueue(limit: 1)
        let inputs = try XCTUnwrap(decoder.prepareDecoderInputs(withPrompt: [0]) as? DecodingInputs)
        let encoderOutput = try MLMultiArray(
            shape: [1, XCTUnwrap(decoder.embedSize) as NSNumber, 1, XCTUnwrap(decoder.windowSize) as NSNumber],
            dataType: .float16,
            initialValue: FloatType(0)
        )

        try await runConcurrently {
            _ = try await decoder.predictLogits(
                inputIds: inputs.inputIds,
                cacheLength: inputs.cacheLength,
                keyCache: inputs.keyCache,
                valueCache: inputs.valueCache,
                kvCacheUpdateMask: inputs.kvCacheUpdateMask,
                encoderOutputEmbeds: encoderOutput,
                decoderKeyPaddingMask: inputs.decoderKeyPaddingMask
            )
        }

        XCTAssertEqual(model.maxRunning, 1)
    }

    func testDefaultLimitsKeepPredictionsAtCallerQoS() async throws {
        let (unlimitedEncoder, unlimitedModel) = try await makeEncoder()
        unlimitedEncoder.predictionQueue = ConcurrencyLimitedQueue(limit: Self.predictionCount)

        try await encodeConcurrently(with: unlimitedEncoder)

        XCTAssertEqual(unlimitedModel.submissionQoS.count, Self.predictionCount)
        try XCTSkipUnless(
            unlimitedModel.submissionQoS.contains(QOS_CLASS_DEFAULT),
            "Requires Core ML to run on the Neural Engine"
        )

        // Core ML's limit is the same for every model, so the encoder can check the decoder's default too
        for queue in [AudioEncoder().predictionQueue, TextDecoder().predictionQueue] {
            let (encoder, model) = try await makeEncoder()
            encoder.predictionQueue = queue

            try await encodeConcurrently(with: encoder)

            XCTAssertEqual(model.submissionQoS, Array(repeating: QOS_CLASS_USER_INITIATED, count: Self.predictionCount))
        }

        // Verify default prediction limit matches current expected value
        let (encoder, model) = try await makeEncoder()
        encoder.predictionQueue = ConcurrencyLimitedQueue(limit: TextDecoder.defaultPredictionLimit + 1)

        try await encodeConcurrently(with: encoder)

        XCTAssertTrue(
            model.submissionQoS.contains(QOS_CLASS_DEFAULT),
            "Core ML's limit has exceeded the default of \(TextDecoder.defaultPredictionLimit), default values should be re-validated"
        )
    }

    private func loadModel(_ name: String, computeUnits: MLComputeUnits) async throws -> RecordingModel {
        let modelPath = try await URL(filePath: tinyModelPath()).appending(path: "\(name).mlmodelc")
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return try await RecordingModel(MLModel.load(contentsOf: modelPath, configuration: configuration))
    }

    private func makeEncoder() async throws -> (AudioEncoder, RecordingModel) {
        let model = try await loadModel("AudioEncoder", computeUnits: ModelComputeOptions().audioEncoderCompute)
        let encoder = AudioEncoder()
        encoder.model = model
        return (encoder, model)
    }

    private func encodeConcurrently(with encoder: AudioEncoder) async throws {
        try await runConcurrently {
            let features = try MLMultiArray(shape: [1, 80, 1, 3000], dataType: .float16, initialValue: FloatType(0))
            _ = try await encoder.encodeFeatures(features)
        }
    }

    private func runConcurrently(_ predict: @escaping () async throws -> Void) async throws {
        let prediction = SharedPrediction(run: predict)
        // Detached so every prediction starts at user-initiated QoS
        let tasks = (0..<Self.predictionCount).map { _ in
            Task.detached(priority: .userInitiated) {
                try await prediction.run()
            }
        }
        for task in tasks {
            try await task.value
        }
    }
}

/// Lets the detached tasks share one encoder or decoder, which are not `Sendable`.
private struct SharedPrediction: @unchecked Sendable {
    let run: () async throws -> Void
}

/// Forwards predictions to `base` and records how many run at once and the QoS Core ML submits each one at.
@available(macOS 14, iOS 17, watchOS 10, visionOS 1, *)
private final class RecordingModel: MLModel, @unchecked Sendable {
    private struct State {
        var running = 0
        var maxRunning = 0
        var inputs = [RecordingInput]()
    }

    private let base: MLModel
    private let state = OSAllocatedUnfairLock(initialState: State())

    init(_ base: MLModel) {
        self.base = base
        super.init()
    }

    override var modelDescription: MLModelDescription {
        base.modelDescription
    }

    var maxRunning: Int {
        state.withLock { $0.maxRunning }
    }

    var submissionQoS: [qos_class_t] {
        state.withLock { $0.inputs.map(\.lastReadQoS) }
    }

    override func __prediction(
        fromFeatures input: any MLFeatureProvider,
        options: MLPredictionOptions,
        completionHandler: @escaping ((any MLFeatureProvider)?, (any Error)?) -> Void
    ) {
        let recordingInput = RecordingInput(input)
        state.withLock { state in
            state.running += 1
            state.maxRunning = max(state.maxRunning, state.running)
            state.inputs.append(recordingInput)
        }
        base.__prediction(fromFeatures: recordingInput, options: options) { output, error in
            self.state.withLock { $0.running -= 1 }
            completionHandler(output, error)
        }
    }
}

/// Records the QoS of the thread that last read a feature, which is the one that submits the prediction.
private final class RecordingInput: NSObject, MLFeatureProvider, @unchecked Sendable {
    private let base: any MLFeatureProvider
    private let qos = OSAllocatedUnfairLock(initialState: QOS_CLASS_UNSPECIFIED)

    init(_ base: any MLFeatureProvider) {
        self.base = base
    }

    var featureNames: Set<String> { base.featureNames }

    var lastReadQoS: qos_class_t {
        qos.withLock { $0 }
    }

    func featureValue(for featureName: String) -> MLFeatureValue? {
        qos.withLock { $0 = qos_class_self() }
        return base.featureValue(for: featureName)
    }
}
