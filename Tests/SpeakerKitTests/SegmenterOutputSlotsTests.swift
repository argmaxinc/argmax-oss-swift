//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import WhisperKit
@testable import SpeakerKit

final class SegmenterOutputSlotsTests: XCTestCase {

    private actor Counter {
        private(set) var value = 0
        func increment() { value += 1 }
    }

    func testAcquireWaitsUntilASlotIsReleased() async throws {
        let slots = SegmenterOutputSlots(limit: 2)
        await slots.acquire()
        await slots.acquire()

        let acquired = Counter()
        let waiter = Task {
            await slots.acquire()
            await acquired.increment()
        }
        try await Task.sleep(nanoseconds: 200_000_000)
        let acquiredBeforeRelease = await acquired.value
        XCTAssertEqual(acquiredBeforeRelease, 0, "A third acquire should wait while both slots are taken")

        await slots.release()
        await waiter.value
        let acquiredAfterRelease = await acquired.value
        XCTAssertEqual(acquiredAfterRelease, 1)
    }

    // MARK: - With the segmenter model

    private func loadSegmenter(workers: Int) async throws -> SpeakerSegmenterModel {
        let config = PyannoteConfig(concurrentSegmenterWorkers: workers)
        let loader = PyannoteModelLoader(config: config)
        let modelPath = try await loader.resolveModels(downloader: ModelDownloader(config: config.modelDownloadConfig), progressCallback: nil)
        try await loader.load(from: modelPath, prewarm: false)
        return try XCTUnwrap(loader.models?.segmenter)
    }

    private func loadAudio(repeated count: Int) throws -> [Float] {
        guard let url = Bundle.module.url(forResource: "VADAudio", withExtension: "wav") else {
            throw XCTSkip("VADAudio.wav not found in test bundle")
        }
        let clip = AudioProcessor.convertBufferToArray(buffer: try AudioProcessor.loadAudio(fromPath: url.path))
        return Array(repeating: clip, count: count).flatMap { $0 }
    }

    func testSegmenterStopsAtTheLimitUntilOutputsAreReleased() async throws {
        let segmenter = try await loadSegmenter(workers: 4)
        let audioArray = try loadAudio(repeated: 10)
        let expectedChunks = segmenter.maxChunks(for: audioArray.count)
        XCTAssertGreaterThan(expectedChunks, 4)

        let slots = SegmenterOutputSlots(limit: 2)
        let (outputs, continuation) = AsyncStream.makeStream(of: SpeakerSegmenterOutput.self)
        let prediction = Task {
            try await segmenter.predict(audioArray: audioArray, outputContinuation: continuation, outputSlots: slots)
        }

        // Hold the first outputs without releasing them, as a busy embedder would.
        var iterator = outputs.makeAsyncIterator()
        _ = await iterator.next()
        _ = await iterator.next()
        let received = Counter()
        let rest = Task {
            while await iterator.next() != nil {
                await received.increment()
                await slots.release()
            }
        }
        try await Task.sleep(nanoseconds: 1_000_000_000)
        let receivedWhileHeld = await received.value
        XCTAssertEqual(receivedWhileHeld, 0, "No output should be made while both slots are held")

        await slots.release()
        await slots.release()
        try await prediction.value
        await rest.value
        let receivedAfterRelease = await received.value
        XCTAssertEqual(receivedAfterRelease + 2, expectedChunks)
    }

    func testCancellingStopsASegmenterThatWaitsForASlot() async throws {
        let segmenter = try await loadSegmenter(workers: 2)
        let audioArray = try loadAudio(repeated: 10)

        let slots = SegmenterOutputSlots(limit: 1)
        let (outputs, continuation) = AsyncStream.makeStream(of: SpeakerSegmenterOutput.self)
        let prediction = Task {
            try await segmenter.predict(audioArray: audioArray, outputContinuation: continuation, outputSlots: slots)
        }

        // Never release the first output, so the other worker waits for a slot until the cancel.
        var iterator = outputs.makeAsyncIterator()
        _ = await iterator.next()
        prediction.cancel()

        // A worker that keeps waiting would never return, so wait with a timeout instead of awaiting the task directly.
        let finished = expectation(description: "prediction returns after the cancel")
        Task {
            _ = try? await prediction.value
            finished.fulfill()
        }
        await fulfillment(of: [finished], timeout: 10)
    }
}
