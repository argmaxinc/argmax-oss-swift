//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import ArgmaxCore
import WhisperKit
@testable import SpeakerKit

/// Checks that `SpeakerSegmenterModel.predict(... inFlightLimit:)` stops producing outputs while every slot is
/// held, so a slow consumer can no longer make outputs pile up for the whole recording.
final class SegmenterInFlightLimitTests: XCTestCase {
    func testSegmenterWaitsForFreeSlot() async throws {
        guard let url = Bundle.module.url(forResource: "VADAudio", withExtension: "wav") else {
            throw XCTSkip("Audio file VADAudio.wav not found in test bundle")
        }
        let clip = AudioProcessor.convertBufferToArray(buffer: try AudioProcessor.loadAudio(fromPath: url.path))
        // Repeat the ~27 s clip to about 3 minutes so the segmenter has several chunks to run.
        let audioArray = Array(repeating: clip, count: 7).flatMap { $0 }

        let loader = PyannoteModelLoader()
        let modelPath = try await loader.resolveModels(
            downloader: ModelDownloader(config: loader.pyannoteConfig.modelDownloadConfig),
            progressCallback: nil
        )
        try await loader.load(from: modelPath, prewarm: false)
        let segmenter = try XCTUnwrap(loader.models?.segmenter)
        let totalChunks = segmenter.maxChunks(for: audioArray.count)

        let slots = 2
        XCTAssertGreaterThan(totalChunks, slots + 1, "Need more chunks than slots for this test to mean anything")

        let inFlightLimit = AsyncSemaphore(slots: slots)
        let (outputStream, outputContinuation) = AsyncStream.makeStream(of: SpeakerSegmenterOutput.self)
        let producer = Task {
            try await segmenter.predict(
                audioArray: audioArray,
                outputContinuation: outputContinuation,
                inFlightLimit: inFlightLimit
            )
        }

        // Receive outputs but don't release their slots yet.
        let received = ReceivedCounter()
        let consumer = Task {
            for await _ in outputStream {
                await received.increment()
            }
        }

        try await waitUntil(timeout: 60) { await received.count >= slots }
        // Every slot is held: give the segmenter time to run ahead if the limit didn't hold.
        try await Task.sleep(nanoseconds: 500_000_000)
        let receivedWhileSlotsHeld = await received.count
        XCTAssertEqual(receivedWhileSlotsHeld, slots)

        // Freeing slots lets the remaining chunks through.
        for _ in 0..<totalChunks {
            inFlightLimit.release()
        }
        try await producer.value
        await consumer.value
        let receivedTotal = await received.count
        XCTAssertEqual(receivedTotal, totalChunks)
    }

    private func waitUntil(timeout: TimeInterval, _ condition: () async -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while await !condition() {
            guard Date() < deadline else {
                XCTFail("Timed out after \(timeout) s")
                return
            }
            try await Task.sleep(nanoseconds: 20_000_000)
        }
    }
}

private actor ReceivedCounter {
    private(set) var count = 0

    func increment() {
        count += 1
    }
}
