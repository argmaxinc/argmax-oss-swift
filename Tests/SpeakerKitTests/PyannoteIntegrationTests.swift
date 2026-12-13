//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import WhisperKit
@testable import SpeakerKit

final class PyannoteIntegrationTests: XCTestCase {

    private func loadAudio(named name: String, extension ext: String = "wav") throws -> [Float] {
        guard let url = Bundle.module.url(forResource: name, withExtension: ext) else {
            throw XCTSkip("Audio file \(name).\(ext) not found in test bundle")
        }
        let audioBuffer = try AudioProcessor.loadAudio(fromPath: url.path)
        return AudioProcessor.convertBufferToArray(buffer: audioBuffer)
    }

    func testDiarizationWithCustomClusteringOptions() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await SpeakerKit()
        let defaultResult = try await speakerKit.diarize(audioArray: audioArray)
        XCTAssertGreaterThan(defaultResult.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(defaultResult.segments.isEmpty, "Should have at least one segment")

        let resultWithLowerThreshold = try await speakerKit.diarize(audioArray: audioArray, options: PyannoteDiarizationOptions(
            clusterDistanceThreshold: 0.2,
            minClusterSize: 1
        ))
        XCTAssertGreaterThanOrEqual(resultWithLowerThreshold.speakerCount, defaultResult.speakerCount,
                                    "Lower threshold should result in equal or more speakers")
    }

    func testDiarizationOptionsWithMinActiveOffset() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await SpeakerKit()
        let result = try await speakerKit.diarize(audioArray: audioArray, options: PyannoteDiarizationOptions(
            numberOfSpeakers: nil,
            minActiveOffset: 0.5,
            clusterDistanceThreshold: 0.3,
            minClusterSize: 1,
            useExclusiveReconciliation: false
        ))

        XCTAssertGreaterThan(result.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(result.segments.isEmpty, "Should have at least one segment")
    }

    func testClipTimestampsKeepAbsoluteTimes() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await SpeakerKit()
        let seconds = Float(audioArray.count) / Float(WhisperKit.sampleRate)
        let whole = try await speakerKit.diarize(audioArray: audioArray)
        let half = (seconds / 2).rounded()
        let clipped = try await speakerKit.diarize(audioArray: audioArray, options: PyannoteDiarizationOptions(
            clipTimestamps: [0, half, half, seconds]
        ))
        let wholeEnd = try XCTUnwrap(whole.segments.map(\.endTime).max())
        let clippedEnd = try XCTUnwrap(clipped.segments.map(\.endTime).max())
        // Segments from the second clip used to restart at zero, so nothing reached past the first clip.
        XCTAssertGreaterThan(clippedEnd, half, "Second clip's segments must keep their place in the recording")
        XCTAssertEqual(clippedEnd, wholeEnd, accuracy: 2.0)
    }

    func testDiarizationBasicSanity() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await SpeakerKit()
        let result = try await speakerKit.diarize(audioArray: audioArray)
        XCTAssertGreaterThan(result.speakerCount, 0, "Should have at least one speaker")
        XCTAssertFalse(result.segments.isEmpty, "Should have at least one segment")
    }

    func testDiarizationReportsEmbeddingProgressBeforeClustering() async throws {
        let audioArray = try loadAudio(named: "VADAudio")
        let speakerKit = try await SpeakerKit()
        let (progress, continuation) = AsyncStream.makeStream(of: Int64.self)
        _ = try await speakerKit.diarize(audioArray: audioArray) { continuation.yield($0.completedUnitCount) }
        continuation.finish()

        var values: [Int64] = []
        for await value in progress { values.append(value) }
        XCTAssertTrue(values.contains { $0 > 0 && $0 < 85 },
                      "Segmentation + embedding progress (0-85) should reach the caller before clustering, got \(values)")
        XCTAssertTrue(zip(values, values.dropFirst()).allSatisfy { $0 < $1 }, "Progress should only move forward, got \(values)")
        XCTAssertEqual(values.last, 100, "Progress should end at 100, got \(values)")
    }

    func testDiarizationStopsWhenCancelledDuringEmbedding() async throws {
        // Repeat the clip so the segmenter yields many chunks, leaving embedding work to skip after the cancel.
        let clip = try loadAudio(named: "VADAudio")
        let audioArray = Array(repeating: clip, count: 20).flatMap { $0 }
        let speakerKit = try await SpeakerKit()
        let (progress, continuation) = AsyncStream.makeStream(of: Int64.self)
        let diarization = Task {
            defer { continuation.finish() }
            return try await speakerKit.diarize(audioArray: audioArray) { continuation.yield($0.completedUnitCount) }
        }

        // The stream buffers early values, so cancelling from here once a value arrives has no race with Task creation.
        var values: [Int64] = []
        for await value in progress {
            values.append(value)
            if value > 0 { diarization.cancel() }
        }

        do {
            _ = try await diarization.value
            XCTFail("A cancelled diarization should throw instead of returning a result, got \(values)")
        } catch is CancellationError {}
        XCTAssertLessThan(values.max() ?? 0, 84, "Embedding should stop soon after the cancel, got \(values)")
    }
}
