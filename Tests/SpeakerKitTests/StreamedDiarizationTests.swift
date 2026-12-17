//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import ArgmaxCore
import WhisperKit
@testable import SpeakerKit

/// Streamed diarization is only worth having if its result is the array path's, so these pin the chunker to the
/// array path's chunking, the streamed segmenter to the in-flight limit, and the whole result to the array call's.
final class StreamedDiarizationTests: XCTestCase {

    // MARK: - Helpers

    /// The chunking `predict(audioArray:)` does, as waveforms.
    private func arrayChunks(_ audioArray: [Float], chunkLength maxChunkLength: Int, strideOffset chunkStrideOffset: Int, windowPadding: Int) -> [[Float]] {
        var chunkEndIndex = 0
        let maxIndex = audioArray.count - windowPadding
        var chunks: [[Float]] = []
        while chunkEndIndex < maxIndex {
            let chunkStartIndex = max(chunkEndIndex - chunkStrideOffset, 0)
            chunkEndIndex = min(chunkStartIndex + maxChunkLength, audioArray.count)
            chunks.append(Array(audioArray[chunkStartIndex..<chunkEndIndex]))
        }
        return chunks
    }

    /// Hands `samples` over `sliceSize` at a time, counting how many it has handed over.
    private final class Source: @unchecked Sendable {
        private let lock = NSLock()
        private let samples: [Float]
        private let sliceSize: Int
        private var position = 0

        init(_ samples: [Float], sliceSize: Int) {
            self.samples = samples
            self.sliceSize = sliceSize
        }

        var handedOver: Int { lock.withLock { position } }

        var next: @Sendable () async throws -> [Float]? {
            { [self] in
                lock.withLock {
                    guard position < samples.count else { return nil }
                    let end = min(position + sliceSize, samples.count)
                    defer { position = end }
                    return Array(samples[position..<end])
                }
            }
        }
    }

    private func loadAudio(repeated count: Int) throws -> [Float] {
        guard let url = Bundle.module.url(forResource: "VADAudio", withExtension: "wav") else {
            throw XCTSkip("Audio file VADAudio.wav not found in test bundle")
        }
        let clip = AudioProcessor.convertBufferToArray(buffer: try AudioProcessor.loadAudio(fromPath: url.path))
        return Array(repeating: clip, count: count).flatMap { $0 }
    }

    // MARK: - Chunking

    func testChunkerCutsTheArrayPathsChunks() async throws {
        // Small numbers with the real proportions (30 s chunks, 9 s overlap), and every length around the
        // boundaries: shorter than one chunk, exactly one, exactly n strides, and one sample either side.
        let chunkLength = 30
        let strideOffset = 9
        let stride = chunkLength - strideOffset
        let edges = [chunkLength, chunkLength + stride, chunkLength + 4 * stride]
        let lengths = [0, 1, 7, 29] + edges.flatMap { [$0 - 1, $0, $0 + 1] } + [200, 1_000]

        for length in lengths {
            let samples = (0..<length).map { Float($0) }
            for windowPadding in [0, 1, 5] {
                for offset in [strideOffset, 0] {
                    let expected = arrayChunks(samples, chunkLength: chunkLength, strideOffset: offset, windowPadding: windowPadding)
                    // Slices smaller than, equal to and larger than a chunk, and ones that never line up with a chunk edge.
                    for sliceSize in [1, 7, chunkLength, 64, 10_000] {
                        let label = "length \(length), padding \(windowPadding), offset \(offset), slices of \(sliceSize)"
                        let chunker = SegmenterChunker(
                            nextSamples: Source(samples, sliceSize: sliceSize).next,
                            chunkLength: chunkLength,
                            strideOffset: offset,
                            windowPadding: windowPadding
                        )
                        var chunks: [(index: Int, waveform: [Float])] = []
                        while let chunk = try await chunker.next() {
                            chunks.append(chunk)
                        }
                        XCTAssertEqual(chunks.map(\.index), Array(expected.indices), label)
                        XCTAssertEqual(chunks.map(\.waveform), expected, label)
                        XCTAssertEqual(chunker.sampleCount, length, label)
                    }
                }
            }
        }
    }

    func testChunkerPassesOnTheSourcesError() async throws {
        struct ReadFailed: Error {}
        let chunker = SegmenterChunker(nextSamples: { throw ReadFailed() }, chunkLength: 30, strideOffset: 9, windowPadding: 0)
        do {
            _ = try await chunker.next()
            XCTFail("expected the source's error")
        } catch is ReadFailed {}
    }

    // MARK: - Segmenter

    /// With every slot held, the streamed segmenter stops at one output per slot, and has read the source no
    /// further than the last chunk it cut: the slot is taken before the samples are read.
    func testStreamedSegmenterTakesTheSlotBeforeReading() async throws {
        let audioArray = try loadAudio(repeated: 7)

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

        let sliceSize = 16_000
        let source = Source(audioArray, sliceSize: sliceSize)
        let inFlightLimit = AsyncSemaphore(slots: slots)
        let (outputStream, outputContinuation) = AsyncStream.makeStream(of: SpeakerSegmenterOutput.self)
        let producer = Task {
            try await segmenter.predict(
                nextSamples: source.next,
                outputContinuation: outputContinuation,
                inFlightLimit: inFlightLimit
            )
        }

        let received = OutputCollector()
        let consumer = Task {
            for await output in outputStream {
                await received.add(output.chunkIndex)
            }
        }

        try await waitUntil(timeout: 60) { await received.count >= slots }
        try await Task.sleep(nanoseconds: 500_000_000)
        let receivedWhileSlotsHeld = await received.count
        XCTAssertEqual(receivedWhileSlotsHeld, slots)

        let chunkLength = Int(SpeakerSegmenterModel.chunkLengthInSeconds) * segmenter.sampleRate
        let chunkStride = chunkLength - segmenter.modelChunkStrideOffset
        let lastCutChunkEnd = (slots - 1) * chunkStride + chunkLength
        XCTAssertLessThanOrEqual(source.handedOver, lastCutChunkEnd + sliceSize, "read ahead of the chunks it was allowed to cut")

        for _ in 0..<totalChunks {
            inFlightLimit.release()
        }
        let sampleCount = try await producer.value
        await consumer.value
        let indices = await received.indices
        XCTAssertEqual(indices.sorted(), Array(0..<totalChunks))
        XCTAssertEqual(sampleCount, audioArray.count)
    }

    // MARK: - Diarization

    func testStreamedDiarizationIsTheArrayCallsResult() async throws {
        let audioArray = try loadAudio(repeated: 7)
        let speakerKit = try await SpeakerKit()

        let fromArray = try await speakerKit.diarize(audioArray: audioArray)
        let fromStream = try await speakerKit.diarize(
            expectedSampleCount: audioArray.count,
            nextSamples: Source(audioArray, sliceSize: 21_845).next
        )

        func describe(_ result: DiarizationResult) -> [String] {
            result.segments.map { "\($0.speaker) \($0.startFrame) \($0.endFrame)" }
        }
        XCTAssertFalse(fromArray.segments.isEmpty)
        XCTAssertEqual(describe(fromStream), describe(fromArray))
        XCTAssertEqual(fromStream.speakerCount, fromArray.speakerCount)
        XCTAssertEqual(fromStream.totalFrames, fromArray.totalFrames)
        XCTAssertEqual(fromStream.speakerCentroidEmbeddings, fromArray.speakerCentroidEmbeddings)
    }

    /// `concurrentEmbedderWorkers: 0` used to mean no embeddings. With an in-flight limit it would mean nobody gives
    /// slots back and diarization never finishes, so the diarizer runs at least one embedder. Checked with a deadline
    /// rather than awaited, because the hang would be inside the diarizer's own task, which cancelling this one
    /// doesn't reach.
    func testZeroEmbedderWorkersStillFinish() async throws {
        let audioArray = try loadAudio(repeated: 7)
        let reference = try await SpeakerKit().diarize(audioArray: audioArray)

        let config = PyannoteConfig()
        config.concurrentEmbedderWorkers = 0
        let speakerKit = try await SpeakerKit(config)

        let fromArray = try await value(of: Task { try await speakerKit.diarize(audioArray: audioArray) }, within: 60)
        let fromStream = try await value(of: Task {
            try await speakerKit.diarize(expectedSampleCount: audioArray.count, nextSamples: Source(audioArray, sliceSize: 21_845).next)
        }, within: 60)

        func describe(_ result: DiarizationResult?) -> [String]? {
            result?.segments.map { "\($0.speaker) \($0.startFrame) \($0.endFrame)" }
        }
        XCTAssertNotNil(fromArray, "diarize(audioArray:) didn't finish with zero embedder workers")
        XCTAssertNotNil(fromStream, "streamed diarize didn't finish with zero embedder workers")
        XCTAssertEqual(describe(fromArray), describe(reference))
        XCTAssertEqual(describe(fromStream), describe(reference))
    }

    /// The task's value, or nil if it hasn't finished within `seconds` (the task is then left running).
    private func value<T: Sendable>(of task: Task<T, Error>, within seconds: TimeInterval) async throws -> T? {
        let box = ResultBox<T>()
        Task { await box.set(await task.result) }
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if let result = await box.result {
                return try result.get()
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        return nil
    }

    func testStreamedDiarizationRefusesClipTimestamps() async throws {
        let speakerKit = try await SpeakerKit()
        do {
            _ = try await speakerKit.diarize(
                expectedSampleCount: 16_000,
                nextSamples: { nil },
                options: PyannoteDiarizationOptions(clipTimestamps: [0, 1])
            )
            XCTFail("expected invalidConfiguration")
        } catch SpeakerKitError.invalidConfiguration {}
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

private actor OutputCollector {
    private(set) var indices: [Int] = []
    var count: Int { indices.count }

    func add(_ index: Int) {
        indices.append(index)
    }
}

private actor ResultBox<T: Sendable> {
    private(set) var result: Result<T, Error>?

    func set(_ result: Result<T, Error>) {
        self.result = result
    }
}
