//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Foundation

/// Cuts the segmenter's overlapping chunks from samples handed over in order, one chunk per `next()`.
///
/// The chunks are exactly the ones `SpeakerSegmenterModel.predict(audioArray:)` cuts from the same samples held as
/// one array: chunk k starts `strideOffset` samples before chunk k−1 ended and runs for up to `chunkLength` samples,
/// and the last chunk is the first one to reach `count − windowPadding`.
///
/// The source is read only as far as the chunk being cut, plus one sample so that "the audio ends exactly here" can
/// be told apart from "it goes on". Nothing before the next chunk's start is kept, so the chunker holds about one
/// chunk of samples however long the audio is.
///
/// Not thread-safe: one producer task drives it from start to end.
final class SegmenterChunker: @unchecked Sendable {
    private let nextSamples: @Sendable () async throws -> [Float]?
    private let chunkLength: Int
    private let strideOffset: Int
    private let windowPadding: Int

    /// The samples not yet behind every future chunk. `buffer[0]` is sample `bufferStart` of the audio.
    private var buffer: [Float] = []
    private var bufferStart = 0
    private var exhausted = false

    private var chunkEnd = 0
    private(set) var chunkCount = 0

    /// - Parameter nextSamples: Returns the next samples, any number at a time, and `nil` once the audio has ended.
    init(nextSamples: @escaping @Sendable () async throws -> [Float]?, chunkLength: Int, strideOffset: Int, windowPadding: Int) {
        self.nextSamples = nextSamples
        self.chunkLength = chunkLength
        self.strideOffset = strideOffset
        self.windowPadding = windowPadding
    }

    /// The samples read so far: the audio's length once `next()` has returned nil.
    var sampleCount: Int {
        bufferStart + buffer.count
    }

    func next() async throws -> (index: Int, waveform: [Float])? {
        // `predict(audioArray:)`'s condition: another chunk while the last one ended before `count − windowPadding`.
        guard try await fill(through: chunkEnd + windowPadding + 1) else { return nil }

        let start = max(chunkEnd - strideOffset, 0)
        _ = try await fill(through: start + chunkLength)
        let end = min(start + chunkLength, sampleCount)
        let waveform = Array(buffer[(start - bufferStart)..<(end - bufferStart)])

        // The next chunk starts at `end − strideOffset`. Nothing before that is read again.
        let keepFrom = max(end - strideOffset, 0)
        if keepFrom > bufferStart {
            buffer.removeFirst(keepFrom - bufferStart)
            bufferStart = keepFrom
        }

        chunkEnd = end
        defer { chunkCount += 1 }
        return (index: chunkCount, waveform: waveform)
    }

    /// Reads until at least `count` samples have been seen or the audio has ended. True when there are that many.
    private func fill(through count: Int) async throws -> Bool {
        while !exhausted, sampleCount < count {
            if let more = try await nextSamples() {
                buffer.append(contentsOf: more)
            } else {
                exhausted = true
            }
        }
        return sampleCount >= count
    }
}
