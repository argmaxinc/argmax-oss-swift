//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Foundation
import ArgmaxCore

/// Model manager specialised for diarization backends.
///
/// Backend-specific behaviour is provided by the ``ModelLoader`` passed at init,
/// while diarization is performed via a closure that handles the full pipeline internally.
///
/// Use the static factories to create instances:
/// - ``pyannote(config:segmenterModelInfo:embedderModelInfo:pldaModelInfo:downloader:)``
@available(macOS 13, iOS 16, watchOS 10, visionOS 1, *)
public class SpeakerKitDiarizer: ModelManager, StreamingDiarizer, @unchecked Sendable {
    /// Performs diarization on the provided audio using the loaded models.
    public let diarize: ([Float], (any DiarizationOptions)?, (@Sendable (Progress) -> Void)?) async throws -> DiarizationResult

    /// The Pyannote loader behind the default `diarize` closure, which can also
    /// stream. Nil when a custom closure was given, whose array path is then the
    /// only one.
    private let streamingLoader: PyannoteModelLoader?

    /// - Parameters:
    ///   - loader: Backend-specific model loader.
    ///   - downloader: Downloader for model resolution.
    ///   - diarize: Performs diarization on audio and returns results.
    ///     When nil, auto-detects ``PyannoteModelLoader``.
    ///     Other implementations must provide this explicitly.
    public init(
        loader: ModelLoader,
        downloader: ModelDownloader,
        diarize: (([Float], (any DiarizationOptions)?, (@Sendable (Progress) -> Void)?) async throws -> DiarizationResult)? = nil
    ) {
        if let diarize {
            self.diarize = diarize
            self.streamingLoader = nil
        } else if let pyannoteLoader = loader as? PyannoteModelLoader {
            self.diarize = { audioArray, options, progressCallback in
                let diarizer = try pyannoteLoader.makeDiarizer()
                return try await diarizer.diarize(audioArray: audioArray, options: options, progressCallback: progressCallback)
            }
            self.streamingLoader = pyannoteLoader
        } else {
            preconditionFailure("diarize closure must be provided for non-Pyannote loaders")
        }
        super.init(loader: loader, downloader: downloader)
    }

    public func downloadModels() async throws {
        try await super.downloadModels(progressCallback: nil)
    }

    public func downloadModels(progressCallback: (@Sendable (Progress) -> Void)?) async throws {
        try await super.downloadModels(progressCallback: progressCallback)
    }

    public func diarize(audioArray: [Float], options: (any DiarizationOptions)?, progressCallback: (@Sendable (Progress) -> Void)?) async throws -> DiarizationResult {
        return try await diarize(audioArray, options, progressCallback)
    }

    public func diarize(
        expectedSampleCount: Int,
        nextSamples: @escaping @Sendable () async throws -> [Float]?,
        options: (any DiarizationOptions)?,
        progressCallback: (@Sendable (Progress) -> Void)?
    ) async throws -> DiarizationResult {
        guard let streamingLoader else {
            let audioArray = try await gatherSamples(expectedSampleCount: expectedSampleCount, nextSamples: nextSamples)
            return try await diarize(audioArray, options, progressCallback)
        }
        return try await streamingLoader.makeDiarizer().diarize(
            expectedSampleCount: expectedSampleCount,
            nextSamples: nextSamples,
            options: options,
            progressCallback: progressCallback
        )
    }
}

/// Drains a streamed source into one array, for a backend with no streaming path.
func gatherSamples(
    expectedSampleCount: Int,
    nextSamples: @Sendable () async throws -> [Float]?
) async throws -> [Float] {
    var samples: [Float] = []
    samples.reserveCapacity(max(0, expectedSampleCount))
    while let more = try await nextSamples() {
        samples.append(contentsOf: more)
    }
    return samples
}
