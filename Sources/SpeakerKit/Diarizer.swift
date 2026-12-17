//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Foundation
import ArgmaxCore

/// Protocol for diarization backends (Pyannote, Sortformer, etc.)
///
/// This protocol defines the interface for speaker diarization implementations.
/// Concrete implementations (e.g., `PyannoteDiarizer`, `SortformerDiarizer`) handle
/// model loading, downloading, and diarization processing.
@available(macOS 13, iOS 16, watchOS 10, visionOS 1, *)
public protocol Diarizer: Sendable {
    /// The folder containing the diarization models
    var modelFolder: URL? { get }
    
    /// Current state of the models (loaded, unloaded, etc.)
    var modelState: ModelState { get }
    
    /// Download the diarization models if needed
    func downloadModels() async throws

    /// Load the diarization models into memory
    func loadModels() async throws
    
    /// Unload the diarization models from memory
    func unloadModels() async
    
    /// Perform speaker diarization on audio
    ///
    /// - Parameters:
    ///   - audioArray: Audio samples as floating-point array (16kHz, mono)
    ///   - options: Optional diarization configuration options
    ///   - progressCallback: Optional callback for progress updates
    /// - Returns: Diarization result with speaker segments
    /// - Throws: `CancellationError` if the calling task is cancelled. Partial results are discarded.
    func diarize(
        audioArray: [Float],
        options: (any DiarizationOptions)?,
        progressCallback: (@Sendable (Progress) -> Void)?
    ) async throws -> DiarizationResult
}

/// A diarizer that can take its audio a piece at a time instead of as one array,
/// so the caller never has to hold the whole recording.
@available(macOS 13, iOS 16, watchOS 10, visionOS 1, *)
public protocol StreamingDiarizer: Diarizer {
    /// Perform speaker diarization on audio handed over in order.
    ///
    /// The result is the one `diarize(audioArray:options:progressCallback:)`
    /// returns for the same samples.
    ///
    /// - Parameters:
    ///   - expectedSampleCount: About how many samples the audio has. It sizes
    ///     progress and worker counts only; the audio ends where `nextSamples` says.
    ///   - nextSamples: Returns the next 16 kHz mono samples, any number at a time,
    ///     and `nil` once the audio has ended. Called by one task at a time.
    ///   - options: Optional diarization configuration options. Streamed audio is
    ///     diarized whole, so `clipTimestamps` must be empty.
    ///   - progressCallback: Optional callback for progress updates
    /// - Returns: Diarization result with speaker segments
    func diarize(
        expectedSampleCount: Int,
        nextSamples: @escaping @Sendable () async throws -> [Float]?,
        options: (any DiarizationOptions)?,
        progressCallback: (@Sendable (Progress) -> Void)?
    ) async throws -> DiarizationResult
}
