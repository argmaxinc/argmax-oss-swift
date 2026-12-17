//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

@preconcurrency import CoreML

// MARK: - Async Prediction

public extension MLModel {
    /// Async wrapper for `MLModel.prediction` that uses native async prediction
    /// on macOS 14+ / iOS 17+ and falls back to a Task-wrapped call on older OS.
    /// Core ML's async prediction is retried once if it times out.
    func asyncPrediction(
        from input: MLFeatureProvider,
        options: MLPredictionOptions = MLPredictionOptions()
    ) async throws -> MLFeatureProvider {
        if #available(macOS 14, iOS 17, watchOS 10, visionOS 1, *) {
            return try await Self.withTimeoutRetry {
                try await prediction(from: input, options: options)
            }
        } else {
            return try await Task {
                try prediction(from: input, options: options)
            }.value
        }
    }

    /// Async prediction with MLState for stateful models.
    /// MLState requires macOS 15+ where native async prediction is available.
    @available(macOS 15.0, iOS 18.0, watchOS 11.0, visionOS 2.0, *)
    func asyncPrediction(
        from input: MLFeatureProvider,
        using state: MLState,
        options: MLPredictionOptions = MLPredictionOptions()
    ) async throws -> MLFeatureProvider {
        try await prediction(from: input, using: state, options: options)
    }
}

extension MLModel {
    /// Runs `operation`, and runs it once more if it fails with a Core ML prediction timeout.
    static func withTimeoutRetry<T>(_ operation: () async throws -> T) async throws -> T {
        do {
            return try await operation()
        } catch where error.isPredictionTimeout {
            Logging.error("Core ML prediction timed out, retrying once: \(error)")
            return try await operation()
        }
    }
}

extension Error {
    /// True if the error is a Core ML prediction timeout.
    /// Core ML uses a generic error code for timeouts, so `isPredictionTimeout` checks the error message.
    var isPredictionTimeout: Bool {
        let error = self as NSError
        guard error.domain == MLModelErrorDomain else { return false }
        let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError
        return error.localizedDescription.contains("Timeout occurred")
            || (underlying?.localizedDescription.contains("timed out") ?? false)
    }
}

// MARK: - Compute Units Description

public extension MLComputeUnits {
    var description: String {
        switch self {
            case .cpuOnly:
                return "cpuOnly"
            case .cpuAndGPU:
                return "cpuAndGPU"
            case .all:
                return "all"
            case .cpuAndNeuralEngine:
                return "cpuAndNeuralEngine"
            @unknown default:
                return "unknown"
        }
    }

    /// Human-readable display name suitable for UI presentation.
    var displayName: String {
        switch self {
            case .cpuOnly: return "CPU"
            case .cpuAndGPU: return "GPU"
            case .cpuAndNeuralEngine: return "Neural Engine"
            case .all: return "All"
            @unknown default: return "Unknown"
        }
    }
}
