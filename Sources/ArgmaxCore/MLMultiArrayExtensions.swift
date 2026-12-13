//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2024 Argmax, Inc. All rights reserved.

import Accelerate
import CoreML

// MARK: - MLMultiArray Creation

public extension MLMultiArray {
    /// Creates an MLMultiArray pre-filled with an initial value.
    /// Uses IOSurface-backed storage for float16 arrays.
    convenience init(shape: [NSNumber], dataType: MLMultiArrayDataType, initialValue: Any) throws {
        switch dataType {
            case .float16:
                guard let pixelBuffer = Self.pixelBuffer(for: shape) else {
                    throw MLMultiArrayCreationError.pixelBufferFailed
                }
                self.init(pixelBuffer: pixelBuffer, shape: shape)
            default:
                try self.init(shape: shape, dataType: dataType)
        }

        switch dataType {
            case .double:
                if let value = initialValue as? Double {
                    let typedPointer = dataPointer.bindMemory(to: Double.self, capacity: count)
                    typedPointer.initialize(repeating: value, count: count)
                }
            case .float32:
                if let value = initialValue as? Float {
                    let typedPointer = dataPointer.bindMemory(to: Float.self, capacity: count)
                    typedPointer.initialize(repeating: value, count: count)
                }
            case .float16:
                if let value = initialValue as? FloatType {
                    let typedPointer = dataPointer.bindMemory(to: FloatType.self, capacity: count)
                    typedPointer.initialize(repeating: value, count: count)
                }
            case .int32:
                if let value = initialValue as? Int32 {
                    let typedPointer = dataPointer.bindMemory(to: Int32.self, capacity: count)
                    typedPointer.initialize(repeating: value, count: count)
                }
            #if compiler(>=6.2)
            case .int8:
                if #available(macOS 26.0, iOS 26.0, watchOS 26.0, visionOS 26.0, tvOS 26.0, *),
                   let value = initialValue as? Int8 {
                    let typedPointer = dataPointer.bindMemory(to: Int8.self, capacity: count)
                    typedPointer.initialize(repeating: value, count: count)
                }
            #endif
            @unknown default:
                break
        }
    }

    /// Creates an MLMultiArray from an [Int] array.
    /// Values are stored in the last dimension (default is dims=1).
    static func from(_ array: [Int], dims: Int = 1) throws -> MLMultiArray {
        var shape = Array(repeating: 1, count: dims)
        shape[shape.count - 1] = array.count
        let output = try MLMultiArray(shape: shape as [NSNumber], dataType: .int32)
        let pointer = UnsafeMutablePointer<Int32>(OpaquePointer(output.dataPointer))
        for (i, item) in array.enumerated() {
            pointer[i] = Int32(item)
        }
        return output
    }
}

// MARK: - MLMultiArray Indexing & Fill

public extension MLMultiArray {
    /// Computes the linear offset from multi-dimensional indices using strides.
    @inline(__always)
    func linearOffset(for index: [Int], strides strideInts: [Int]? = nil) -> Int {
        var linearOffset = 0
        let strideInts = strideInts ?? strides.map { $0.intValue }
        for (dimension, stride) in zip(index, strideInts) {
            linearOffset += dimension * stride
        }
        return linearOffset
    }

    @available(*, deprecated, message: "Use linearOffset(for: [Int], strides:) instead.")
    @inline(__always)
    func linearOffset(for index: [NSNumber], strides strideInts: [Int]? = nil) -> Int {
        linearOffset(for: index.map(\.intValue), strides: strideInts)
    }

    /// Fills a range of indices in the last dimension with a value.
    /// Requires shape [1, 1, n].
    func fillLastDimension(indexes: Range<Int>, with value: FloatType) {
        precondition(shape.count == 3 && shape[0] == 1 && shape[1] == 1, "Must have [1, 1, n] shape")
        withUnsafeMutableBufferPointer(ofType: FloatType.self) { ptr, strides in
            for index in indexes {
                ptr[index * strides[2]] = value
            }
        }
    }

    /// Fills specific multi-dimensional indices with a value.
    func fill<Value>(indexes: [[Int]], with value: Value) {
        let pointer = UnsafeMutablePointer<Value>(OpaquePointer(dataPointer))
        let strideInts = strides.map { $0.intValue }
        let shapeInts = shape.map { $0.intValue }
        for index in indexes {
            guard index.count == shapeInts.count,
                  zip(index, shapeInts).allSatisfy({ $0 >= 0 && $0 < $1 }) else {
                continue
            }
            let linearOffset = linearOffset(for: index, strides: strideInts)
            pointer[linearOffset] = value
        }
    }

    @available(*, deprecated, message: "Use fill(indexes: [[Int]], with:) instead.")
    func fill<Value>(indexes: [[NSNumber]], with value: Value) {
        fill(indexes: indexes.map { $0.map(\.intValue) }, with: value)
    }
}

// MARK: - Conversion

package extension MLMultiArray {
    /// Returns every element converted to `Float`, in row-major order.
    func toFloatArray() -> [Float] {
        // Padded or strided storage can't be copied in one pass, so let CoreML convert it element by element
        guard isRowMajorContiguous else { return MLShapedArray<Float>(converting: self).scalars }
        switch dataType {
            case .float16:
                return withUnsafeBytes { bytes in
                    [Float](unsafeUninitializedCapacity: count) { buffer, initializedCount in
                        var source = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: bytes.baseAddress),
                            height: 1,
                            width: vImagePixelCount(count),
                            rowBytes: count * 2
                        )
                        var destination = vImage_Buffer(
                            data: buffer.baseAddress,
                            height: 1,
                            width: vImagePixelCount(count),
                            rowBytes: count * MemoryLayout<Float>.stride
                        )
                        vImageConvert_Planar16FtoPlanarF(&source, &destination, 0)
                        initializedCount = count
                    }
                }
            case .float32:
                return withUnsafeBufferPointer(ofType: Float.self) { Array($0.prefix(count)) }
            default:
                return MLShapedArray<Float>(converting: self).scalars
        }
    }

    /// Softmax probability of one element over a flat array of scores.
    func softmaxProbability(of index: Int) -> Float {
        let values = toFloatArray()
        guard values.indices.contains(index) else { return 0 }
        return values.softmax()[index]
    }

    /// True when the elements sit back to back in row-major order with no padding.
    /// Dimensions of length 1 are skipped, since their stride never moves through memory.
    private var isRowMajorContiguous: Bool {
        var expectedStride = 1
        for (dimension, stride) in zip(shape, strides).reversed() where dimension.intValue > 1 {
            guard stride.intValue == expectedStride else { return false }
            expectedStride *= dimension.intValue
        }
        return true
    }
}

// MARK: - IOSurface-backed Pixel Buffer

extension MLMultiArray {
    /// Creates a CVPixelBuffer suitable for float16 IOSurface-backed MLMultiArrays.
    public class func pixelBuffer(for shape: [NSNumber]) -> CVPixelBuffer? {
        guard let width = shape.last?.intValue else { return nil }
        let height = shape[0..<shape.count - 1].reduce(1) { $0 * $1.intValue }

        var pixelBuffer: CVPixelBuffer?
        let createReturn = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_OneComponent16Half,
            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
            &pixelBuffer
        )
        guard createReturn == kCVReturnSuccess else { return nil }
        return pixelBuffer
    }
}

// MARK: - Error

/// Error thrown when MLMultiArray creation fails.
@frozen
public enum MLMultiArrayCreationError: Error, LocalizedError {
    case pixelBufferFailed

    public var errorDescription: String? {
        switch self {
        case .pixelBufferFailed:
            return "Failed to create IOSurface-backed pixel buffer for MLMultiArray"
        }
    }
}

