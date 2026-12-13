//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import ArgmaxCore
import CoreML
import XCTest

final class FloatArrayExtensionsTests: XCTestCase {
    private let values: [Float] = [1.5, -2.25, 0, 7.75, -.infinity, 3]

    // MARK: - MLMultiArray to [Float]

    func testToFloatArrayFromFloat16() throws {
        let array = try MLMultiArray(shape: [1, 1, values.count] as [NSNumber], dataType: .float16)
        fill(array, with: values)
        XCTAssertEqual(array.toFloatArray(), values)
    }

    func testToFloatArrayFromIOSurfaceFloat16() throws {
        let shape = [1, 1, values.count] as [NSNumber]
        let pixelBuffer = try XCTUnwrap(MLMultiArray.pixelBuffer(for: shape))
        let array = MLMultiArray(pixelBuffer: pixelBuffer, shape: shape)
        fill(array, with: values)
        XCTAssertEqual(array.toFloatArray(), values)
    }

    func testToFloatArrayFromPaddedRows() throws {
        // Pixel buffer rows are padded, so rows are not packed back to back
        let shape = [1, 3, 5] as [NSNumber]
        let pixelBuffer = try XCTUnwrap(MLMultiArray.pixelBuffer(for: shape))
        let array = MLMultiArray(pixelBuffer: pixelBuffer, shape: shape)
        XCTAssertGreaterThan(array.strides[1].intValue, 5)
        let expected = (0..<15).map { Float($0) - 7 }
        for row in 0..<3 {
            for column in 0..<5 {
                array[[0, row, column] as [NSNumber]] = NSNumber(value: expected[row * 5 + column])
            }
        }
        XCTAssertEqual(array.toFloatArray(), expected)
    }

    func testToFloatArrayFromFloat32() throws {
        let array = try MLMultiArray(shape: [2, values.count] as [NSNumber], dataType: .float32)
        fill(array, with: values + values)
        XCTAssertEqual(array.toFloatArray(), values + values)
    }

    func testToFloatArrayFromInt32() throws {
        let array = try MLMultiArray(shape: [4] as [NSNumber], dataType: .int32)
        fill(array, with: [3, -1, 0, 42])
        XCTAssertEqual(array.toFloatArray(), [3, -1, 0, 42])
    }

    // MARK: - Math

    func testSoftmaxMatchesReference() {
        let logits: [Float] = [2, -1, 0.5, 4, -.infinity, 3.25]
        let probs = logits.softmax()
        let reference = referenceSoftmax(logits)
        for (value, expected) in zip(probs, reference) {
            XCTAssertEqual(Double(value), expected, accuracy: 1e-6)
        }
        XCTAssertEqual(probs[4], 0)
    }

    func testSoftmaxIsStableForLargeLogits() {
        let probs = ([1000, 999, -1000] as [Float]).softmax()
        XCTAssertEqual(probs[0], Float(1 / (1 + exp(-1.0))), accuracy: 1e-6)
        XCTAssertEqual(probs[1], Float(exp(-1.0) / (1 + exp(-1.0))), accuracy: 1e-6)
        XCTAssertEqual(probs[2], 0)
    }

    func testSoftmaxProbabilityAcrossDataTypes() throws {
        let logits: [Float] = [2, -1, 0.5, 4, -.infinity, 3.25]
        let reference = referenceSoftmax(logits)
        for dataType in [MLMultiArrayDataType.float16, .float32, .double] {
            let array = try MLMultiArray(shape: [1, 1, logits.count] as [NSNumber], dataType: dataType)
            fill(array, with: logits)
            XCTAssertEqual(Double(array.softmaxProbability(of: 3)), reference[3], accuracy: 1e-3, "\(dataType)")
            XCTAssertEqual(array.softmaxProbability(of: logits.count), 0, "\(dataType)")
        }
    }

    func testLogSumExp() {
        let logits: [Float] = [2, -1, 0.5, 4, -.infinity, 3.25]
        let reference = log(logits.map { exp(Double($0)) }.reduce(0, +))
        XCTAssertEqual(Double(logits.logSumExp()), reference, accuracy: 1e-5)
        XCTAssertEqual(([1000, 1000] as [Float]).logSumExp(), 1000 + log(2), accuracy: 1e-3)
        XCTAssertEqual(([-.infinity, -.infinity] as [Float]).logSumExp(), -.infinity)
    }

    func testTopKIndices() {
        let scores: [Float] = [0.1, 0.5, 0.3, 0.5, -.infinity]
        XCTAssertEqual(scores.topKIndices(3), [1, 3, 2])
        XCTAssertEqual(scores.topKIndices(1), [1])
        XCTAssertEqual(scores.topKIndices(10), [1, 3, 2, 0, 4])
        XCTAssertEqual(scores.topKIndices(0), [])
        XCTAssertEqual(([-.infinity, 2, -.infinity, -.infinity] as [Float]).topKIndices(3), [1, 0, 2])
    }

    // MARK: - Helpers

    private func fill(_ array: MLMultiArray, with values: [Float]) {
        for (index, value) in values.enumerated() {
            array[index] = NSNumber(value: value)
        }
    }

    private func referenceSoftmax(_ logits: [Float]) -> [Double] {
        let maximum = Double(logits.max()!)
        let exponentials = logits.map { exp(Double($0) - maximum) }
        let sum = exponentials.reduce(0, +)
        return exponentials.map { $0 / sum }
    }
}
