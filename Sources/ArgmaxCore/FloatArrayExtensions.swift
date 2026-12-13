//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Accelerate

package extension Array where Element == Float {
    /// Softmax over all elements, shifted by the maximum for numerical stability.
    func softmax() -> [Float] {
        let exponentials = vForce.exp(vDSP.add(-vDSP.maximum(self), self))
        return vDSP.divide(exponentials, vDSP.sum(exponentials))
    }

    /// Log of the sum of exponentials, or negative infinity when every element is.
    func logSumExp() -> Float {
        let maximum = vDSP.maximum(self)
        guard maximum > -.infinity else { return -.infinity }
        return maximum + log(vDSP.sum(vForce.exp(vDSP.add(-maximum, self))))
    }

    /// Indices of the `k` largest elements, largest first. Ties keep the lower index first.
    func topKIndices(_ k: Int) -> [Int] {
        // Repeated vDSP maximum keeps the per-element work in Accelerate, so Debug builds stay fast too
        var remaining = self
        var top: [Int] = []
        for _ in 0..<Swift.max(0, Swift.min(k, count)) {
            let (index, value) = vDSP.indexOfMaximum(remaining)
            var chosen = Int(index)
            if value == -.infinity {
                // Only chosen or negative-infinity entries remain, so take the lowest index not chosen yet
                guard let next = indices.first(where: { !top.contains($0) }) else { break }
                chosen = next
            }
            top.append(chosen)
            remaining[chosen] = -.infinity
        }
        return top
    }
}
