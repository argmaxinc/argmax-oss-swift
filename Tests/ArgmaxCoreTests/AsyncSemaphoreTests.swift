//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest

@testable import ArgmaxCore

final class AsyncSemaphoreTests: XCTestCase {
    func testHoldersNeverExceedSlotCount() async {
        let semaphore = AsyncSemaphore(slots: 3)
        let tracker = HolderTracker()

        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<20 {
                group.addTask {
                    guard await semaphore.acquire() else { return }
                    await tracker.enter()
                    try? await Task.sleep(nanoseconds: 2_000_000)
                    await tracker.leave()
                    semaphore.release()
                }
            }
        }

        let peak = await tracker.peak
        let completed = await tracker.completed
        XCTAssertEqual(completed, 20)
        XCTAssertLessThanOrEqual(peak, 3)
    }

    func testReleaseWakesWaiter() async {
        let semaphore = AsyncSemaphore(slots: 1)
        let firstAcquired = await semaphore.acquire()
        XCTAssertTrue(firstAcquired)

        let waiter = Task { await semaphore.acquire() }
        // Let the waiter start waiting, so the release has someone to hand the slot to.
        try? await Task.sleep(nanoseconds: 10_000_000)
        semaphore.release()

        let waiterAcquired = await waiter.value
        XCTAssertTrue(waiterAcquired)
        semaphore.release()
    }

    func testCancelledWaiterGetsFalseAndTakesNoSlot() async {
        let semaphore = AsyncSemaphore(slots: 1)
        let firstAcquired = await semaphore.acquire()
        XCTAssertTrue(firstAcquired)

        let waiter = Task { await semaphore.acquire() }
        try? await Task.sleep(nanoseconds: 10_000_000)
        waiter.cancel()
        let waiterAcquired = await waiter.value
        XCTAssertFalse(waiterAcquired)

        // The cancelled waiter must not have been queued for, or handed, the slot we release here.
        semaphore.release()
        let reacquired = await semaphore.acquire()
        XCTAssertTrue(reacquired)
        semaphore.release()
    }

    func testAcquireInCancelledTaskReturnsFalse() async {
        let semaphore = AsyncSemaphore(slots: 1)
        let task = Task { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            return await semaphore.acquire()
        }
        let acquiredWhileCancelled = await task.value
        XCTAssertFalse(acquiredWhileCancelled)

        // The slot is still free.
        let acquired = await semaphore.acquire()
        XCTAssertTrue(acquired)
        semaphore.release()
    }
}

private actor HolderTracker {
    private var current = 0
    private(set) var peak = 0
    private(set) var completed = 0

    func enter() {
        current += 1
        peak = max(peak, current)
    }

    func leave() {
        current -= 1
        completed += 1
    }
}
