//  Copyright © 2025 Argmax, Inc. All rights reserved.
//  For licensing see accompanying LICENSE.md file.

import Foundation
import HTTPTypes
import OpenAPIRuntime

#if compiler(>=6.2)
typealias ServerMiddlewareNext = @concurrent @Sendable (HTTPRequest, HTTPBody?, ServerRequestMetadata) async throws -> (HTTPResponse, HTTPBody?)
#else
typealias ServerMiddlewareNext = @Sendable (HTTPRequest, HTTPBody?, ServerRequestMetadata) async throws -> (HTTPResponse, HTTPBody?)
#endif

/// Bounds the request body of the OpenAPI routes.
///
/// The size limit counts the bytes of the whole body, so it also covers chunked requests without
/// `Content-Length` and requests with several file parts. Bodies above the limit fail with 413,
/// bodies that send nothing for `readTimeout` fail with 408.
///
/// Whatever the handler leaves unread is discarded in the background. Vapor stops reading from the
/// connection once the body iterator is dropped early, so it would never see the client close it.
struct RequestBodyLimitMiddleware: ServerMiddleware {
    let maxBytes: Int
    let readTimeout: Duration?

    func intercept(
        _ request: HTTPRequest,
        body: HTTPBody?,
        metadata: ServerRequestMetadata,
        operationID: String,
        next: ServerMiddlewareNext
    ) async throws -> (HTTPResponse, HTTPBody?) {
        guard let body else {
            return try await next(request, nil, metadata)
        }
        if case .known(let length) = body.length, length > maxBytes {
            return (HTTPResponse(status: .contentTooLarge), nil)
        }

        let counter = ByteCounter(limit: maxBytes)
        let reader = BodyReader(body)
        let limited = HTTPBody(
            BodyReaderSequence(reader: reader, timeout: readTimeout).map { chunk in try counter.add(chunk) },
            length: body.length,
            iterationBehavior: body.iterationBehavior
        )
        defer { Task { await reader.drain() } }

        do {
            return try await next(request, limited, metadata)
        } catch {
            switch (error as? ServerError)?.underlyingError ?? error {
            case is RequestBodyTooLargeError:
                return (HTTPResponse(status: .contentTooLarge), nil)
            case is RequestBodyTimeoutError:
                return (HTTPResponse(status: .requestTimeout), nil)
            default:
                throw error
            }
        }
    }
}

struct RequestBodyTooLargeError: Error {}

struct RequestBodyTimeoutError: Error {}

private final class ByteCounter: @unchecked Sendable {
    private let lock = NSLock()
    private let limit: Int
    private var total = 0

    init(limit: Int) {
        self.limit = limit
    }

    func add(_ chunk: ArraySlice<UInt8>) throws -> ArraySlice<UInt8> {
        lock.lock()
        defer { lock.unlock() }
        total += chunk.count
        guard total <= limit else { throw RequestBodyTooLargeError() }
        return chunk
    }
}

/// Fails with `RequestBodyTimeoutError` when a single read waits longer than `timeout`.
///
/// Unlike Vapor's `idleTimeout`, this only runs while the body is being read, so long
/// non-streaming transcriptions are not affected.
private struct BodyReaderSequence: AsyncSequence, Sendable {
    typealias Element = ArraySlice<UInt8>

    let reader: BodyReader
    let timeout: Duration?

    func makeAsyncIterator() -> Iterator {
        Iterator(reader: reader, timeout: timeout)
    }

    struct Iterator: AsyncIteratorProtocol {
        let reader: BodyReader
        let timeout: Duration?

        mutating func next() async throws -> ArraySlice<UInt8>? {
            try await reader.next(timeout: timeout)
        }
    }
}

// Only one read is in flight at a time, so the state is never accessed concurrently.
private final class BodyReader: @unchecked Sendable {
    private let body: HTTPBody
    private var iterator: HTTPBody.Iterator?
    private var pendingRead: Task<ArraySlice<UInt8>?, Error>?

    init(_ body: HTTPBody) {
        self.body = body
    }

    func next(timeout: Duration?) async throws -> ArraySlice<UInt8>? {
        if iterator == nil {
            iterator = body.makeAsyncIterator()
        }
        guard let timeout else {
            return try await iterator?.next()
        }

        // The read is not cancelled on timeout, that would end the iterator and make `drain` impossible.
        let read = Task { try await self.iterator?.next() }
        pendingRead = read
        let (results, continuation) = AsyncThrowingStream<ArraySlice<UInt8>?, Error>.makeStream()
        Task {
            do {
                continuation.yield(try await read.value)
            } catch {
                continuation.finish(throwing: error)
            }
        }
        let timer = Task {
            try await Task.sleep(for: timeout)
            continuation.finish(throwing: RequestBodyTimeoutError())
        }
        defer { timer.cancel() }

        for try await chunk in results {
            pendingRead = nil
            return chunk
        }
        throw CancellationError()
    }

    func drain() async {
        // Vapor discards a body that was never read by itself.
        guard iterator != nil else { return }
        do {
            if let pendingRead, try await pendingRead.value == nil { return }
            while try await iterator?.next() != nil {}
        } catch {}
    }
}
