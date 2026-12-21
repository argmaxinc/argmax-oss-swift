//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Foundation
import Network
import XCTest

@testable import ArgmaxCore

final class HubApiTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: tempDir)
    }

    func testSnapshotCancellationDoesNotReturnPartialRepository() async throws {
        let (hub, repo, repoRoot, pendingDownload) = try await makePartialSnapshot(name: "cancel")
        let task = Task {
            try await hub.snapshot(from: repo) { progress in
                XCTAssertEqual(progress.fractionCompleted, 0.5)
            }
        }

        // The first file is cached. Wait until the second request is in flight before cancelling.
        await fulfillment(of: [pendingDownload], timeout: 5)
        task.cancel()

        do {
            let result = try await task.value
            XCTFail("Cancelled snapshot returned a partial repository as success: \(result.path)")
        } catch is CancellationError {
            // Expected: cancellation must not be reported as a completed snapshot.
        }

        XCTAssertTrue(FileManager.default.fileExists(atPath: repoRoot.appendingPathComponent("config.json").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: repoRoot.appendingPathComponent("weights.bin").path))
    }

    func testSnapshotCompletesUncancelledDownload() async throws {
        let (hub, repo, repoRoot, _) = try await makePartialSnapshot(name: "complete")
        var finalProgress = 0.0

        let result = try await hub.snapshot(from: repo) { progress in
            finalProgress = progress.fractionCompleted
        }

        XCTAssertEqual(result, repoRoot)
        XCTAssertEqual(finalProgress, 1)
        XCTAssertEqual(try Data(contentsOf: repoRoot.appendingPathComponent("config.json")), SnapshotHTTPServer.fileData)
        XCTAssertEqual(try Data(contentsOf: repoRoot.appendingPathComponent("weights.bin")), SnapshotHTTPServer.fileData)
    }

    func testMetadataRequestStaysHeadAcrossRelativeRedirect() async throws {
        let server = try SnapshotHTTPServer()
        addTeardownBlock { server.stop() }
        server.start()
        await fulfillment(of: [server.ready], timeout: 5)
        let port = try XCTUnwrap(server.port)
        let hub = HubApi(downloadBase: tempDir, hfToken: "", endpoint: "http://127.0.0.1:\(port)", useOfflineMode: false)

        let metadata = try await hub.getFileMetadata(url: XCTUnwrap(URL(string: "http://127.0.0.1:\(port)/test/redirect/resolve/main/config.json")))

        XCTAssertEqual(metadata.commitHash, SnapshotHTTPServer.commitHash)
        XCTAssertEqual(metadata.etag, "config-etag")
        XCTAssertEqual(server.receivedRequests, [
            "HEAD /test/redirect/resolve/main/config.json",
            "HEAD /api/resolve-cache/models/test/redirect/config.json",
        ])
    }

    // MARK: - Expected files (partial cache detection, #491)

    func testInterruptedSnapshotRecordsExpectedFilesAndFailsOfflineValidation() async throws {
        let (hub, repo, repoRoot, pendingDownload) = try await makePartialSnapshot(name: "cancel")
        let task = Task { try await hub.snapshot(from: repo) }
        await fulfillment(of: [pendingDownload], timeout: 5)
        task.cancel()
        _ = try? await task.value

        // The list is written before any download starts, so it survives the interruption.
        XCTAssertEqual(hub.readExpectedFiles(in: metadataDirectory(repoRoot)), ["config.json", "weights.bin"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: repoRoot.appendingPathComponent("weights.bin").path))

        // config.json is present with valid metadata, so this cache passed offline validation before the list existed.
        let offlineHub = HubApi(downloadBase: tempDir, hfToken: "", useOfflineMode: true)
        do {
            let result = try await offlineHub.snapshot(from: repo)
            XCTFail("Offline validation accepted a partial snapshot: \(result.path)")
        } catch let HubApi.EnvironmentError.fileIntegrityError(message) {
            XCTAssertTrue(message.contains("weights.bin"), message)
        }
    }

    func testCompletedSnapshotPassesOfflineValidation() async throws {
        let (hub, repo, repoRoot, _) = try await makePartialSnapshot(name: "complete")
        _ = try await hub.snapshot(from: repo)
        XCTAssertEqual(hub.readExpectedFiles(in: metadataDirectory(repoRoot)), ["config.json", "weights.bin"])

        let offlineHub = HubApi(downloadBase: tempDir, hfToken: "", useOfflineMode: true)
        let result = try await offlineHub.snapshot(from: repo)
        XCTAssertEqual(result, repoRoot)
    }

    func testOfflineValidationWithoutExpectedFilesKeepsPreviousBehavior() async throws {
        let (offlineHub, repo, repoRoot) = try makeLocalCache(name: "legacy", presentFiles: ["config.json"], expectedFiles: nil)

        let result = try await offlineHub.snapshot(from: repo)
        XCTAssertEqual(result, repoRoot)
    }

    func testOfflineValidationIgnoresUnreadableExpectedFiles() async throws {
        let (offlineHub, repo, repoRoot) = try makeLocalCache(name: "damaged", presentFiles: ["config.json"], expectedFiles: nil)
        try Data(#"["config.json", "weig"#.utf8).write(to: metadataDirectory(repoRoot).appendingPathComponent(HubApi.expectedFilesFileName))

        XCTAssertNil(offlineHub.readExpectedFiles(in: metadataDirectory(repoRoot)))
        let result = try await offlineHub.snapshot(from: repo)
        XCTAssertEqual(result, repoRoot)
    }

    func testOfflineValidationChecksOnlyRequestedGlobs() async throws {
        let (offlineHub, repo, repoRoot) = try makeLocalCache(
            name: "components",
            presentFiles: ["encoder/model.mil"],
            expectedFiles: ["encoder/model.mil", "decoder/model.mil"]
        )

        // The requested component is complete; the missing decoder file belongs to a component not requested.
        let result = try await offlineHub.snapshot(from: repo, matching: ["encoder/*"])
        XCTAssertEqual(result, repoRoot)

        // Asking for the whole repo must notice the missing decoder file.
        do {
            _ = try await offlineHub.snapshot(from: repo)
            XCTFail("Offline validation accepted a repo with a missing expected file")
        } catch let HubApi.EnvironmentError.fileIntegrityError(message) {
            XCTAssertTrue(message.contains("decoder/model.mil"), message)
        }
    }

    func testWriteExpectedFilesReplacesOnlyRequestedComponent() throws {
        let hub = HubApi(downloadBase: tempDir, hfToken: "", useOfflineMode: true)
        let directory = tempDir.appendingPathComponent("metadata")

        try hub.writeExpectedFiles(["encoder/a.bin", "encoder/b.bin", "decoder/a.bin"], globs: [], in: directory)
        // Re-downloading the encoder replaces its entries (b.bin was removed upstream) and keeps the decoder's.
        try hub.writeExpectedFiles(["encoder/a.bin", "encoder/c.bin"], globs: ["encoder/*"], in: directory)
        XCTAssertEqual(hub.readExpectedFiles(in: directory), ["decoder/a.bin", "encoder/a.bin", "encoder/c.bin"])

        // No globs means the whole repo, so the list is replaced.
        try hub.writeExpectedFiles(["config.json"], globs: [], in: directory)
        XCTAssertEqual(hub.readExpectedFiles(in: directory), ["config.json"])
    }

    // MARK: - Helpers

    private func metadataDirectory(_ repoRoot: URL) -> URL {
        repoRoot.appendingPathComponent(".cache/huggingface/download")
    }

    /// Builds a cache on disk as a previous download would have left it, without a server: each present file has
    /// its `.metadata` sidecar, and `expectedFiles` (when given) is recorded as the snapshot's expected list.
    private func makeLocalCache(name: String, presentFiles: [String], expectedFiles: [String]?) throws -> (HubApi, HubApi.Repo, URL) {
        let hub = HubApi(downloadBase: tempDir, hfToken: "", useOfflineMode: true)
        let repo = HubApi.Repo(id: "test/\(name)")
        let repoRoot = hub.localRepoLocation(repo)
        for file in presentFiles {
            let fileURL = repoRoot.appendingPathComponent(file)
            try FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try SnapshotHTTPServer.fileData.write(to: fileURL)
            try hub.writeDownloadMetadata(
                commitHash: SnapshotHTTPServer.commitHash,
                etag: "etag-\(file)",
                metadataPath: metadataDirectory(repoRoot).appendingPathComponent(file + ".metadata")
            )
        }
        try FileManager.default.createDirectory(at: metadataDirectory(repoRoot), withIntermediateDirectories: true)
        if let expectedFiles {
            try hub.writeExpectedFiles(expectedFiles, globs: [], in: metadataDirectory(repoRoot))
        }
        return (hub, repo, repoRoot)
    }

    private func makePartialSnapshot(name: String) async throws -> (HubApi, HubApi.Repo, URL, XCTestExpectation) {
        let server = try SnapshotHTTPServer()
        addTeardownBlock { server.stop() }
        server.start()
        await fulfillment(of: [server.ready], timeout: 5)
        let port = try XCTUnwrap(server.port)
        let hub = HubApi(
            downloadBase: tempDir,
            hfToken: "",
            endpoint: "http://127.0.0.1:\(port)",
            useOfflineMode: false
        )
        let repo = HubApi.Repo(id: "test/\(name)")
        let repoRoot = hub.localRepoLocation(repo)
        try FileManager.default.createDirectory(at: repoRoot, withIntermediateDirectories: true)
        try SnapshotHTTPServer.fileData.write(to: repoRoot.appendingPathComponent("config.json"))
        try hub.writeDownloadMetadata(
            commitHash: SnapshotHTTPServer.commitHash,
            etag: "config-etag",
            metadataPath: repoRoot.appendingPathComponent(".cache/huggingface/download/config.json.metadata")
        )
        return (hub, repo, repoRoot, server.pendingDownload)
    }
}

/// Serves two tiny files over loopback, exercising the real URLSession download path.
/// Mutable connection state is confined to `queue`.
private final class SnapshotHTTPServer: @unchecked Sendable {
    static let fileData = Data("model-bytes".utf8)
    static let commitHash = String(repeating: "1", count: 40)

    let ready = XCTestExpectation(description: "Local snapshot server is ready")
    let pendingDownload = XCTestExpectation(description: "Missing file request is in flight")
    private let listener: NWListener
    private let queue = DispatchQueue(label: "HubApiTests.HTTPServer")
    private var connections: [NWConnection] = []
    private var requests: [String] = []

    var port: UInt16? { listener.port?.rawValue }
    var receivedRequests: [String] { queue.sync { requests } }

    init() throws {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
    }

    func start() {
        listener.stateUpdateHandler = { [weak self] state in
            guard let self else { return }
            if case .ready = state {
                self.ready.fulfill()
            }
        }
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return }
            self.connections.append(connection)
            connection.start(queue: self.queue)
            self.receiveRequest(on: connection)
        }
        listener.start(queue: queue)
    }

    func stop() {
        queue.sync {
            listener.cancel()
            connections.forEach { $0.cancel() }
            connections.removeAll()
        }
    }

    private func receiveRequest(on connection: NWConnection, buffer: Data = Data()) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, complete, error in
            guard let self, error == nil, let data else {
                connection.cancel()
                return
            }
            let received = buffer + data
            guard let request = String(data: received, encoding: .utf8), request.contains("\r\n\r\n") else {
                if complete {
                    connection.cancel()
                } else {
                    self.receiveRequest(on: connection, buffer: received)
                }
                return
            }
            self.respond(to: request, on: connection)
        }
    }

    private func respond(to request: String, on connection: NWConnection) {
        let parts = request.prefix(while: { $0 != "\r" }).split(separator: " ")
        guard parts.count >= 2 else {
            connection.cancel()
            return
        }
        let method = parts[0]
        let path = parts[1]
        requests.append("\(method) \(path)")
        // Relative redirect, as the Hub returns for non-LFS files.
        if path == "/test/redirect/resolve/main/config.json" {
            let headers = "HTTP/1.1 307 Temporary Redirect\r\nLocation: /api/resolve-cache/models/test/redirect/config.json\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            connection.send(content: Data(headers.utf8), completion: .contentProcessed { _ in connection.cancel() })
            return
        }
        // Hold the missing file until the test cancels; no sleeps or timing races.
        if method == "GET", path == "/test/cancel/resolve/main/weights.bin" {
            pendingDownload.fulfill()
            return
        }

        let body = path.hasPrefix("/api/models/")
            ? Data(#"{"siblings":[{"rfilename":"config.json"},{"rfilename":"weights.bin"}]}"#.utf8)
            : Self.fileData
        let etag = path.hasSuffix("config.json") ? "config-etag" : "weights-etag"
        let headers = "HTTP/1.1 200 OK\r\nContent-Length: \(body.count)\r\nX-Repo-Commit: \(Self.commitHash)\r\nETag: \(etag)\r\nConnection: close\r\n\r\n"
        var response = Data(headers.utf8)
        if method != "HEAD" {
            response.append(body)
        }
        connection.send(content: response, completion: .contentProcessed { _ in connection.cancel() })
    }
}
