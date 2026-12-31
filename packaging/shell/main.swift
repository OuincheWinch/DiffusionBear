// DiffusionBear native shell.
//
// A thin Swift/WKWebView window around the FastAPI backend, so the app is one
// click: no Terminal, no Vite dev server, no Node. The backend serves the
// production SPA from the same origin, so this is one process and one port.
//
// Deliberate choices:
//   * The backend is spawned WITHOUT --reload. Reload restarts the worker on
//     every file change and is a dev-only affordance.
//   * PYTHONHOME is never set. It leaks into every grandchild process and kills
//     interpreters that are not ours (the Qwen engine is spawned as a grandchild
//     and has its own Python). PYTHONPATH is not needed either, because the
//     bundled venv is invoked as `-m uvicorn`.
//   * The venv is launched via `<venv>/bin/python -m ...`, never via a console
//     script. Console-script shebangs break under a path containing a space, and
//     macOS truncates shebangs at the first space -- that is how a whole app ends
//     up booting under a stale interpreter.
//   * The 28 GB model/LoRA/gallery store is never inside the bundle. It lives in
//     Application Support and is passed through DIFFUSIONBEAR_ASSET_DIR.

import AppKit
import WebKit

// MARK: - Configuration

/// The port actually in use. Chosen at launch by `chooseBackendPort()` and read by
/// the web view, the backend child and the failure messages, so it has to be a var:
/// the SPA is served by the backend on this same port, and the frontend calls the
/// API same-origin, so once the port moves the whole app follows it.
private var backendPort = PortProbe.preferredPort
// Generous on purpose. A cold start imports mflux and MLX from inside the
// standalone bundle, and on a busy machine that can take a little time.
// The window shows progress, so waiting costs nothing.
private let pollInterval: TimeInterval = 0.4

private struct Paths {
    /// Contents/Resources, derived from this executable's own location rather than
    /// Bundle.main.resourceURL. Bundle's resource resolution is not reliable here:
    /// it returned the .app root instead of Contents/Resources, which left the
    /// backend's cwd pointing at the bundle root so uvicorn had no `main:app` to
    /// import and the app hung for minutes with an empty log. Walking up from the
    /// executable is unambiguous: MacOS/DiffusionBear -> MacOS -> Contents.
    static let resources: URL = {
        let exe = Bundle.main.executableURL
            ?? URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
        return exe
            .deletingLastPathComponent()   // MacOS
            .deletingLastPathComponent()   // Contents
            .appendingPathComponent("Resources", isDirectory: true)
    }()
    static let backend: URL = resources.appendingPathComponent("backend", isDirectory: true)
    /// Layout inside Resources is load-bearing, not cosmetic. generator.py resolves
    /// the engine interpreter relative to the repo root:
    ///     qwen:  <root>/venv/bin/python   (falls back to sys.executable)
    /// and main.py serves the SPA from <root>/frontend/dist. Placing the runtime at
    /// exactly this name means the bundle needs no code change and no env-var
    /// overrides to find its engines.
    static let runtime: URL = resources.appendingPathComponent("venv", isDirectory: true)
    static var python: URL { runtime.appendingPathComponent("bin/python") }

    /// External, user-owned store. Not bundled, never copied.
    ///
    /// Lives in Application Support by default so a fresh install works with no setup
    /// at all. Data and models can be relocated independently: the app writes the
    /// chosen absolute paths into `data_path` and `asset_path` next to this file. The
    /// old single `store_path` is still honoured when both new pointers are absent.
    static let appSupportName = "DiffusionBear"

    static let defaultRoot: URL = {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appendingPathComponent(appSupportName, isDirectory: true)
    }()

    static var defaultDataDir: URL {
        defaultRoot.appendingPathComponent("data", isDirectory: true)
    }

    /// Read one absolute directory pointer. Missing, relative or missing-target
    /// pointers are ignored rather than guessed at.
    static func pointer(_ name: String) -> URL? {
        let url = defaultRoot.appendingPathComponent(name)
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("/") else { return nil }
        let candidate = URL(fileURLWithPath: trimmed, isDirectory: true)
        guard FileManager.default.fileExists(atPath: candidate.path) else {
            NSLog("DiffusionBear: %@ points at %@ which does not exist; ignoring",
                  name, candidate.path)
            return nil
        }
        return candidate
    }

    /// Old single-pointer layout. It names a store root (usually containing `data`)
    /// or the `data` directory itself.
    static func legacyDataDir() -> URL? {
        guard let legacy = pointer("store_path") else { return nil }
        return legacy.lastPathComponent == "data"
            ? legacy
            : legacy.appendingPathComponent("data", isDirectory: true)
    }

    /// Where logs still live. Kept on the legacy/default root rather than following
    /// the movable data root, so a broken relocation cannot also lose its own log.
    static var support: URL {
        pointer("store_path") ?? defaultRoot
    }

    static var dataDir: URL {
        pointer("data_path") ?? legacyDataDir() ?? defaultDataDir
    }

    static var assetDir: URL {
        pointer("asset_path") ?? legacyDataDir() ?? defaultDataDir
    }
    /// Backend stdout/stderr. Deliberately NOT under `support`: that path can fall back
    /// to a relocated store, so a fill bug would have been
    /// reported to a log path that does not mention the app you are running. The log
    /// is a debugging aid, it is not worth migrating, and it is tiny.
    static var logFile: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let logs = base.appendingPathComponent("DiffusionBear/Logs", isDirectory: true)
        try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        return logs.appendingPathComponent("backend.log")
    }
}

private var backendURL: URL { portURL(backendPort) }
private func portURL(_ port: Int) -> URL { URL(string: "http://127.0.0.1:\(port)")! }

/// True when the app itself lives on a mounted volume rather than the system disk.
///
/// This matters more than it looks. macOS gates access to removable and external
/// volumes behind a TCC consent prompt. If DiffusionBear is launched from
/// an external volume and nobody is at the machine to click Allow, the backend's
/// very first open() of its own bundled stdlib blocks forever at 0% CPU -- the app
/// appears to hang with an empty log. That is exactly what was measured, and it is
/// why the app belongs in /Applications.
private var isOnExternalVolume: Bool {
    Paths.resources.path.hasPrefix("/Volumes/")
}

private var externalVolumeName: String {
    let parts = Paths.resources.path.split(separator: "/")
    return parts.count > 1 ? "/Volumes/\(parts[1])" : "/Volumes"
}

/// Append to the launch log. Separate from the child's own log so a child's output
/// buffering can never hide the launch record.
private func trace(_ message: String) {
    let stamp = ISO8601DateFormatter().string(from: Date())
    let line = "\(stamp) [pid \(ProcessInfo.processInfo.processIdentifier)] \(message)\n"
    NSLog("%@", message)
    let url = Paths.support
        .appendingPathComponent("Logs", isDirectory: true)
        .appendingPathComponent("launch.log")
    try? FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    // FileHandle(forWritingTo:) throws when the file is absent, so create it first.
    if !FileManager.default.fileExists(atPath: url.path) {
        FileManager.default.createFile(atPath: url.path, contents: nil)
    }
    if let data = line.data(using: .utf8),
       let handle = try? FileHandle(forWritingTo: url) {
        defer { try? handle.close() }
        handle.seekToEndOfFile()
        handle.write(data)
    }
}

// MARK: - Backend supervision

/// Owns the backend child process: starts it, waits for it to answer, watches it,
/// and makes sure it is gone when the app quits.
final class BackendProcess {
    private var process: Process?
    private var logHandle: FileHandle?
    private var pollTimer: Timer?
    private var attempt = 0
    private var startedAt = Date()
    private(set) var isReady = false
    var onReady: (() -> Void)?
    var onFailure: ((String) -> Void)?

    /// The child occasionally blocks in open() at 0% CPU during interpreter
    /// startup -- it has been seen with only dyld mapped, no stdlib, for over ten
    /// minutes, and it is not reproducible from a shell. Importing the same bundled
    /// interpreter directly always works, and so does relaunching the same
    /// untouched bundle moments later, so the pragmatic answer is to treat it as
    /// transient and retry rather than to declare failure. Three attempts, then
    /// give up and say so.
    private let maxAttempts = 3
    private let attemptTimeout: TimeInterval = 100

    deinit { stop() }


    /// Refuse to start rather than fight an existing listener: two backends on one
    /// port means the UI silently talks to someone else's server.
    /// Port selection lives in PortProbe.swift so it can be tested on its own --
    /// against real sockets, and against the real /api/version. A copy in a test
    /// would only test the copy, which is how the size-picker bug survived review
    /// in the first place.
    static func chooseBackendPort() -> Int? { PortProbe.choosePort(preferred: PortProbe.configuredPort(dataDir: Paths.dataDir)) }
    static func answersAsOurs(_ port: Int) -> Bool { PortProbe.answersAsOurs(port) }
    static func ladder() -> [Int] { PortProbe.ladder() }

    static func portInUse(_ port: Int) -> Bool {
        // lsof is present on every macOS install; no added dependency.
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
        p.arguments = ["-nP", "-iTCP:\(port)", "-sTCP:LISTEN"]
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do { try p.run(); p.waitUntilExit(); return p.terminationStatus == 0 }
        catch { return false }
    }

    /// Kills a backend child left behind by a previous launch.
    ///
    /// When the launcher is killed (pkill, a crash, a force quit) its uvicorn keeps
    /// running and keeps the port bound. The next launch then cannot bind, and every
    /// probe answers from the *old* process, which looks exactly like a hung backend
    /// and hides the real state. That happened repeatedly during testing: two strays
    /// survived five clean launch cycles, and one of them made a healthy backend
    /// report a 100s timeout.
    ///
    /// Only processes that are genuinely ours are touched: the exact interpreter path
    /// inside this bundle, matching our own arguments. An unrelated `python` is never
    /// a candidate.
    static func reapStrayBackends() {
        let pattern = "^\(Paths.python.path).* -m uvicorn main:app"
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        task.arguments = ["-f", pattern]
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        guard (try? task.run()) != nil else { return }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        task.waitUntilExit()

        let myPid = ProcessInfo.processInfo.processIdentifier
        let strays = String(decoding: data, as: UTF8.self)
            .split(separator: "\n")
            .compactMap { Int32($0.trimmingCharacters(in: .whitespaces)) }
            .filter { $0 != myPid }
        guard !strays.isEmpty else { return }
        for pid in strays {
            trace("killing stray backend pid \(pid) from a previous launch")
            kill(pid, SIGTERM)
        }
        // Give SIGTERM a moment; anything still alive gets SIGKILL rather than being
        // left to hold the port.
        Thread.sleep(forTimeInterval: 0.6)
        for pid in strays where kill(pid, 0) == 0 {
            trace("stray backend pid \(pid) ignored SIGTERM; sending SIGKILL")
            kill(pid, SIGKILL)
        }
    }

    /// Explains a stall that left an empty log, which is otherwise undiagnosable.
    ///
    /// The symptom is brutal: the child sits at 0% CPU, never writes a single byte
    /// to its log, and the interpreter runs perfectly from a shell. The cause is
    /// almost always macOS refusing the child access to the data directory because
    /// this bundle declared no volume usage strings, so there is no consent dialog
    /// and no error -- just an open() that never returns. Say so, rather than
    /// showing a bare timeout.
    static func diagnoseSilentStall() -> String {
        let log = Paths.support.appendingPathComponent("Logs/backend.log")
        let attrs = try? FileManager.default.attributesOfItem(atPath: log.path)
        let logSize = (attrs?[.size] as? NSNumber)?.intValue ?? -1
        let logIsEmpty = logSize <= 0
        let data = Paths.dataDir
        let dataReachable = FileManager.default.isReadableFile(atPath: data.path)
        let volumeName = data.deletingLastPathComponent().lastPathComponent

        // The loudest false diagnosis available is "the log is empty, so it never
        // started". That is not sound: the log is opened by the launcher and shared
        // with the child, and an *earlier* child can hold both the port and the log,
        // in which case the new one is blocked on bind and never writes a thing.
        // Check whether something is serving the port before blaming startup.
        if Self.isPortAnswering(backendPort) {
            return "\n\nAnother DiffusionBear backend is already running and still owns "
                + "port \(backendPort). Quit the other copy of the app, then launch again."
        }
        if logIsEmpty && !dataReachable {
            return "\n\nThe log is empty and the data directory is not readable. "
                + "macOS is withholding access to \(volumeName) instead of prompting. "
                + "Grant DiffusionBear access under System Settings > Privacy & Security "
                + "> Files and Folders, then launch again."
        }
        if logIsEmpty {
            return "\n\nThe log is empty, so the backend never reached startup. "
                + "Check that this app bundle is intact and try running it from /Applications."
        }
        return "\n\nSee \(log.path) for the backend's last words."
    }

    func start() {
        // Fail fast and loudly on a broken bundle. Without this the app appears to
        // hang: uvicorn is launched with a bad cwd, finds no `main:app`, and the
        // process sits there while the 120s startup timer runs.
        var problems: [String] = []
        if !FileManager.default.isExecutableFile(atPath: Paths.python.path) {
            problems.append("bundled Python missing:\n  \(Paths.python.path)")
        }
        if !FileManager.default.fileExists(atPath: Paths.backend.appendingPathComponent("main.py").path) {
            problems.append("backend missing:\n  \(Paths.backend.appendingPathComponent("main.py").path)")
        }
        if !FileManager.default.fileExists(
            atPath: Paths.resources.appendingPathComponent("frontend/dist/index.html").path) {
            problems.append("built SPA missing:\n  \(Paths.resources.appendingPathComponent("frontend/dist/index.html").path)")
        }
        if !problems.isEmpty {
            onFailure?("This app bundle looks incomplete.\n\n" + problems.joined(separator: "\n")
                + "\n\nResolved resources directory:\n  \(Paths.resources.path)")
            return
        }
        try? FileManager.default.createDirectory(at: Paths.defaultRoot, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: Paths.dataDir, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: Paths.assetDir, withIntermediateDirectories: true)

        // Truncate through the same handle rather than a second open of the file, so
        // there is only ever one writer on it.
        if !FileManager.default.fileExists(atPath: Paths.logFile.path) {
            FileManager.default.createFile(atPath: Paths.logFile.path, contents: nil)
        }
        logHandle = try? FileHandle(forWritingTo: Paths.logFile)
        try? logHandle?.truncate(atOffset: 0)
        try? logHandle?.seek(toOffset: 0)

        let p = Process()
        p.executableURL = Paths.python
        // -u: Python block-buffers stdout when it is not a tty, so uvicorn's
        // "Started server process" line sat in a 4-8 KB buffer and the log stayed
        // empty while the server was perfectly healthy -- which reads as a failed
        // start. Unbuffered output makes the log the honest place to look.
        p.arguments = ["-u", "-m", "uvicorn", "main:app",
                       "--host", "127.0.0.1",
                       "--port", String(backendPort),
                       "--no-access-log"]
        p.currentDirectoryURL = Paths.backend

        var env = ProcessInfo.processInfo.environment
        // Both are needed. ASSET_DIR alone only relocates the model store, while
        // DATA_DIR (gallery, settings.json, LoRA registry, uploads, pid files) is
        // separate -- without it the app writes into the signed bundle, which grows
        // without bound and invalidates the bundle's own signature on next launch.
        env["DIFFUSIONBEAR_ASSET_DIR"] = Paths.assetDir.path
        env["DIFFUSIONBEAR_DATA_DIR"] = Paths.dataDir.path
        // If the launcher dies without applicationWillTerminate (SIGKILL,
        // crash, force quit), the backend watches this pid and exits instead
        // of orphaning itself and every engine child.
        env["DIFFUSIONBEAR_PARENT_PID"] =
            String(ProcessInfo.processInfo.processIdentifier)
        // PYTHONHOME is intentionally absent: it leaks into every grandchild and
        // kills interpreters that are not ours, and the Qwen engine is spawned as a
        // grandchild with its own interpreter. The venv is invoked as `-m uvicorn`,
        // so no PYTHONPATH is needed either.
        env.removeValue(forKey: "PYTHONHOME")
        // Never write .pyc into the bundle. A new file inside a sealed resource
        // invalidates the signature, and macOS then re-validates all ~52k files
        // before the child may exec -- which took longer than the 100s startup
        // timeout and looked like a hung backend with an empty log. See the bytecode
        // section in build_app.sh for the full mechanism.
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p.environment = env

        p.standardOutput = logHandle
        p.standardError = logHandle

        do {
            try p.run()
        } catch {
            onFailure?("Could not start the backend:\n\(error.localizedDescription)")
            return
        }
        process = p
        attempt += 1
        startedAt = Date()
        trace("attempt \(attempt)/\(maxAttempts): backend pid \(p.processIdentifier) cwd \(Paths.backend.path)")

        let thisAttempt = attempt
        pollTimer = Timer.scheduledTimer(withTimeInterval: pollInterval, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            if p.isRunning == false {
                timer.invalidate()
                trace("attempt \(thisAttempt): child exited, status \(p.terminationStatus) reason \(p.terminationReason.rawValue)")
                self.retryOrFail("The backend exited during startup (status \(p.terminationStatus)).")
                return
            }
            if Self.answers(path: "/api/version") {
                timer.invalidate()
                self.isReady = true
                trace("ready after \(String(format: "%.1f", Date().timeIntervalSince(self.startedAt)))s on attempt \(thisAttempt)")
                self.onReady?()
                return
            }
            if Date().timeIntervalSince(startedAt) > attemptTimeout {
                timer.invalidate()
                trace("attempt \(thisAttempt): no response after \(Int(attemptTimeout))s, killing pid \(p.processIdentifier)")
                self.retryOrFail("The backend did not respond within \(Int(attemptTimeout))s.\(BackendProcess.diagnoseSilentStall())")
            }
        }
    }

    /// Kill whatever is running and try again, up to `maxAttempts`.
    private func retryOrFail(_ reason: String) {
        stop()
        isReady = false
        if attempt < maxAttempts {
            trace("retrying: \(reason)")
            // A short pause: a hung child may still be releasing its file handles.
            DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in self?.start() }
        } else {
            onFailure?("""
                \(reason)

                If a macOS permission dialog is open right now — "DiffusionBear would \
                like to access files in your <volume>" — that is the cause. It blocks the \
                backend until answered, and nothing else will tell you so.

                This app is running from \(Paths.resources.path), which is on \(externalVolumeName). \
                macOS asks for consent on external volumes, and an unanswered prompt looks \
                exactly like a hung app. Move DiffusionBear.app into /Applications to avoid \
                the prompt entirely.

                Tried \(maxAttempts) times. Logs:

                  backend: \(Paths.logFile.path)
                  launch:  \(Paths.support.appendingPathComponent("Logs/launch.log").path)
                """)
        }
    }

    /// Liveness probe. Any HTTP answer at all means uvicorn is serving, which is
    /// all we need to know -- a 404 or 405 still proves the socket is up. Requiring
    /// a specific 200 from a HEAD here is what broke the first launch: FastAPI
    /// registers only GET for a @app.get route, so a HEAD probe can never return
    /// 200 and the app reported "backend did not start" while it was serving fine.
    private final class Probe: @unchecked Sendable {
        private let lock = NSLock()
        private var value = false
        var ok: Bool {
            get { lock.lock(); defer { lock.unlock() }; return value }
            set { lock.lock(); value = newValue; lock.unlock() }
        }
    }

    private static func isPortAnswering(_ port: Int) -> Bool {
        answers(path: "/api/version", port: port)
    }

    private static func answers(path: String) -> Bool {
        answers(path: path, port: backendPort)
    }

    private static func answers(path: String, port: Int) -> Bool {
        var request = URLRequest(url: portURL(port).appendingPathComponent(path))
        request.httpMethod = "GET"
        request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        request.timeoutInterval = pollInterval + 0.5
        let done = DispatchSemaphore(value: 0)
        let box = Probe()
        URLSession.shared.dataTask(with: request) { _, response, error in
            box.ok = (error == nil && response != nil)
            done.signal()
        }.resume()
        _ = done.wait(timeout: .now() + 2)
        return box.ok
    }

    func stop() {
        pollTimer?.invalidate(); pollTimer = nil
        guard let p = process, p.isRunning else { return }
        p.terminate()
        // Give uvicorn a moment to shut down its workers, then insist.
        let deadline = Date().addingTimeInterval(8)
        while p.isRunning && Date() < deadline {
            usleep(150_000)
        }
        if p.isRunning {
            kill(p.processIdentifier, SIGKILL)
        }
        try? logHandle?.close()
        logHandle = nil
        process = nil
    }
}

/// Hosts the web view and accepts real file drops at the AppKit level.
///
/// WKWebView's HTML5 drag-and-drop for files is unreliable: dropping a Finder file
/// or a link onto the page can end with the path inserted as literal text in the
/// prompt box and no drop event ever reaching the page. Handling it here, in AppKit,
/// does not depend on WebKit cooperating at all. The paths are handed to the page
/// through window.__mlxDropPaths, which GenerateForm registers.
///
/// A drop that originates INSIDE the page (dragging an image out of the gallery) is
/// consumed by the web view and will not arrive here; that case is handled in
/// JavaScript. This destination is for anything coming from the desktop.
final class DropHostView: NSView {
    /// Called with absolute POSIX paths.
    var onDrop: (([String]) -> Void)?

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        extractPaths(from: sender.draggingPasteboard).isEmpty ? [] : .copy
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        draggingEntered(sender)
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let paths = extractPaths(from: sender.draggingPasteboard)
        guard !paths.isEmpty else { return false }
        onDrop?(paths)
        return true
    }

    private func extractPaths(from pasteboard: NSPasteboard) -> [String] {
        var out: [String] = []
        if let urls = pasteboard.readObjects(forClasses: [NSURL.self],
                                            options: [.urlReadingFileURLsOnly: true]) as? [URL] {
            out.append(contentsOf: urls.map(\.path))
        }
        // Fall back to plain strings, which is what a link drag delivers.
        if out.isEmpty, let text = pasteboard.string(forType: .string) {
            out = text.split(whereSeparator: \.isNewline).map(String.init)
        }
        return out.filter { $0.hasPrefix("/") }
    }
}

// MARK: - Native export bridge

/// Receives `export` requests from the web layer and puts them on a real save panel.
///
/// Why this exists: dragging a gallery image onto the Desktop does not put a file there.
/// macOS builds the drag pasteboard from the DOM element, so the web layer can only ever
/// offer an `http://127.0.0.1:8001/...` URL, and dropping that writes a `.webloc` link
/// stub pointing back at a server that stops the moment the app quits. `DownloadURL` is a
/// Safari-only flavour that Chrome ignores, and WKWebView discards the JS-set variants
/// entirely. None of that is fixable from JavaScript, which is why the reliable path out
/// is native.
///
/// The web layer sends only an image id. The path is resolved here, from the same backend
/// that owns the file, so the shell never has to guess a directory or trust a path
/// supplied by a web page.
/// One gallery image's position, as last reported by the page.
///
/// Cached rather than queried on demand. A drag begins in `mouseDown`, and
/// `evaluateJavaScript` is asynchronous, so there is no way to ask the page "what is under
/// this point?" in time. The page therefore pushes rects whenever cells render and the
/// shell keeps the latest snapshot.
/// The image under the cursor, pushed by the page on every pointermove.
///
/// Preferred over the rect index, which drifts from the live layout and produced the
/// reported "grab N, drop N+4" -- one grid row -- and then, with a 6-column grid, cells
/// that resolved to nothing at all. WebKit exposes no way to convert a mouse point into
/// page coordinates, so the page does the hit-test itself and reports the answer. A
/// pointermove always precedes the mouseDown that starts a drag, so this is current by
/// construction and there is no cache to reconcile.
private var dragCandidates: [URL] = []

final class NativeBridge: NSObject, WKScriptMessageHandler {
    /// Called with an image id. Returns nil if the id is not a plain hex identifier.
    var resolveFileURL: ((String) -> URL?)?
    /// Called once the copy has finished or failed.
    var onResult: ((String, Bool, String?) -> Void)?
    /// Called once a batch export finishes.
    var onBatchResult: ((Int, Int, String?) -> Void)?
    /// Supplies the key window for the save panel's sheet presentation.
    var windowProvider: (() -> NSWindow?)?
    /// Set by the web view so a drag can be started with a real file on the pasteboard.
    weak var dragHandler: ImageDragHandler?
    /// The file under the cursor, for AppWebView to read at drag time.
    var currentDragCandidate: URL? { dragCandidates.first }
    /// Every selected file the cursor is over.
    var currentDragCandidates: [URL] { dragCandidates }
    /// Maps a point in web-view coordinates to an image id, from the page's rect index.
    /// The rect the drag should appear to start from.
    /// Web-view height, needed to flip page-space rects into view space.

    private var window: NSWindow? { windowProvider?() }

    /// image id -> on-disk file URL, populated by the page as cells become visible.
    ///
    /// Held here rather than in the web view because the two live on different sides of
    /// the bridge and a drag has to start synchronously from a mouseDown, with no
    /// round-trip to JavaScript available in time.
    private var fileURLs: [String: URL] = [:]
    private let lock = NSLock()

    /// NSSavePanel copies preserve extended attributes. Generated exports are local
    /// image/data payloads, not executables, so do not let a quarantined source make
    /// Finder or Archive Utility treat the user's exported copy as untrusted.
    private func stripQuarantine(_ url: URL) {
        _ = removexattr(url.path, "com.apple.quarantine", 0)
    }

    /// Records the on-disk location of an image so a drag can use it immediately.
    func noteFileURL(_ imageId: String, _ url: URL) {
        lock.lock()
        defer { lock.unlock() }
        // Bounded: the gallery can hold thousands of images and this map is per-session.
        if fileURLs.count > 512 { fileURLs.removeAll(keepingCapacity: true) }
        fileURLs[imageId] = url
    }

    func fileURL(for imageId: String) -> URL? {
        lock.lock()
        defer { lock.unlock() }
        return fileURLs[imageId]
    }

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        guard message.name == "native",
              let body = message.body as? [String: Any],
              let action = body["action"] as? String
        else { return }

        // `fileUrl` has no imageId of its own on some paths, so resolve it before the
        // shared guard below, which requires one.
        switch action {
        case "dragCandidate":
            let urls = (body["fileUrls"] as? [String] ?? [])
                .compactMap { URL(string: $0) }
                .filter(\.isFileURL)
            if !urls.isEmpty {
                dragCandidates = urls
            } else if let raw = (body["fileUrl"] as? String).flatMap({ URL(string: $0) }),
                      raw.isFileURL {
                // Only a real file:// path may reach the pasteboard.
                dragCandidates = [raw]
            } else {
                dragCandidates = []
            }
            return

        case "registerImage":
            guard let imageId = body["imageId"] as? String,
                  let fileUrl = body["fileUrl"] as? String,
                  let url = URL(string: fileUrl), url.isFileURL else { return }
            noteFileURL(imageId, url)
            return


        case "export":
            guard let imageId = body["imageId"] as? String else { return }
            guard imageId.range(of: "^[0-9a-f]{8,64}$", options: .regularExpression) != nil else {
                onResult?(imageId, false, "invalid image id")
                return
            }
            guard let source = resolveFileURL?(imageId) else {
                onResult?(imageId, false, "image not found")
                return
            }
            guard FileManager.default.fileExists(atPath: source.path) else {
                onResult?(imageId, false, "image file is missing")
                return
            }

            let panel = NSSavePanel()
            panel.nameFieldStringValue = source.lastPathComponent
            panel.canCreateDirectories = true
            panel.title = "Export image"
            NSApp.activate(ignoringOtherApps: true)
            panel.beginSheetModal(for: window ?? NSApp.keyWindow ?? NSWindow()) { response in
                guard response == .OK, let destination = panel.url else {
                    self.onResult?(imageId, false, nil)   // user dismissed; not an error
                    return
                }
                do {
                    // Replace rather than append: re-exporting the same image twice
                    // should overwrite, not produce "name 2.png".
                    let temporary = destination.deletingLastPathComponent()
                        .appendingPathComponent(".diffusionbear-export-\(UUID().uuidString).tmp")
                    do {
                        try FileManager.default.copyItem(at: source, to: temporary)
                        if FileManager.default.fileExists(atPath: destination.path) {
                            _ = try FileManager.default.replaceItemAt(destination, withItemAt: temporary)
                        } else {
                            try FileManager.default.moveItem(at: temporary, to: destination)
                        }
                        self.stripQuarantine(destination)
                        self.onResult?(imageId, true, destination.path)
                    } catch {
                        try? FileManager.default.removeItem(at: temporary)
                        throw error
                    }
                } catch {
                    self.onResult?(imageId, false, error.localizedDescription)
                }
            }

        case "exportFile":
            guard let fileUrlString = body["fileUrl"] as? String,
                  let source = URL(string: fileUrlString), source.isFileURL else { return }
            let imageId = body["imageId"] as? String ?? "file"
            // The web view may ask the shell to save generated archives, but not to
            // copy arbitrary local files. Keep this bridge limited to the layer ZIP
            // naming contract produced by the backend.
            guard source.lastPathComponent.range(of: "^[0-9a-f]{8,64}\\.layers\\.zip$", options: .regularExpression) != nil else {
                onResult?(imageId, false, "unsupported file export")
                return
            }
            guard FileManager.default.fileExists(atPath: source.path) else {
                onResult?(imageId, false, "file is missing")
                return
            }

            let panel = NSSavePanel()
            panel.nameFieldStringValue = source.lastPathComponent
            panel.canCreateDirectories = true
            panel.title = "Export file"
            NSApp.activate(ignoringOtherApps: true)
            panel.beginSheetModal(for: window ?? NSApp.keyWindow ?? NSWindow()) { response in
                guard response == .OK, let destination = panel.url else {
                    self.onResult?(imageId, false, nil)
                    return
                }
                do {
                    let sourcePath = (source.path as NSString).resolvingSymlinksInPath
                    let destinationPath = (destination.path as NSString).resolvingSymlinksInPath
                    if sourcePath == destinationPath {
                        self.onResult?(imageId, true, destination.path)
                        return
                    }
                    let temporary = destination.deletingLastPathComponent()
                        .appendingPathComponent(".diffusionbear-export-\(UUID().uuidString).tmp")
                    do {
                        try FileManager.default.copyItem(at: source, to: temporary)
                        if FileManager.default.fileExists(atPath: destination.path) {
                            _ = try FileManager.default.replaceItemAt(destination, withItemAt: temporary)
                        } else {
                            try FileManager.default.moveItem(at: temporary, to: destination)
                        }
                        self.stripQuarantine(destination)
                        self.onResult?(imageId, true, destination.path)
                    } catch {
                        try? FileManager.default.removeItem(at: temporary)
                        throw error
                    }
                } catch {
                    self.onResult?(imageId, false, error.localizedDescription)
                }
            }

        case "exportImages":
            guard let imageIds = body["imageIds"] as? [String], !imageIds.isEmpty else { return }
            let sources = imageIds.compactMap { imageId -> URL? in
                guard imageId.range(of: "^[0-9a-f]{8,64}$", options: .regularExpression) != nil else { return nil }
                guard let source = resolveFileURL?(imageId) else { return nil }
                guard FileManager.default.fileExists(atPath: source.path) else { return nil }
                return source
            }
            guard !sources.isEmpty else {
                onBatchResult?(0, imageIds.count, "images not found")
                return
            }

            let panel = NSOpenPanel()
            panel.canChooseFiles = false
            panel.canChooseDirectories = true
            panel.allowsMultipleSelection = false
            panel.canCreateDirectories = true
            panel.prompt = "Save"
            panel.message = "Choose a folder for the selected images."
            panel.title = "Save selected images"
            NSApp.activate(ignoringOtherApps: true)
            panel.beginSheetModal(for: window ?? NSApp.keyWindow ?? NSWindow()) { response in
                guard response == .OK, let destination = panel.url else {
                    self.onBatchResult?(0, sources.count, nil)
                    return
                }
                var copied = 0
                var failures: [String] = []
                for source in sources {
                    var target = destination.appendingPathComponent(source.lastPathComponent)
                    if FileManager.default.fileExists(atPath: target.path) {
                        let base = target.deletingPathExtension().lastPathComponent
                        let ext = target.pathExtension
                        var suffix = 2
                        repeat {
                            let name = ext.isEmpty ? "\(base) (\(suffix))" : "\(base) (\(suffix)).\(ext)"
                            target = destination.appendingPathComponent(name)
                            suffix += 1
                        } while FileManager.default.fileExists(atPath: target.path)
                    }
                    do {
                        try FileManager.default.copyItem(at: source, to: target)
                        self.stripQuarantine(target)
                        copied += 1
                    } catch {
                        failures.append("\(source.lastPathComponent): \(error.localizedDescription)")
                    }
                }
                self.onBatchResult?(copied, sources.count, failures.isEmpty ? nil : failures.joined(separator: "; "))
            }

        default:
            break
        }
    }

}

/// Starts real file drags out of the web view.
///
/// This exists because JavaScript cannot do it. macOS builds a web drag's pasteboard from
/// the DOM element, so the best a gallery image can be dragged out as is an
/// `http://127.0.0.1:8001/...` URL. Finder, the Desktop and anything that saves bytes all
/// treat that as a link and write a `.webloc` stub; only clients that will go and fetch it
/// over HTTP (a web view, a mail composer embedding a remote image) appear to "work", and
/// those break the moment the app stops. `DownloadURL` is Safari-only and WKWebView
/// discards JS-set flavours, so there is no web-layer workaround.
///
/// WebKit's own drag is suppressed in CSS (`-webkit-user-drag: none` on the cells) and the
/// gesture is taken over here, where a real `NSURL` can be put on the pasteboard.
///
/// The drag image is the full-resolution file, not the thumbnail: the cell only has the
/// thumbnail decoded at that point, and dragging a 512px preview is what made this feel
/// broken even when it worked.
final class ImageDragHandler: NSObject, NSDraggingSource {
    func draggingImage(_ url: URL) -> NSImage {
        if let image = NSImage(contentsOf: url) { return image }
        return NSImage(size: NSSize(width: 64, height: 64))
    }

    // MARK: NSDraggingSource

    func draggingSession(_ session: NSDraggingSession,
                         sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation {
        // Inside our own window a drag means nothing -- there is no in-app drop target for
        // images -- so it must not animate back. Everywhere else is a copy, because the
        // drag source is a file on disk and the original is never moved.
        context == .withinApplication ? [] : .copy
    }
}

/// Forwards `WKScriptMessage` to the real handler without retaining it.
///
/// WKUserContentController retains every handler it is given, so registering
/// AppDelegate directly would create a cycle that outlives the window.
final class ScriptMessageProxy: NSObject, WKScriptMessageHandler {
    weak var target: WKScriptMessageHandler?

    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        target?.userContentController(userContentController, didReceive: message)
    }
}

// MARK: - Menus

/// Hosts the web view and contributes text-editing actions to the context menu.
///
/// The bare shell sets no NSMenu at all, which is why copy/paste did not work:
/// with no Edit menu there is nothing for ⌘C/⌘V to route to, and WebKit's own
/// context menu has no Cut/Copy/Paste for editable fields to fall back on.
///
/// This *appends* to whatever menu WebKit builds rather than replacing it, so
/// link and image context items keep working. Each item has a nil target, so the
/// responder chain decides whether it is enabled -- the actions are greyed out
/// when the click was not in a text field.
final class AppWebView: WKWebView {
    /// Set by the app delegate. Nil disables native dragging entirely, which is what the
    /// browser dev server does -- there is no bridge, so there is nothing to drag.
    weak var dragHandler: ImageDragHandler?
    var rectProvider: ((String) -> NSRect?)?
    /// Resolves an image id to its on-disk file, for the drag source.
    var fileURLProvider: ((String) -> URL?)?
    /// The file under the cursor as last reported by the page; preferred when present.
    var dragCandidateProvider: (() -> URL?)?

    override func menu(for event: NSEvent) -> NSMenu? {
        let menu = super.menu(for: event) ?? NSMenu(title: "")
        let alreadyThere = Set(menu.items.map(\.title))
        let wanted: [(String, Selector, String)] = [
            ("Cut", #selector(NSText.cut(_:)), "x"),
            ("Copy", #selector(NSText.copy(_:)), "c"),
            ("Paste", #selector(NSText.paste(_:)), "v"),
            ("Select All", #selector(NSText.selectAll(_:)), "a"),
        ].filter { !alreadyThere.contains($0.0) }
        guard !wanted.isEmpty else { return menu }
        menu.addItem(.separator())
        for (title, action, key) in wanted {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.target = nil
            menu.addItem(item)
        }
        return menu
    }
}

/// The app menu bar. Without this there is no Edit menu, which is the root cause
/// of copy/paste not working -- ⌘C/⌘V/⌘A and the Edit menu both need somewhere to
/// send their actions.
private func installMainMenu(delegate: AppDelegate) {
    let mainMenu = NSMenu()

    // Application menu (DiffusionBear ▸ About/Settings/Quit)
    let appItem = NSMenuItem()
    mainMenu.addItem(appItem)
    let appMenu = NSMenu(title: "DiffusionBear")
    appMenu.addItem(withTitle: "About DiffusionBear", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
    appMenu.addItem(.separator())
    let settingsItem = appMenu.addItem(withTitle: "Settings…", action: #selector(AppDelegate.openSettings(_:)), keyEquivalent: ",")
    settingsItem.target = delegate
    appMenu.addItem(.separator())
    appMenu.addItem(withTitle: "Hide DiffusionBear", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    let hideOthers = appMenu.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
    hideOthers.keyEquivalentModifierMask = [.command, .option]
    appMenu.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
    appMenu.addItem(.separator())
    appMenu.addItem(withTitle: "Quit DiffusionBear", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    appItem.submenu = appMenu

    // File
    let fileItem = NSMenuItem()
    mainMenu.addItem(fileItem)
    let fileMenu = NSMenu(title: "File")
    fileMenu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
    fileItem.submenu = fileMenu

    // Edit menu -- this is what makes copy/paste work at all.
    let editItem = NSMenuItem()
    mainMenu.addItem(editItem)
    let editMenu = NSMenu(title: "Edit")
    editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
    let redo = editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
    redo.keyEquivalentModifierMask = [.command, .shift]
    editMenu.addItem(.separator())
    editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
    editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
    editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
    editMenu.addItem(withTitle: "Paste and Match Style", action: #selector(NSTextView.pasteAsPlainText(_:)), keyEquivalent: "v")
    editMenu.addItem(withTitle: "Delete", action: #selector(NSText.delete(_:)), keyEquivalent: "")
    editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
    editItem.submenu = editMenu

    // View
    let viewItem = NSMenuItem()
    mainMenu.addItem(viewItem)
    let viewMenu = NSMenu(title: "View")
    let tabs: [(String, String, String)] = [
        ("Generate", "generate", "1"),
        ("Browser", "browser", "2"),
        ("Models", "models", "3"),
        ("Parameters", "params", "4"),
    ]
    for (title, tabId, key) in tabs {
        let item = viewMenu.addItem(withTitle: title, action: #selector(AppDelegate.selectTab(_:)), keyEquivalent: key)
        item.target = delegate
        item.representedObject = tabId
    }
    viewMenu.addItem(.separator())
    let actualSizeItem = viewMenu.addItem(withTitle: "Actual Size", action: #selector(AppDelegate.resetZoom(_:)), keyEquivalent: "0")
    actualSizeItem.target = delegate
    viewMenu.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
    #if DEBUG
    viewMenu.addItem(.separator())
    viewMenu.addItem(withTitle: "Reload Interface", action: #selector(WKWebView.reloadFromOrigin(_:)), keyEquivalent: "r")
    #endif
    viewItem.submenu = viewMenu

    // Window
    let windowItem = NSMenuItem()
    mainMenu.addItem(windowItem)
    let windowMenu = NSMenu(title: "Window")
    windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
    windowMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
    windowMenu.addItem(.separator())
    windowMenu.addItem(withTitle: "Bring All to Front", action: #selector(NSApplication.arrangeInFront(_:)), keyEquivalent: "")
    windowItem.submenu = windowMenu
    NSApp.windowsMenu = windowMenu

    // Help
    let helpItem = NSMenuItem()
    mainMenu.addItem(helpItem)
    let helpMenu = NSMenu(title: "Help")
    let licencesItem = helpMenu.addItem(withTitle: "Model Licences…", action: #selector(AppDelegate.openModelLicences(_:)), keyEquivalent: "")
    licencesItem.target = delegate
    helpMenu.addItem(.separator())
    let githubItem = helpMenu.addItem(withTitle: "DiffusionBear on GitHub", action: #selector(AppDelegate.openGitHub(_:)), keyEquivalent: "")
    githubItem.target = delegate
    helpItem.submenu = helpMenu
    NSApp.helpMenu = helpMenu

    NSApp.mainMenu = mainMenu
}

// MARK: - UI

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuItemValidation, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, NSWindowDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var nativeBridge: NativeBridge!
    private var nativeDragHandler: ImageDragHandler!
    private var dragMonitors: [Any] = []
    private var auxiliaryWindows: [NSWindow] = []
    /// Where the press landed, in web-view coordinates.
    private var pressOrigin: NSPoint = .zero
    private var pressArmed = false
    private static let dragThreshold: CGFloat = 4

    /// Observes the drag gesture at the AppKit level instead of on the web view.
    ///
    /// Overriding mouseDown/mouseDragged on a WKWebView subclass does not work: the view
    /// hit-tests to an internal content subview, so a press on the page never reaches the
    /// subclass and no drag is ever started. That is why this produced nothing at all.
    ///
    /// A local monitor sees the event before dispatch and can return it UNCHANGED, so the
    /// page still receives every click, selection and scroll exactly as before. Nothing
    /// is consumed; the monitor only starts a native drag when a press that began on an
    /// image turns into a movement.
    private func installDragMonitor() {
        let types: NSEvent.EventTypeMask = [.leftMouseDown, .leftMouseDragged, .leftMouseUp]

        if let monitor = NSEvent.addLocalMonitorForEvents(matching: types, handler: { [weak self] event in
            guard let self, let webView = self.webView as? AppWebView else { return event }
            switch event.type {
            case .leftMouseDown:
                let point = webView.convert(event.locationInWindow, from: nil)
                self.pressOrigin = point
                // Armed only if the page says an image is under the cursor. That value is
                // pushed on pointermove, so it is current at press time.
                self.pressArmed = !self.nativeBridge.currentDragCandidates.isEmpty
            case .leftMouseDragged:
                guard self.pressArmed, let handler = self.nativeDragHandler else { break }
                let point = webView.convert(event.locationInWindow, from: nil)
                guard hypot(point.x - self.pressOrigin.x, point.y - self.pressOrigin.y) > Self.dragThreshold else { break }
                let urls = self.nativeBridge.currentDragCandidates
                    .filter { FileManager.default.fileExists(atPath: $0.path) }
                guard !urls.isEmpty else { break }
                self.pressArmed = false   // one drag per press
                self.beginDrag(urls: urls, at: point, in: webView, event: event, source: handler)
            case .leftMouseUp:
                self.pressArmed = false
            default:
                break
            }
            return event   // never consumed: the page keeps normal behaviour
        }) {
            dragMonitors.append(monitor)
        }
    }

    private func beginDrag(urls: [URL], at point: NSPoint, in view: NSView, event: NSEvent, source: NSDraggingSource) {
        // Containment: these URLs arrive from the page (untrusted). Only stage
        // files inside the user's home or a mounted volume on the pasteboard.
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().path
        let volumes = URL(fileURLWithPath: "/Volumes").resolvingSymlinksInPath().path
        let allowed = urls.filter { url in
            let p = url.resolvingSymlinksInPath().path
            return p.hasPrefix(home + "/") || p.hasPrefix(volumes + "/")
        }
        let maxSide: CGFloat = 220
        let items = allowed.map { url -> NSDraggingItem in
            let image = NSImage(contentsOf: url) ?? NSImage(size: NSSize(width: 64, height: 64))
            let scale = min(1, maxSide / max(image.size.width, image.size.height, 1))
            let item = NSDraggingItem(pasteboardWriter: url as NSURL)
            item.setDraggingFrame(
                NSRect(x: point.x, y: point.y, width: image.size.width * scale, height: image.size.height * scale),
                contents: image)
            return item
        }
        view.beginDraggingSession(with: items, event: event, source: source)
    }
    private let backend = BackendProcess()
    private var statusLabel: NSTextField!
    private var activityToken: NSObjectProtocol?

    /// Drop cached responses for the local UI, keeping cookies and localStorage.
    ///
    /// The backend now serves index.html with no-store, but a copy cached before
    /// that fix can still be in the persistent data store, and WKWebView will happily
    /// render last build's JavaScript against this build's API -- which is exactly the
    /// "Load failed, 0 images" state, with every endpoint returning 200. Only the
    /// caches are removed; localStorage holds user preferences and image tags, so it
    /// must survive.
    private func purgeInterfaceCache() {
        // Only the caches. WKWebsiteDataStore exposes allWebsiteDataTypes() but not
        // per-cache-type constants, so build the removal set by subtraction and keep
        // what holds user state: localStorage (preferences, image tags), session
        // storage, cookies and IndexedDB.
        let available = WKWebsiteDataStore.allWebsiteDataTypes()
        let keep = Set<String>(
            [WKWebsiteDataTypeLocalStorage,
             WKWebsiteDataTypeSessionStorage,
             WKWebsiteDataTypeCookies,
             WKWebsiteDataTypeIndexedDBDatabases]
                .filter { available.contains($0) }
        )
        let types = WKWebsiteDataStore.allWebsiteDataTypes().subtracting(keep)
        guard !types.isEmpty else { return }
        WKWebsiteDataStore.default().removeData(ofTypes: types, modifiedSince: .distantPast) {
            trace("purged \(types.count) web view cache type(s); kept localStorage, cookies and IndexedDB")
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        installMainMenu(delegate: self)
        // Before anything can bind the port. A stray from a previous launch holds
        // 8001, the new child cannot bind, and the old one answers every probe --
        // indistinguishable from a backend that refuses to start.
        BackendProcess.reapStrayBackends()
        purgeInterfaceCache()
        // Hold a user-initiated activity for the app's whole life. Without this,
        // macOS is free to App-Nap this process (and its backend child) whenever
        // the window is occluded or the app is not frontmost, which stalls the
        // model and makes a launch look like a hang.
        activityToken = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled],
            reason: "Local image generation backend is running")
        buildWindow()

        // Walk up the port ladder rather than refusing to launch. 8001 is a popular
        // port and a dev server, an older build, or an unrelated app may hold it;
        // none of those should stop this one from starting. A rung already serving
        // OUR backend is reused instead, so opening the app twice does not leave two
        // engines resident with two copies of the model in memory.
        if let chosen = BackendProcess.chooseBackendPort() {
            if chosen != backendPort {
                NSLog("DiffusionBear: port \(backendPort) is unavailable; using \(chosen) instead")
            }
            backendPort = chosen
        } else {
            let rungs = PortProbe.ladder().map(String.init).joined(separator: ", ")
            showBlockingError(
                title: "No free port",
                message: """
                Every port this app tries is taken by another program: \(rungs).

                Stop one of them, or restart this app, then try again.
                """)
            return
        }

        let openReadyUI: () -> Void = { [weak self] in
            guard let self else { return }
            self.setStatus(nil)
            self.wireNativeBridge()
            self.installDragMonitor()
            self.webView.load(URLRequest(url: backendURL))
            NSApp.activate(ignoringOtherApps: true)
        }

        if BackendProcess.answersAsOurs(backendPort) {
            trace("reusing existing DiffusionBear backend on port \(backendPort)")
            openReadyUI()
            return
        }

        setStatus("Starting the local engine…", spinner: true)
        if isOnExternalVolume {
            // Ask for the volume up front and say why. A blocked prompt is
            // indistinguishable from a hung app otherwise.
            NSApp.activate(ignoringOtherApps: true)
            setStatus("""
                Waiting for macOS permission to read \(externalVolumeName).
                Click Allow if a dialog appeared — DiffusionBear cannot start until you do.
                """, spinner: true)
            requestAccessToOwnBundle()
        }
        backend.onReady = openReadyUI
        backend.onFailure = { [weak self] message in
            self?.showBlockingError(title: "DiffusionBear could not start", message: message)
        }
        backend.start()
    }

    func applicationWillTerminate(_ notification: Notification) {
        for monitor in dragMonitors { NSEvent.removeMonitor(monitor) }
        dragMonitors = []
        // Stop the child first: the SDXL and Qwen engines are its grandchildren and
        // hold ~10 GB each, so an orphaned backend would leak them.
        backend.stop()
        if let token = activityToken {
            ProcessInfo.processInfo.endActivity(token)
            activityToken = nil
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    // MARK: window

    private func buildWindow() {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .default()   // keep logins/session across launches

        // Native export bridge. Registered before the web view exists, because
        // WKUserContentController has to be configured on the configuration object that
        // creates the view -- adding the handler to `webView.configuration` afterwards
        // throws, the web view having already copied it.
        //
        // A weak proxy is used because WKUserContentController retains its handlers, and
        // AppDelegate owns the web view: a direct reference would be a retain cycle that
        // keeps the whole app alive after the last window closes.
        let bridgeProxy = ScriptMessageProxy()
        nativeBridge = NativeBridge()
        nativeBridge.windowProvider = { [weak self] in self?.window }
        bridgeProxy.target = nativeBridge
        config.userContentController.add(bridgeProxy, name: "native")
        webView = AppWebView(frame: NSRect(x: 0, y: 0, width: 1280, height: 840), configuration: config)
        webView.navigationDelegate = self
        // A UI delegate is mandatory, not cosmetic. Without it WebKit does NOT show a
        // panel: window.confirm() resolves to false synchronously and window.alert()
        // does nothing at all. That silently disabled every destructive action in the
        // app, because each one is guarded by `if (!window.confirm(...)) return`.
        // Symptoms seen: the recovery queue's "clear all" buttons did nothing, and
        // the experimental-model launch gate at GenerateForm.jsx modelLaunchBlocked()
        // rejected every launch with no explanation shown.
        webView.uiDelegate = self
        webView.autoresizingMask = [.width, .height]

        // Native drag wiring. The page reports which file is under the cursor on every
        // pointermove; WKWebView has no DOM the shell could hit-test against.
        let dragHandler = ImageDragHandler()
        nativeDragHandler = dragHandler
        if let appWebView = webView as? AppWebView {
            appWebView.dragHandler = dragHandler
                    appWebView.fileURLProvider = { [weak self] imageId in
                self?.nativeBridge.fileURL(for: imageId)
            }
        }

        let content = DropHostView(frame: NSRect(x: 0, y: 0, width: 1280, height: 840))
        content.onDrop = { [weak self] paths in
            guard let self else { return }
            trace("native drop: \(paths.count) path(s)")
            // Serialize the paths as a JSON array instead of hand-building a JS
            // literal: JSON string escaping (quotes, backslashes, control
            // characters) is valid JavaScript, so a dropped filename can no
            // longer break out of the string literal and inject script into
            // the page (the old code escaped single quotes only, never
            // backslashes).
            let payload = (try? JSONSerialization.data(withJSONObject: paths))
                .flatMap { String(data: $0, encoding: .utf8) } ?? "[]"
            self.webView.evaluateJavaScript(
                "window.__mlxDropPaths && window.__mlxDropPaths(\(payload))",
                completionHandler: { value, error in
                    if let error { NSLog("DiffusionBear: native drop handoff failed: %@", String(describing: error)) }
                    else { trace("native drop handed to the page") }
                })
        }
        // Give the web view a real frame. It used to be created with .zero and only
        // given an autoresizing mask, which left it zero-sized forever -- the window
        // opened and the page loaded, but nothing was ever drawn. autoresizing
        // adjusts relative to the current frame, so it can never rescue a zero one.
        webView.frame = content.bounds
        content.addSubview(webView)
        content.registerForDraggedTypes([.fileURL, .string, .URL])

        statusLabel = NSTextField(labelWithString: "")
        statusLabel.font = .systemFont(ofSize: 13, weight: .medium)
        statusLabel.textColor = .secondaryLabelColor
        statusLabel.alignment = .center

        // Default width chosen by measurement, not taste.
        //
        // The Generate form switches to two columns at >=1024px, which squeezes the
        // parameter column to 450-570px -- and the nine aspect-ratio buttons need about
        // 625px. At the old 1280 default they wrapped onto a second line. Measured across
        // widths: one line at 900 (single column), WRAPPED 1024-1280, one line again from
        // 1366 up. 1400 clears it with room to spare.
        //
        // Clamped to the screen so a 1400pt default cannot open off the edge of a 1280pt
        // display.
        let screenFrame = NSScreen.main?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let contentWidth = min(CGFloat(1400), screenFrame.width)
        let contentHeight = min(CGFloat(900), screenFrame.height)

        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: contentWidth, height: contentHeight),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered, defer: false)
        window.title = "DiffusionBear"
        // The window was un-draggable: titlebarAppearsTransparent + hidden title
        // left nothing that looked like a title bar to grab. Dragging the window
        // background is the fix that works regardless of how the title bar is drawn,
        // and it is the behaviour every borderless-ish window should have.
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 900, height: 600)
        window.contentView = content
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(webView)
    }


    /// Touch one file inside the bundle so macOS raises the volume's consent prompt
    /// now, while the status line can explain it, instead of surfacing it as a
    /// mystery block inside the child process later.
    ///
    /// Note the path: Info.plist lives at Contents/Info.plist, not under Resources,
    /// so probing Resources/Info.plist silently returned early and the whole check
    /// was a no-op. Probe main.py -- a file the backend genuinely needs, in the
    /// directory it genuinely runs from.
    /// Resolves an image id to a real file URL, by asking the backend that owns it.
///
/// The shell never constructs a path itself. The gallery lives on an external volume the
/// shell has no business knowing the layout of, and the directory name can change
/// (DIFFUSIONBEAR_DATA_DIR). Asking keeps one source of truth and means a path can never
/// disagree with where the file actually is.
private func wireNativeBridge() {
    nativeBridge.dragHandler = nativeDragHandler

    /// Asks the page which image sits under a point in web-view coordinates.
    ///
    /// Synchronous by design and it has to stay that way: it is called from mouseDown, and
    /// a drag cannot wait for a JavaScript round-trip. So the page keeps a small in-memory
    /// index of "element rect -> image id" updated as cells render, and this reads it via a
    /// cached snapshot rather than evaluating JavaScript.

    nativeBridge.resolveFileURL = { imageId in
        guard let data = try? Data(contentsOf: backendURL.appendingPathComponent("api/images/\(imageId)/file-url")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let fileUrl = json["file_url"] as? String,
              let url = URL(string: fileUrl), url.isFileURL
        else { return nil }
        return url
    }
    nativeBridge.onResult = { imageId, ok, detail in
        if ok {
            trace("exported \(imageId) -> \(detail ?? "?")")
        } else if let detail {
            NSLog("DiffusionBear: export of %@ failed: %@", imageId, detail)
        } else {
            trace("export of \(imageId) cancelled")
        }
    }
    nativeBridge.onBatchResult = { copied, total, detail in
        if let detail {
            NSLog("DiffusionBear: batch export copied %d/%d: %@", copied, total, detail)
        } else {
            trace("batch export copied \(copied)/\(total)")
        }
    }
}

private func requestAccessToOwnBundle() {
        let probe = Paths.backend.appendingPathComponent("main.py")
        guard let data = try? Data(contentsOf: probe) else {
            trace("volume probe FAILED for \(probe.path)")
            return
        }
        trace("volume probe ok: read \(data.count) bytes from \(probe.path) on \(externalVolumeName)")
    }

    private func setStatus(_ text: String?, spinner: Bool = false) {
        guard let window else { return }
        if let text {
            statusLabel.stringValue = text
            statusLabel.isHidden = false
            // Size to the text: the volume-permission hint is several lines and a
            // 20pt single-line field would clip it.
            let width = window.contentView?.bounds.width ?? 1280
            let fitting = (text as NSString).boundingRect(
                with: NSSize(width: width - 80, height: .greatestFiniteMagnitude),
                options: [.usesLineFragmentOrigin],
                attributes: [.font: statusLabel.font as Any],
                context: nil)
            let height = max(20, min(120, ceil(fitting.height) + 6))
            statusLabel.frame = NSRect(x: 40, y: (window.contentView?.bounds.height ?? 0) / 2 - height / 2,
                                       width: width - 80, height: height)
            statusLabel.autoresizingMask = [.width, .maxYMargin]
            statusLabel.cell?.wraps = true
            window.contentView?.addSubview(statusLabel)
            window.contentView?.subviews.last { $0 !== webView }?.isHidden = false
        } else {
            statusLabel.isHidden = true
        }
    }

    private func showBlockingError(title: String, message: String) {
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "Open Log Folder")
        alert.addButton(withTitle: "Quit")
        NSApp.activate(ignoringOtherApps: true)
        if alert.runModal() == .alertFirstButtonReturn {
            NSWorkspace.shared.activateFileViewerSelecting([Paths.logFile])
        }
        NSApp.terminate(nil)
    }

    // MARK: navigation

    func webView(_ webView: WKWebView,
                 decidePolicyFor navigationAction: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.cancel); return
        }
        // <a download> links (SVG, layer ZIP, PNG blobs) must be handled via WKDownload
        // with a native NSSavePanel — never handed to NSWorkspace (which has no handler
        // for blob: URLs).
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        // Anything not on our own backend is not ours to load.
        // Allow only our own backend over http(s) on loopback, plus blob: media
        // URLs. Matching on host alone also allowed file://localhost/... into
        // the WKWebView that carries the native WKScriptMessageHandler bridge.
        let scheme = url.scheme?.lowercased() ?? ""
        if ((url.host == "127.0.0.1" || url.host == "localhost") && (scheme == "http" || scheme == "https")) || scheme == "blob" {
            decisionHandler(.allow)
        } else if url.scheme == "http" || url.scheme == "https" || url.scheme == "mailto" {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
        } else {
            decisionHandler(.cancel)
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload,
                  decideDestinationUsing response: URLResponse,
                  suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename.isEmpty ? "export" : suggestedFilename
        panel.canCreateDirectories = true
        panel.title = "Save File"
        NSApp.activate(ignoringOtherApps: true)
        panel.beginSheetModal(for: window ?? NSApp.keyWindow ?? NSWindow()) { result in
            if result == .OK, let url = panel.url {
                try? FileManager.default.removeItem(at: url)
                completionHandler(url)
            } else {
                completionHandler(nil)
            }
        }
    }

    func webView(_ webView: WKWebView,
                 createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        // Blob/object URLs only exist inside this WebView process: the system browser
        // cannot resolve them. Give those previews a real auxiliary window; ordinary
        // absolute links still go to the user's browser.
        if let url = navigationAction.request.url, url.scheme == "blob" {
            let previewWebView = WKWebView(frame: .zero, configuration: configuration)
            let previewWindow = NSWindow(
                contentRect: NSRect(x: 0, y: 0, width: 1000, height: 800),
                styleMask: [.titled, .closable, .resizable, .miniaturizable],
                backing: .buffered,
                defer: false
            )
            previewWindow.title = "DiffusionBear Preview"
            previewWindow.contentView = previewWebView
            previewWindow.isReleasedWhenClosed = false
            previewWindow.delegate = self
            previewWindow.center()
            auxiliaryWindows.append(previewWindow)
            previewWindow.makeKeyAndOrderFront(nil)
            return previewWebView
        }
        if let url = navigationAction.request.url,
           let scheme = url.scheme?.lowercased(),
           scheme == "http" || scheme == "https" {
            // Only hand web URLs to the system browser: a page-supplied URL of
            // any other scheme (file:, custom schemes) must not bypass the
            // navigation policy allowlist.
            NSWorkspace.shared.open(url)
        }
        return nil
    }

func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
          showBlockingError(title: "The interface failed to load", message: "\(error.localizedDescription)")
      }

      func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
          // Marks the document so the page can tell it is running inside the native shell.
          // The drag suppression in CSS is scoped to body.native-shell for exactly this
          // reason: in a browser dev session there is no native drag to fall back to, so
          // removing the element drag there would leave images undraggable entirely.
          webView.evaluateJavaScript(
              "document.body.classList.add('native-shell')",
              completionHandler: nil)
      }


    func windowWillClose(_ notification: Notification) {
        guard let closingWindow = notification.object as? NSWindow else { return }
        auxiliaryWindows.removeAll { $0 === closingWindow }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        // The GPU process can be reclaimed under memory pressure. Reload rather
        // than leaving a blank window.
        webView.reload()
    }

    // MARK: - Menu Actions

    private func dispatchMenuAction(_ detail: [String: String]) {
        guard let webView, webView.url != nil,
              let data = try? JSONSerialization.data(withJSONObject: detail),
              let json = String(data: data, encoding: .utf8)
        else { return }
        let js = "window.dispatchEvent(new CustomEvent('db-menu-action', { detail: \(json) }))"
        webView.evaluateJavaScript(js) { _, error in
            if let error {
                NSLog("DiffusionBear: menu action dispatch failed: %@", String(describing: error))
            }
        }
    }

    @objc func openSettings(_ sender: Any?) {
        dispatchMenuAction(["action": "settings"])
    }

    @objc func selectTab(_ sender: NSMenuItem) {
        guard let tab = sender.representedObject as? String else { return }
        dispatchMenuAction(["action": "tab", "tab": tab])
    }

    @objc func resetZoom(_ sender: Any?) {
        guard let webView, webView.url != nil else { return }
        webView.pageZoom = 1.0
    }

    @objc func openModelLicences(_ sender: Any?) {
        dispatchMenuAction(["action": "licences"])
    }

    @objc func openGitHub(_ sender: Any?) {
        guard let url = URL(string: "https://github.com/OuincheWinch/DiffusionBear") else { return }
        NSWorkspace.shared.open(url)
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(openSettings(_:)),
             #selector(selectTab(_:)),
             #selector(resetZoom(_:)),
             #selector(openModelLicences(_:)):
            return webView?.url != nil
        default:
            return true
        }
    }

    // MARK: - JS dialogs
    //
    // WebKit calls these instead of showing anything itself. The completion handlers
    // must be invoked exactly once: leaving one uncalled hangs the JS thread, and
    // calling it twice traps. Both panels are presented on the main thread because
    // WKWebView delivers them there already, but NSAlert.runModal is not re-entrant,
    // so the JS side must not be blocked from calling in while it is up.

    func webView(_ webView: WKWebView,
                 runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = "DiffusionBear"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.runModal()
        completionHandler()
    }

    func webView(_ webView: WKWebView,
                 runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = "DiffusionBear"
        alert.informativeText = message
        alert.addButton(withTitle: NSLocalizedString("OK", comment: "confirm dialog confirm button"))
        alert.addButton(withTitle: NSLocalizedString("Cancel", comment: "confirm dialog cancel button"))
        alert.alertStyle = .warning
        completionHandler(alert.runModal() == .alertFirstButtonReturn)
    }

    /// <input type="file"> does nothing in a macOS WKWebView unless the UI delegate
    /// presents the panel itself; drag and drop worked, the Add image tile did not.
    func webView(_ webView: WKWebView,
                 runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        NSApp.activate(ignoringOtherApps: true)
        if let window = webView.window {
            panel.beginSheetModal(for: window) { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        } else {
            completionHandler(panel.runModal() == .OK ? panel.urls : nil)
        }
    }

    /// window.prompt() has no native equivalent worth offering, and the app never
    /// calls it. Returning an empty string keeps WebKit from showing a blank panel.
    func webView(_ webView: WKWebView,
                 runJavaScriptTextInputPanelWithPrompt prompt: String,
                 defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (String?) -> Void) {
        completionHandler(nil)
    }
}

// MARK: - entry

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
