import Foundation

func err(_ s: String) { FileHandle.standardError.write(Data(s.utf8)) }

func isModelFile(_ path: String) -> Bool {
    path.hasSuffix(".ggxf") || path.hasSuffix(".gguf")
}

let aliases: [String: [String]] = [
    "--q4-taps": ["--taps"],
    "--q4-greedy": ["--probe", "--raw", "--cpu"],
    "--q4-profile": ["--profile"],
    "--mtp-bench": ["--draft-check", "--with", "head"],
]

let retired: [String: String] = [
    "--q4-park": "--park",
    "--gemma-park-gate": "--park",
    "--gemma-tok": "--tok",
    "--tokenize": "--tok",
    "--decode-profile": "--profile",
    "--mtp-verify": "--draft-check --with head",
    "--mtp-sampled": "--sampled",
    "--assist-bench": "--draft-check --with head",
    "--draft-speed": "--draft-check --with head",
    "--lookup-verify": "--draft-check --with lookup",
    "--lookup-bench": "--draft-check --with lookup",
    "--copy": "--draft-check --with lookup --raw --repeat",
    "--assist-probe": "--draft-agree",
    "--q4-mdraft": "--draft-agree",
]

func expanded(_ words: [String]) -> [String] {
    words.flatMap { word in aliases[word] ?? [word] }
}

func refusals(_ words: [String]) -> [String] {
    words.compactMap { word in
        retired[word].map { now in "\(word) is now \(now)\n" }
    }
}

let scratchKinds = ["chatokf-live", "park-gate"]

func scratchName(_ kind: String, _ pid: pid_t, _ id: UUID) -> String {
    "\(kind)-\(pid)-\(id.uuidString)"
}

func scratchOwner(_ name: String) -> pid_t? {
    var out: pid_t? = nil
    for kind in scratchKinds where name.hasPrefix(kind + "-") {
        let parts = name.dropFirst(kind.count + 1)
            .split(separator: "-", maxSplits: 1).map { part in String(part) }
        if parts.count == 2, let pid = pid_t(parts[0]), pid > 0,
           let id = UUID(uuidString: parts[1]),
           scratchName(kind, pid, id) == name {
            out = pid
        }
    }
    return out
}

func scratchOwned(_ names: [String], by chosen: (pid_t) -> Bool) -> [String] {
    names.filter { name in scratchOwner(name).map(chosen) ?? false }
}

func processLives(_ pid: pid_t) -> Bool {
    kill(pid, 0) == 0 || errno != ESRCH
}

func removeScratch(of chosen: (pid_t) -> Bool) {
    let fm = FileManager.default
    let dir = fm.temporaryDirectory
    let names = (try? fm.contentsOfDirectory(atPath: dir.path)) ?? []
    for name in scratchOwned(names, by: chosen) {
        do {
            try fm.removeItem(at: dir.appendingPathComponent(name))
        } catch {
            err("[scratch] \(name) stays: \(error.localizedDescription)\n")
        }
    }
}

func keepScratchClean() {
    removeScratch { pid in !processLives(pid) }
    atexit { removeScratch { pid in pid == getpid() } }
}

func scratchFolder(_ kind: String) -> URL {
    precondition(scratchKinds.contains(kind), "no sweep knows \(kind)")
    return FileManager.default.temporaryDirectory
        .appendingPathComponent(scratchName(kind, getpid(), UUID()))
}

// The leading '\r' overwrites the last report; the path is clipped from the
// LEFT, the end that repeats, in a fixed width so no tail lingers.
func progressLine(_ done: Int64, _ total: Int64, _ file: String) -> String {
    let gb = 1_000_000_000.0
    let width = 50
    let pct = total > 0 ? Double(done) * 100 / Double(total) : 0
    var name = file
    if name.count > width { name = "..." + String(name.suffix(width - 3)) }
    return String(format: "\r  %5.1f%%  %.2f / %.2f GB  %@", pct,
                  Double(done) / gb, Double(total) / gb,
                  name.padding(toLength: width, withPad: " ", startingAt: 0))
}
