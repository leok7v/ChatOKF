import Foundation
import LLM

// Each exits the process itself; the dispatcher in main.swift keeps the order.

// The smallest templated prompt that still elicits a direct answer; the
// empty <think></think> is the reasoning-effort-none form.
func probeWrap(_ user: String) -> String {
    "<|im_start|>user\n\(user)<|im_end|>\n"
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
}

@MainActor func probeVit() throws {
    if args.flag("--vit") {
        let mmproj = args.value("--vit") ?? ""
        let vit = try QwenViT(path: mmproj)
        let c = vit.cfg
        err("[vit] \(c.layers) blocks, \(c.embd) wide, \(c.imageSize)px, "
            + "\(c.mergedTokens) merged tokens -> \(c.projDim)\n")
        let pixPath = args.value("--vit-pixels")
        var pixels = [Float](repeating: 0, count: c.imageSize * c.imageSize * 3)
        if let pixPath {
            let data = try Data(contentsOf: URL(fileURLWithPath: pixPath))
            precondition(data.count == pixels.count * 4,
                         "pixels.bin size mismatch: \(data.count)")
            _ = pixels.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        }
        let t0 = Date()
        let out = vit.forward(pixels: pixels)
        err(String(format: "[vit] forward %.2fs\n", Date().timeIntervalSince(t0)))
        // f16 weights are the only delta, so cos must be ~1; the second forward
        // times the resident steady state.
        if let mvit = try? QwenMetalViT(path: mmproj) {
            let m0 = Date()
            let mout = try mvit.forward(pixels: pixels)
            let m1 = Date()
            _ = try mvit.forward(pixels: pixels)
            err(String(format: "[vit] metal forward %.2fs (warm %.2fs)\n",
                       m1.timeIntervalSince(m0),
                       Date().timeIntervalSince(m1)))
            let mcos = Vectors.cosine(out, mout)
            print(String(format: "VIT metal-vs-cpu cos=%.7f %@", mcos,
                         mcos > 0.999 ? "MATCH" : "MISMATCH"))
            if mcos <= 0.999 { exit(1) }
        } else {
            err("[vit] no Metal device; GPU cross-gate skipped\n")
        }
        if let refPath = args.value("--vit-ref") {
            let data = try Data(contentsOf: URL(fileURLWithPath: refPath))
            var ref = [Float](repeating: 0, count: data.count / 4)
            _ = ref.withUnsafeMutableBytes { data.copyBytes(to: $0) }
            precondition(ref.count == out.count,
                         "ref count \(ref.count) != out \(out.count)")
            let cos = Vectors.cosine(out, ref)
            var worst: Float = 0
            for i in 0 ..< out.count { worst = max(worst, abs(out[i] - ref[i])) }
            print(String(format: "VIT cos=%.7f maxdiff=%.5f %@", cos, worst,
                         cos > 0.9999 ? "MATCH" : "MISMATCH"))
            exit(cos > 0.9999 ? 0 : 1)
        }
        print("VIT ok (no ref given): \(out.count) values")
        exit(0)
    }
}

func tapSums(_ name: String, _ x: [Float]) {
    var sum = 0.0
    var sq = 0.0
    for v in x {
        sum += Double(v)
        sq += Double(v) * Double(v)
    }
    print(String(format: "TAP %@ n=%d sum=%.6f sumsq=%.6f",
                 name, x.count, sum, sq))
}

func writeRows(_ path: String, _ head: (Int, Int), _ values: [Float]) {
    var data = Data()
    for v in [Int32(head.0), Int32(head.1)] {
        withUnsafeBytes(of: v) { b in data.append(contentsOf: b) }
    }
    values.withUnsafeBytes { b in data.append(contentsOf: b) }
    FileManager.default.createFile(atPath: path, contents: data)
}

@MainActor func probeDecoded() throws {
    if let picture = args.value("--decoded") {
        let data = try Data(contentsOf: URL(fileURLWithPath: picture))
        var best = Double.infinity
        var found: (rgb: [UInt8], w: Int, h: Int)? = nil
        for _ in 0 ..< (args.int("--rounds") ?? 5) {
            let t0 = Date()
            found = VisionPreprocess.pixels(data)
            best = min(best, Date().timeIntervalSince(t0) * 1000)
        }
        if let found, let path = args.value("--out") {
            FileManager.default.createFile(atPath: path,
                                           contents: Data(found.rgb))
        }
        print(String(format: "DECODED %d %d ms=%.1f", found?.w ?? 0,
                     found?.h ?? 0, best))
        exit(found == nil ? 1 : 0)
    }
}

func dumpedRows(_ path: String) throws
    -> (rows: Int, width: Int, values: [Float]) {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let head = data.withUnsafeBytes { p in
        (Int(p.loadUnaligned(fromByteOffset: 0, as: Int32.self)),
         Int(p.loadUnaligned(fromByteOffset: 4, as: Int32.self)))
    }
    var ref = [Float](repeating: 0, count: (data.count - 8) / 4)
    _ = ref.withUnsafeMutableBytes { b in
        data.copyBytes(to: b, from: 8..<data.count)
    }
    return (head.0, head.1, ref)
}

struct RowsApart {
    let whole: Double
    let least: Double
    let median: Double
}

func rowsApart(_ tag: String, _ out: [Float], _ ref: [Float],
               width d: Int) -> RowsApart {
    let rows = out.count / d
    var each = [Double](repeating: 0, count: rows)
    var apart: Float = 0
    for r in 0..<rows {
        each[r] = Vectors.cosine(Array(out[(r * d)..<((r + 1) * d)]),
                                 Array(ref[(r * d)..<((r + 1) * d)]))
    }
    for i in 0..<out.count { apart = max(apart, abs(out[i] - ref[i])) }
    let least = each.min() ?? 0
    let sorted = each.sorted()
    let found = RowsApart(whole: Vectors.cosine(out, ref), least: least,
                          median: rows > 0 ? sorted[rows / 2] : 0)
    print(String(format: "%@ rows cos min=%.7f (row %d) mean=%.7f "
                 + "median=%.7f maxdiff=%.5f", tag, least,
                 each.firstIndex(of: least) ?? 0,
                 each.reduce(0, +) / Double(max(1, rows)), found.median,
                 apart))
    return found
}

func rowsApartFromDump(_ tag: String, _ out: [Float], width d: Int,
                       dump: String) throws -> RowsApart {
    let ref = try dumpedRows(dump)
    print("\(tag) ref tokens=\(ref.rows) embd=\(ref.width)")
    precondition(ref.width == d && ref.values.count == out.count,
                 "ref \(ref.rows)x\(ref.width) != out \(out.count / d)x\(d)")
    return rowsApart(tag, out, ref.values, width: d)
}

func verdict(_ tag: String, _ found: RowsApart?, _ match: Bool) -> Int32 {
    if let found {
        print(String(format: "%@ whole cos=%.7f %@", tag, found.whole,
                     match ? "MATCH" : "MISMATCH"))
    }
    return match ? 0 : 1
}

@MainActor func probeCost(_ path: String) {
    let mind = loadedOrExit(path)
    let file = (try? FileManager.default.attributesOfItem(
        atPath: path)[.size] as? Int) ?? 0
    let trained = mind.shape.trainedContext
    print("\(mind.cost.row) bytes a token, \(mind.cost.fixed >> 20) MB "
        + "fixed, a file of \(file >> 20) MB, a context of \(trained)")
    for gb in [8, 16, 24, 32, 36, 48, 64, 96, 128] {
        let fits = mind.cost.most(MemoryCost.spare(ram: gb << 30, file: file))
        print("\(gb) GB: \(fits) tokens fit")
    }
    exit(0)
}

@MainActor func probeNet() async {
    if args.flag("--web") {
        let q = args.value("--web") ?? ""
        print(await Tools.websearch(q, count: 5).text)
        exit(0)
    }
    if args.flag("--wiki") {
        let q = args.value("--wiki") ?? ""
        print(await Tools.wikipediaQuery(
            q, simple: !args.flag("--english")).text)
        exit(0)
    }
    if args.flag("--news") {
        let topic = args.value("--news")
        print(await Tools.news(topic).text)
        exit(0)
    }
    if args.flag("--fetch") {
        let u = args.value("--fetch") ?? ""
        print(await Tools.fetch(u, limit: 1200, offset: 0).text)
        exit(0)
    }
    if args.flag("--weather") {
        let loc = args.value("--weather") ?? ""
        print(await Tools.weather(loc).text)
        exit(0)
    }
}
