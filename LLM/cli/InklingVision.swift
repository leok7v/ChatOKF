import Foundation
import LLM

@MainActor func probeInklingVit() throws {
    if args.flag("--inkling-vit") {
        let image = args.value("--inkling-vit") ?? ""
        let refPath = args.value("--vit-ref")
        let tokens = args.int("--image-tokens")
            ?? InklingImage.defaultTokens
        let model = args.rest.first ?? ""
        let vit = try InklingViT(path: model)
        let c = vit.cfg
        let px = try vit.pixels(
            try Data(contentsOf: URL(fileURLWithPath: image)),
            tokens: tokens)
        err("[inkling-vit] \(c.layers) blocks, \(c.embd) wide, grid "
            + "\(px.width / c.patch)x\(px.height / c.patch) -> "
            + "\(c.projDim)\n")
        vit.tap = { name, x in
            var sum = 0.0
            var sq = 0.0
            for v in x {
                sum += Double(v)
                sq += Double(v) * Double(v)
            }
            print(String(format: "TAP %@ n=%d sum=%.6f sumsq=%.6f",
                         name, x.count, sum, sq))
        }
        let t0 = Date()
        let out = vit.forward(px)
        err(String(format: "[inkling-vit] forward %.2fs\n",
                   Date().timeIntervalSince(t0)))
        let d = c.projDim
        let rows = out.count / d
        print("INKVIT tokens=\(rows) embd=\(d)")
        var code: Int32 = 0
        if let refPath {
            let data = try Data(contentsOf: URL(fileURLWithPath: refPath))
            let head = data.withUnsafeBytes { p in
                (Int(p.loadUnaligned(fromByteOffset: 0, as: Int32.self)),
                 Int(p.loadUnaligned(fromByteOffset: 4, as: Int32.self)))
            }
            var ref = [Float](repeating: 0, count: (data.count - 8) / 4)
            _ = ref.withUnsafeMutableBytes { b in
                data.copyBytes(to: b, from: 8..<data.count)
            }
            print("INKVIT ref tokens=\(head.0) embd=\(head.1)")
            precondition(head.0 == rows && head.1 == d
                         && ref.count == rows * d,
                         "ref \(head.0)x\(head.1) != out \(rows)x\(d)")
            var least = Double.infinity
            var total = 0.0
            var worst = 0
            for r in 0..<rows {
                let one = Vectors.cosine(Array(out[(r * d)..<((r + 1) * d)]),
                                         Array(ref[(r * d)..<((r + 1) * d)]))
                total += one
                if one < least {
                    least = one
                    worst = r
                }
            }
            let whole = Vectors.cosine(out, ref)
            let match = whole > 0.9999 && least > 0.995
            print(String(format: "INKVIT rows cos min=%.7f (row %d) "
                         + "mean=%.7f", least, worst,
                         total / Double(rows)))
            print(String(format: "INKVIT whole cos=%.7f %@", whole,
                         match ? "MATCH" : "MISMATCH"))
            code = match ? 0 : 1
        }
        exit(code)
    }
    if args.flag("--inkling-vit-metal") {
        exit(try inklingVitMetal(args.value("--inkling-vit-metal") ?? ""))
    }
}

private func rms(_ x: [Float]) -> Double {
    var sq = 0.0
    for v in x { sq += Double(v) * Double(v) }
    return (sq / Double(max(1, x.count))).squareRoot()
}

@MainActor private func inklingVitMetal(_ image: String) throws -> Int32 {
    let tokens = args.int("--image-tokens") ?? InklingImage.defaultTokens
    let model = args.rest.first ?? ""
    let cpu = try InklingViT(path: model)
    let gpu = try InklingMetalViT(path: model)
    let c = cpu.cfg
    let px = try cpu.pixels(try Data(contentsOf: URL(fileURLWithPath: image)),
                            tokens: tokens)
    var taps: [String: [Float]] = [:]
    cpu.tap = { name, x in taps[name] = x }
    let t0 = Date()
    let want = cpu.forward(px)
    let t1 = Date()
    let got = try gpu.forward(px)
    let t2 = Date()
    _ = try gpu.forward(px)
    let d = c.projDim
    let rows = want.count / d
    err(String(format: "[inkling-vit-metal] grid %dx%d, %d tokens: cpu "
               + "%.2fs, metal %.2fs, warm %.2fs\n", px.width / c.patch,
               px.height / c.patch, rows, t1.timeIntervalSince(t0),
               t2.timeIntervalSince(t1), Date().timeIntervalSince(t2)))
    precondition(got.count == want.count,
                 "metal \(got.count) floats, cpu \(want.count)")
    for (name, k) in [("pre_ln", 0), ("layer_out-0", 1),
                      ("layer_out-\(c.layers / 2)", c.layers / 2 + 1),
                      ("encoder_out", c.layers)] {
        let one = Vectors.cosine(try gpu.state(px, layers: k),
                                 taps[name] ?? [])
        print(String(format: "INKVITM %@ cos=%.7f", name, one))
    }
    var least = Double.infinity
    var worst = 0
    for r in 0..<rows {
        let one = Vectors.cosine(Array(got[(r * d)..<((r + 1) * d)]),
                                 Array(want[(r * d)..<((r + 1) * d)]))
        worst = one < least ? r : worst
        least = min(least, one)
    }
    let whole = Vectors.cosine(got, want)
    let ratio = rms(got) / rms(want)
    let pass = whole > 0.999 && least > 0.999 && abs(ratio - 1) < 0.01
    print(String(format: "INKVITM metal-vs-cpu whole cos=%.7f worst row "
                 + "cos=%.7f (row %d) rms ratio=%.5f %@", whole, least,
                 worst, ratio, pass ? "MATCH" : "MISMATCH"))
    return pass ? 0 : 1
}
