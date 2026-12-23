import Foundation
import Metal

struct StateRing {
    let slot0: Int
    let slots: Int
    static let inPlace = StateRing(slot0: 0, slots: 1)
}

final class DispatchSync {
    let concurrent: Bool
    var grouped = false
    var encoder: MTLComputeCommandEncoder
    let profile: GPUProfile?
    var label = ""
    var tensor = ""
    var bytes = 0

    init(concurrent: Bool, encoder: MTLComputeCommandEncoder,
         profile: GPUProfile? = nil) {
        self.concurrent = concurrent
        self.encoder = encoder
        self.profile = profile
    }
}

package struct ProfileRow: Sendable {
    package let kernel: String
    package let tensor: String
    package let bytes: Int
    package let ms: Double
}

final class GPUProfile {
    private let ctx: MetalContext
    private var cb: MTLCommandBuffer
    private(set) var rows: [ProfileRow] = []

    init(ctx: MetalContext) {
        self.ctx = ctx
        cb = ctx.queue.makeCommandBuffer()!
    }

    func open() -> MTLComputeCommandEncoder {
        cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
    }

    func cut(_ s: DispatchSync) {
        s.encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        rows.append(ProfileRow(
            kernel: s.label, tensor: s.tensor, bytes: s.bytes,
            ms: (cb.gpuEndTime - cb.gpuStartTime) * 1000))
        s.tensor = ""
        s.bytes = 0
        cb = ctx.queue.makeCommandBuffer()!
        s.encoder = open()
    }

    func close(_ s: DispatchSync) {
        s.encoder.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }
}

struct MetalEnc {
    let ctx: MetalContext
    let sync: DispatchSync
    var e: MTLComputeCommandEncoder { sync.encoder }

    init(ctx: MetalContext, e: MTLComputeCommandEncoder,
         concurrent: Bool = false) {
        self.ctx = ctx
        sync = DispatchSync(concurrent: concurrent, encoder: e)
    }

    init(ctx: MetalContext, profile: GPUProfile) {
        self.ctx = ctx
        sync = DispatchSync(concurrent: true, encoder: profile.open(),
                            profile: profile)
    }

    static let labels = Flags.on("gpu-labels")
    private func push(_ n: String) {
        sync.label = n
        if MetalEnc.labels { e.pushDebugGroup(n) }
    }
    private func pop() {
        if MetalEnc.labels { e.popDebugGroup() }
        if sync.concurrent && !sync.grouped {
            e.memoryBarrier(scope: .buffers)
        }
        sync.profile?.cut(sync)
    }

    func begin() { sync.grouped = sync.concurrent }

    func end() {
        sync.grouped = false
        if sync.concurrent { e.memoryBarrier(scope: .buffers) }
    }

    static func overrun(threads: Int, most: Int, bytes: Int,
                        room: Int) -> String? {
        threads <= most && bytes <= room ? nil
            : "\(threads) threads of \(most) and \(bytes)B of threadgroup "
                + "memory of \(room)B pass the limit"
    }

    func run(_ name: String, _ pipe: MTLComputePipelineState, grid: MTLSize,
             lanes: Int, groups: Bool, tgmem: Int = 0,
             _ bind: (MTLComputeCommandEncoder) -> Void) {
        let per = MTLSize(width: lanes, height: 1, depth: 1)
        let need = (tgmem + 15) & ~15
        let fault = MetalEnc.overrun(
            threads: lanes, most: pipe.maxTotalThreadsPerThreadgroup,
            bytes: need,
            room: need > 0 ? ctx.device.maxThreadgroupMemoryLength : 0)
        precondition(fault == nil, "\(name): \(fault ?? "")")
        push(name)
        e.setComputePipelineState(pipe)
        bind(e)
        if need > 0 { e.setThreadgroupMemoryLength(need, index: 0) }
        if groups {
            e.dispatchThreadgroups(grid, threadsPerThreadgroup: per)
        } else {
            e.dispatchThreads(grid, threadsPerThreadgroup: per)
        }
        pop()
    }

    func row(_ id: Kernel, _ bufs: [MTLBuffer], _ values: [Int], grid: Int,
             high: Int = 1, lanes: Int? = nil, tgmem: Int? = nil) {
        let spec = Kernels.rows[id.rawValue]
        let made = ctx.kernel(id.rawValue)
        let fields = spec.args.reduce(0) { sum, block in
            sum + block.fields.count
        }
        precondition(bufs.count == spec.binds.count && values.count == fields,
                     "\(spec.name): \(bufs.count) buffers and "
                     + "\(values.count) values for \(spec.binds.count) and "
                     + "\(fields)")
        let width = spec.wide >= 0 ? values[spec.wide] : 0
        let threads = spec.threads(most: made.lanes, room: made.room,
                                   wide: grid, width: width,
                                   asked: lanes ?? spec.lanes)
        run(spec.name, made.pipe,
            grid: MTLSize(width: grid, height: high, depth: 1),
            lanes: threads, groups: spec.rule == .groups,
            tgmem: tgmem ?? spec.tgmem) { e in
            for (bind, buf) in zip(spec.binds, bufs) {
                e.setBuffer(buf, offset: 0, index: bind.index)
            }
            withUnsafeTemporaryAllocation(byteCount: Kernels.blockBytes,
                                          alignment: 8) { mem in
                var next = 0
                for block in spec.args {
                    for field in block.fields {
                        Kernels.put(values[next], field, mem)
                        next += 1
                    }
                    e.setBytes(mem.baseAddress!, length: block.stride,
                               index: block.index)
                }
            }
        }
    }

    private func grid1D(_ name: String, _ n: Int,
                        _ bind: (MTLComputeCommandEncoder) -> Void) {
        push(name)
        let pipe = try! ctx.pipeline(name)
        e.setComputePipelineState(pipe)
        bind(e)
        let w = min(256, pipe.maxTotalThreadsPerThreadgroup)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                          threadsPerThreadgroup:
                            MTLSize(width: w, height: 1, depth: 1))
        pop()
    }

    private func groups(_ name: String, _ groups: Int, tpg: Int,
                        tgmem: Int = 0,
                        _ bind: (MTLComputeCommandEncoder) -> Void) {
        run(name, try! ctx.pipeline(name),
            grid: MTLSize(width: groups, height: 1, depth: 1), lanes: tpg,
            groups: true, tgmem: tgmem, bind)
    }

    static let spanTypes: Set<GGUFType> = [.q8_0, .iq4_nl]

    static let kernelPrefix: [GGUFType: String] = [
        .q2_0: "q2_0", .q2_64: "q2_64", .ptq1_0: "ptq1_0",
        .q4_0: "q4_0", .q8_0: "q8_0", .nvfp4: "nvfp4",
        .iq4_nl: "iq4_nl", .bf16: "bf16", .f16: "f16", .f32: "f32",
        .q2k: "q2_k", .q3k: "q3_k", .q4k: "q4_k", .q5k: "q5_k", .q6k: "q6_k",
        .iq1_s: "iq1_s", .iq1_m: "iq1_m", .iq2_xxs: "iq2_xxs",
        .iq2_xs: "iq2_xs", .iq2_s: "iq2_s", .iq3_xxs: "iq3_xxs",
        .iq3_s: "iq3_s", .iq4_xs: "iq4_xs",
    ]

    static let packedGemvTypes: Set<GGUFType> = [
        .q2_0, .q2_64, .ptq1_0, .q4_0, .bf16, .f16, .f32,
    ]
    static let kqGemvTypes: Set<GGUFType> = [
        .iq1_s, .iq1_m, .q4k, .q5k, .q6k, .q2k, .q3k, .iq2_xxs, .iq2_xs,
        .iq2_s, .iq3_xxs, .iq3_s, .iq4_xs, .q8_0, .iq4_nl,
    ]
    static let narrowPackedTypes: Set<GGUFType> = [
        .q4_0, .q2_0, .q2_64, .ptq1_0,
    ]
    static let narrowKQTypes: Set<GGUFType> = [
        .q4k, .q5k, .q6k, .iq4_xs, .q8_0, .iq4_nl, .q3k, .iq2_s, .iq3_xxs,
        .iq3_s, .iq2_xxs, .iq2_xs, .iq1_s, .iq1_m,
    ]
    static let packedTileTypes: Set<GGUFType> = [
        .q2_0, .q2_64, .ptq1_0, .q4_0, .iq4_nl, .q8_0, .nvfp4,
    ]
    static let kqTileTypes: Set<GGUFType> = [
        .q4k, .q5k, .q6k, .iq4_xs, .q3k, .iq2_s, .iq3_xxs, .iq3_s, .iq2_xxs,
        .iq2_xs, .iq1_s, .iq1_m,
    ]
    static let denseTypes: Set<GGUFType> = [.f16, .bf16, .f32]
    static let kqRowTypes: Set<GGUFType> = [.q2k, .q4k, .q6k]
    static let packedRowTypes: Set<GGUFType> = [
        .q2_0, .q2_64, .ptq1_0, .q4_0, .q8_0, .bf16, .f16, .f32,
    ]

    static func kernel(_ t: GGUFType, _ family: String,
                       in types: Set<GGUFType>) -> String? {
        types.contains(t) ? kernelPrefix[t].map { p in p + family } : nil
    }

    static func typed(_ name: String) -> GGUFType? {
        var out: GGUFType? = nil
        for (type, prefix) in kernelPrefix where name.hasPrefix(prefix + "_") {
            out = type
        }
        return out
    }

    static let ptq1Block = 128

    static func wholeBlocks(_ w: GGUFTensor) {
        precondition(w.type != .ptq1_0 || w.dims[0] % ptq1Block == 0,
                     "\(w.name): a PTQ1_0 row of \(w.dims[0]) weights is "
                     + "not whole blocks of \(ptq1Block)")
    }

    func gemv(_ w: GGUFTensor, x: MTLBuffer, out: MTLBuffer, off: WeightRef,
              xOffBytes: Int = 0, outOffBytes: Int = 0) {
        MetalEnc.wholeBlocks(w)
        sync.tensor = w.name
        sync.bytes = w.byteCount
        if Blocks.superBlocked(w.type) || MetalEnc.spanTypes.contains(w.type) {
            iqGemv(w, x: x, out: out, off: off, xOffBytes: xOffBytes,
                   outOffBytes: outOffBytes)
        } else {
            packedGemv(w, x: x, out: out, off: off, xOffBytes: xOffBytes,
                       outOffBytes: outOffBytes)
        }
    }

    private func packedGemv(_ w: GGUFTensor, x: MTLBuffer, out: MTLBuffer,
                            off: WeightRef, xOffBytes: Int,
                            outOffBytes: Int) {
        let k = w.dims[0], m = w.dims[1]
        var a = GemvArgs(woff: off.local, K: UInt32(k), M: UInt32(m))
        let ty = w.type
        let found = MetalEnc.kernel(ty, "_gemv", in: MetalEnc.packedGemvTypes)
        precondition(found != nil,
                     "MetalEnc.gemv: no kernel for \(ty) (\(w.name))")
        let name = found!
        precondition(ty != .f16 && ty != .f32 || k % 4 == 0,
                     "\(name) reads its row and x as float4, so K must be a "
                     + "multiple of 4; \(w.name) has K \(k)")
        let rows = MetalEnc.gemvRows(ty)
        groups(name, (m + rows - 1) / rows, tpg: 32) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(x, offset: xOffBytes, index: 1)
            e.setBuffer(out, offset: outOffBytes, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
        }
    }

    static let gemvSplitMost = 8

    static let unsplitTypes: Set<GGUFType> = [.iq1_s, .iq1_m, .q4_0]

    static let argGemvTypes = kqGemvTypes.union([.q4_0])

    static func gemvSplit(_ t: GGUFType, m: Int, k: Int) -> Int {
        let groups = (m + 7) / 8, pairs = (k + 511) / 512
        let most = unsplitTypes.contains(t) ? 1 : gemvSplitMost
        var out = 1
        while out < most && groups * out < 256 && 2 * out <= pairs {
            out *= 2
        }
        return out
    }

    static func gemvRows(_ t: GGUFType) -> Int {
        t == .f16 || t == .f32 ? 1 : (t == .ptq1_0 ? 4 : 8)
    }

    private func iqGemv(_ w: GGUFTensor, x: MTLBuffer, out: MTLBuffer,
                        off: WeightRef, xOffBytes: Int, outOffBytes: Int) {
        var a = iqArgs(off, w.type, k: w.dims[0], m: w.dims[1])
        let rows = 8
        let found = MetalEnc.kernel(w.type, "_gemv", in: MetalEnc.kqGemvTypes)
        precondition(found != nil,
                     "MetalEnc.gemv: no kernel for \(w.type) (\(w.name))")
        let split = MetalEnc.gemvSplit(w.type, m: w.dims[1], k: w.dims[0])
        groups(found!, (w.dims[1] + rows - 1) / rows, tpg: 32 * split) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(x, offset: xOffBytes, index: 1)
            e.setBuffer(out, offset: outOffBytes, index: 2)
            e.setBytes(&a, length: MemoryLayout<IQArgs>.stride, index: 3)
        }
    }

    private func iqArgs(_ off: WeightRef, _ ty: GGUFType,
                        k: Int, m: Int) -> IQArgs {
        IQArgs(woff: off.local, K: UInt32(k), M: UInt32(m),
               ty: UInt32(bitPattern: ty.rawValue),
               blk: UInt32(GGUF.rowByteCount(ty, Blocks.superBlock)))
    }


    func gemmRows(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                  off: WeightRef, N: Int, at: GemmAt = GemmAt()) {
        let k = w.dims[0], m = w.dims[1]
        for j in 0 ..< N {
            gemv(w, x: X, out: out, off: off, xOffBytes: at.x + j * k * 4,
                 outOffBytes: at.out + j * m * 4)
        }
    }

    struct GemmAt {
        var x = 0
        var out = 0
    }

    static func hasGemv(_ t: GGUFType) -> Bool {
        Blocks.superBlocked(t) || spanTypes.contains(t)
            || packedGemvTypes.contains(t)
    }

    static let narrowMax = 5

    static func narrowRows() -> Int { 16 }

    func gemmNarrow(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                    off: WeightRef, N: Int, at: GemmAt = GemmAt()) {
        let k = w.dims[0], m = w.dims[1]
        var a = GemvArgs(woff: off.local, K: UInt32(k), M: UInt32(m))
        let rows = w.type == .ptq1_0 ? 8 : MetalEnc.narrowRows()
        let name = (MetalEnc.narrowPackedName(w.type) ?? "") + "\(N)"
        groups(name, (m + rows - 1) / rows, tpg: 32) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(X, offset: at.x, index: 1)
            e.setBuffer(out, offset: at.out, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
        }
    }

    static func narrowPackedName(_ t: GGUFType) -> String? {
        kernel(t, "_gemm_nb_r", in: narrowPackedTypes)
    }

    static func narrowIQName(_ t: GGUFType) -> String? {
        kernel(t, "_gemm_nb_r", in: narrowKQTypes)
    }

    static func narrowShape(_ w: GGUFTensor, N: Int) -> (nw: Bool, sg: Int) {
        let wide = w.dims[0] >= 8192 || (N == 3 && w.dims[1] >= 65536)
        let nw = N == 3 && MetalEnc.fusedTypes.contains(w.type)
        return (nw, nw ? 2 : (N >= 4 || wide ? 8 : 1))
    }

    static let narrowGroups = 16

    static func thin(_ w: GGUFTensor, N: Int) -> Bool {
        let rows = 8 * narrowShape(w, N: N).sg
        return (w.dims[1] + rows - 1) / rows < narrowGroups
    }

    func gemmNarrowIQ(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                      off: WeightRef, N: Int, at: GemmAt = GemmAt()) {
        var a = iqArgs(off, w.type, k: w.dims[0], m: w.dims[1])
        let (nw, sg) = MetalEnc.narrowShape(w, N: N)
        let rows = 8 * sg
        let base = MetalEnc.narrowIQName(w.type)!
        let name = nw ? String(base.dropLast(4)) + "nw_r\(N)"
                      : base + "\(N)s\(sg)"
        groups(name, (w.dims[1] + rows - 1) / rows, tpg: nw ? 32 : 32 * sg,
               tgmem: nw ? 0 : N * 128 * 16) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(X, offset: at.x, index: 1)
            e.setBuffer(out, offset: at.out, index: 2)
            e.setBytes(&a, length: MemoryLayout<IQArgs>.stride, index: 3)
        }
    }

    func gemm(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer, off: WeightRef,
              N: Int, at: GemmAt = GemmAt(),
              exact: Bool = MetalEnc.exactTiles) {
        if N == 1 && MetalEnc.hasGemv(w.type) {
            gemv(w, x: X, out: out, off: off, xOffBytes: at.x,
                 outOffBytes: at.out)
        } else {
            gemmWide(w, X: X, out: out, off: off, N: N, at: at, exact: exact)
        }
    }

    private func gemmWide(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                          off: WeightRef, N: Int, at: GemmAt, exact: Bool) {
        MetalEnc.wholeBlocks(w)
        sync.tensor = w.name
        sync.bytes = w.byteCount
        let k = w.dims[0], m = w.dims[1]
        var a = GemvArgs(woff: off.local, K: UInt32(k), M: UInt32(m))
        var nn = UInt32(N)
        let narrow = MetalEnc.narrowPackedName(w.type) != nil
            && N > 1 && N <= MetalEnc.narrowMax
        let kqNarrow = MetalEnc.narrowIQName(w.type) != nil
            && N > 1 && N <= MetalEnc.narrowMax
        let iqNarrow = Blocks.superBlocked(w.type)
            && N > 1 && N <= MetalEnc.narrowMax
        // The spill path needs 8192 B of f32 temp; a fully in-bounds tile (M %
        // 64, N % 32) never spills and 6144 B suffices.
        let fullTile = m % 64 == 0 && N % 32 == 0
        let name: String
        if let packed = MetalEnc.kernel(w.type, "_gemm_mm_h",
                                        in: MetalEnc.packedTileTypes) {
            name = packed
        } else if MetalEnc.denseTypes.contains(w.type) {
            name = MetalEnc.denseTileName(w.type, K: k, N: N)
        } else {
            precondition(Blocks.superBlocked(w.type),
                         "MetalEnc.gemm: no kernel for \(w.type) (\(w.name))")
            name = MetalEnc.kqTileName(w.type) ?? "iq_gemm_mm_h"
        }
        let tiled = exact && MetalEnc.exactTile(w.type) != nil && N > 1
        if tiled {
            gemmTiled(name, w, X: X, out: out, off: off, N: N, a: &a, nn: &nn,
                      fullTile: fullTile, at: at, exact: true)
        } else if narrow {
            gemmNarrow(w, X: X, out: out, off: off, N: N, at: at)
        } else if kqNarrow && MetalEnc.thin(w, N: N) {
            gemmRows(w, X: X, out: out, off: off, N: N, at: at)
        } else if kqNarrow {
            gemmNarrowIQ(w, X: X, out: out, off: off, N: N, at: at)
        } else if iqNarrow {
            gemmRows(w, X: X, out: out, off: off, N: N, at: at)
        } else if name.hasPrefix("iq_gemm_mm") {
            iqGemmTiled(name, w, X: X, out: out, off: off, N: N,
                        fullTile: fullTile, at: at)
        } else if name.isEmpty {
            gemmRows(w, X: X, out: out, off: off, N: N, at: at)
        } else {
            gemmTiled(name, w, X: X, out: out, off: off, N: N, a: &a, nn: &nn,
                      fullTile: fullTile, at: at, exact: exact)
        }
    }

    func tile(_ pipe: MTLComputePipelineState, _ w: GGUFTensor,
              X: MTLBuffer, out: MTLBuffer, off: WeightRef, N: Int,
              at: GemmAt, per: Int) {
        MetalEnc.wholeBlocks(w)
        sync.tensor = w.name
        sync.bytes = w.byteCount
        var a = GemvArgs(woff: off.local, K: UInt32(w.dims[0]),
                         M: UInt32(w.dims[1]))
        var count = UInt32(N)
        let high = (w.dims[1] + TensorKernels.rows - 1) / TensorKernels.rows
        run("tensor tile", pipe,
            grid: MTLSize(width: (N + per - 1) / per, height: high, depth: 1),
            lanes: pipe.threadExecutionWidth * TensorKernels.simdgroups,
            groups: true, tgmem: TensorKernels.threadgroupBytes) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(X, offset: at.x, index: 1)
            e.setBuffer(out, offset: at.out, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
            e.setBytes(&count, length: 4, index: 4)
        }
    }

    func gemmDense(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                   off: WeightRef, N: Int, at: GemmAt, exact: Bool,
                   tensor: Bool) {
        let name = exact || !tensor || N <= 32 ? nil
                                               : TensorKernels.dense(w.type)
        if let found = name.flatMap({ n in ctx.tensorPipeline(n) }) {
            tile(found.pipe, w, X: X, out: out, off: off, N: N, at: at,
                 per: TensorKernels.columns)
        } else {
            gemm(w, X: X, out: out, off: off, N: N, at: at, exact: exact)
        }
    }

    func gemmThin(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                  off: WeightRef, N: Int, at: GemmAt, exact: Bool,
                  most: Int) {
        let name = !exact && N <= most
            ? TensorKernels.name(w.type).map { n in
                n + TensorKernels.narrowed
            } : nil
        if let found = name.flatMap({ n in ctx.tensorPipeline(n) }) {
            tile(found.pipe, w, X: X, out: out, off: off, N: N, at: at,
                 per: TensorKernels.narrow)
        } else {
            gemm(w, X: X, out: out, off: off, N: N, at: at, exact: exact)
        }
    }

    static let exactTiles = Flags.on("exact-tiles")
    static let exactTileTypes: Set<GGUFType> = [.q8_0, .nvfp4, .f32, .bf16]
    static let exactTileBytes = 16384

    static func exactTile(_ t: GGUFType) -> String? {
        kernel(t, "_gemm_mm_f", in: exactTileTypes)
    }

    static let fusedTypes: Set<GGUFType> = [.q4k, .q5k, .q6k, .iq4_xs]

    static func kqTileName(_ t: GGUFType) -> String? {
        kernel(t, "_gemm_mm_h", in: kqTileTypes)
    }

    static func denseTileName(_ t: GGUFType, K: Int, N: Int) -> String {
        var out = ""
        if N > MetalEnc.narrowMax && K % 32 == 0 {
            out = kernel(t, "_gemm_mm_h", in: denseTypes) ?? ""
        }
        return out
    }

    func gemmTile(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                  off: WeightRef, N: Int) {
        let k = w.dims[0], m = w.dims[1]
        var a = GemvArgs(woff: off.local, K: UInt32(k), M: UInt32(m))
        var nn = UInt32(N)
        let fullTile = m % 64 == 0 && N % 32 == 0
        let name: String
        if let packed = MetalEnc.kernel(w.type, "_gemm_mm_h",
                                        in: MetalEnc.packedTileTypes) {
            name = packed
        } else if MetalEnc.denseTypes.contains(w.type) {
            name = MetalEnc.denseTileName(w.type, K: k, N: 32)
        } else {
            name = Blocks.superBlocked(w.type)
                ? MetalEnc.kqTileName(w.type) ?? "iq_gemm_mm_h" : ""
        }
        if name.hasPrefix("iq_gemm_mm") {
            iqGemmTiled(name, w, X: X, out: out, off: off, N: N,
                        fullTile: fullTile)
        } else if !name.isEmpty {
            gemmTiled(name, w, X: X, out: out, off: off, N: N, a: &a, nn: &nn,
                      fullTile: fullTile)
        }
    }

    private func iqGemmTiled(_ name: String, _ w: GGUFTensor, X: MTLBuffer,
                             out: MTLBuffer, off: WeightRef, N: Int,
                             fullTile: Bool, at: GemmAt = GemmAt()) {
        let m = w.dims[1]
        var a = iqArgs(off, w.type, k: w.dims[0], m: m)
        var nn = UInt32(N)
        precondition(ctx.matrixUnits,
                     "MetalEnc.gemm: \(name) needs simdgroup matrix units")
        push(name)
        e.setComputePipelineState(try! ctx.pipeline(name))
        e.setBuffer(off.buf, offset: 0, index: 0)
        e.setBuffer(X, offset: at.x, index: 1)
        e.setBuffer(out, offset: at.out, index: 2)
        e.setBytes(&a, length: MemoryLayout<IQArgs>.stride, index: 3)
        e.setBytes(&nn, length: 4, index: 4)
        e.setThreadgroupMemoryLength(
            fullTile ? 6144 : 8192, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: (N + 31) / 32, height: (m + 63) / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        pop()
    }

    static let tileGroups = 64

    static func skinny(N: Int, M: Int) -> Bool {
        (N + TensorKernels.columns - 1) / TensorKernels.columns
            * ((M + TensorKernels.rows - 1) / TensorKernels.rows) < tileGroups
    }

    private func gemmTiled(_ name: String, _ w: GGUFTensor, X: MTLBuffer,
                           out: MTLBuffer, off: WeightRef, N: Int,
                           a: inout GemvArgs, nn: inout UInt32,
                           fullTile: Bool, at: GemmAt = GemmAt(),
                           exact wanted: Bool = false) {
        let m = w.dims[1]
        precondition(ctx.matrixUnits,
                     "MetalEnc.gemm: \(name) needs simdgroup matrix units; "
                     + "this GPU has none, so its caller should have been "
                     + "gated (see Gemma4MetalBackend.supportsSoftTokens)")
        let exact = wanted ? MetalEnc.exactTile(w.type) : nil
        let skinny = MetalEnc.skinny(N: N, M: m)
        let tensor = (N > 32 && exact == nil ? ctx.tensorTile(w.type) : nil)
            .map { t in skinny ? t + TensorKernels.narrowed : t }
        let wide = w.type == .ptq1_0 && N > 32
        let cols = tensor != nil
            ? (skinny ? TensorKernels.narrow : TensorKernels.columns)
            : (wide ? 64 : 32)
        let tgmem = exact != nil ? MetalEnc.exactTileBytes
            : tensor != nil ? TensorKernels.threadgroupBytes
            : (wide ? (m % 64 == 0 && N % 64 == 0 ? 8192 : 16384)
                    : (fullTile ? 6144 : 8192))
        let kname = exact ?? tensor ?? (wide ? "ptq1_0_gemm_mm64_h" : name)
        push(kname)
        let pipe = try! ctx.pipeline(kname)
        let threads = tensor != nil
            ? pipe.threadExecutionWidth * TensorKernels.simdgroups : 128
        precondition(threads <= pipe.maxTotalThreadsPerThreadgroup,
                     "\(kname): \(threads) threads exceed the pipeline max")
        e.setComputePipelineState(pipe)
        e.setBuffer(off.buf, offset: 0, index: 0)
        e.setBuffer(X, offset: at.x, index: 1)
        e.setBuffer(out, offset: at.out, index: 2)
        e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
        e.setBytes(&nn, length: 4, index: 4)
        precondition(tgmem <= ctx.device.maxThreadgroupMemoryLength,
                     "\(kname): threadgroup memory \(tgmem)B exceeds the "
                     + "device max")
        e.setThreadgroupMemoryLength(tgmem, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: (N + cols - 1) / cols, height: (m + 63) / 64,
                    depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1,
                                           depth: 1))
        pop()
    }

    func dequantRow(weightOff: WeightRef, out: MTLBuffer, n: Int,
                    type: GGUFType = .q2_0, outOffBytes: Int = 0) {
        if Blocks.superBlocked(type) {
            var a = iqArgs(weightOff, type, k: n, m: n)
            grid1D(MetalEnc.dqRowName(type),
                   n / Blocks.superBlock) { e in
                e.setBuffer(weightOff.buf, offset: 0, index: 0)
                e.setBuffer(out, offset: outOffBytes, index: 1)
                e.setBytes(&a, length: MemoryLayout<IQArgs>.stride, index: 2)
            }
        } else {
            packedDequantRow(weightOff: weightOff, out: out, n: n,
                             type: type, outOffBytes: outOffBytes)
        }
    }

    static func dqRowName(_ t: GGUFType) -> String {
        kernel(t, "_dequant_row", in: kqRowTypes) ?? "iq_dequant_row"
    }

    static func embedName(_ t: GGUFType) -> String {
        kernel(t, "_embed_batch", in: kqRowTypes) ?? "iq_embed_batch"
    }

    private func packedDequantRow(weightOff: WeightRef, out: MTLBuffer,
                                  n: Int, type: GGUFType, outOffBytes: Int) {
        var a = GemvArgs(woff: weightOff.local, K: UInt32(n), M: UInt32(n))
        let found = MetalEnc.kernel(type, "_dequant_row",
                                    in: MetalEnc.packedRowTypes)
        precondition(found != nil,
                     "MetalEnc.dequantRow: no kernel for \(type)")
        grid1D(found!, n) { e in
            e.setBuffer(weightOff.buf, offset: 0, index: 0)
            e.setBuffer(out, offset: outOffBytes, index: 1)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 2)
        }
    }

    static let hadamardBlocks: Set<Int> = [512, 1024, 4096]

    static func folds(_ fold: HadamardFold?) throws {
        if let fold, !hadamardBlocks.contains(fold.block) {
            throw HadamardErr.invalid(
                "no kernel of the GPU folds a block of \(fold.block)")
        }
    }

    static func fusesHadamard(block: Int, K: Int) -> Bool {
        block == 512 && K % 512 == 0 && K >= 512 && K / 16 <= 1024
    }

    // A scale of 0 is an uncalibrated linear whose clamp is the identity, so it
    // is skipped rather than dispatched.
    func srqInPlace(x: MTLBuffer, n: Int, s: SRQ.Side) {
        if s.active { row(.srqInplace, [x], bounds(n, s), grid: n) }
    }

    private func bounds(_ n: Int, _ s: SRQ.Side) -> [Int] {
        [n, Kernels.bits(s.scale), Kernels.bits(s.lo), Kernels.bits(s.hi)]
    }

    func srqTo(src: MTLBuffer, dst: MTLBuffer, n: Int, s: SRQ.Side) {
        precondition(s.active, "srq_to has no identity case: an inactive "
                     + "side would clamp every value to lo")
        row(.srqTo, [src, dst], bounds(n, s), grid: n)
    }

    // The input is clamped into `scratch` because it is usually a shared buffer
    // (one norm feeds q, k and v); the output belongs to this linear alone.
    func linear(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer, off: WeightRef,
                N: Int, srq: SRQ, scratch: MTLBuffer) {
        if N == 1 {
            linear(w, x: X, out: out, off: off, srq: srq, scratch: scratch)
        } else {
            linearRows(w, X: X, out: out, off: off, N: N, srq: srq,
                       scratch: scratch)
        }
    }

    private func linearRows(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer,
                            off: WeightRef, N: Int, srq: SRQ,
                            scratch: MTLBuffer) {
        precondition(!sync.grouped, "linear(X:N:) is three dependent "
                     + "dispatches with no barrier of its own; it cannot "
                     + "sit inside a group")
        var input = X
        if srq.input.active {
            srqTo(src: X, dst: scratch, n: N * w.dims[0], s: srq.input)
            input = scratch
        }
        gemm(w, X: input, out: out, off: off, N: N)
        srqInPlace(x: out, n: N * w.dims[1], s: srq.output)
    }

    func linear(_ w: GGUFTensor, x: MTLBuffer, out: MTLBuffer, off: WeightRef,
                srq: SRQ, scratch: MTLBuffer) {
        let clamped = srq.input.active || srq.output.active
        if clamped && w.type == .q4_0 {
            gemvSrq(w, x: x, out: out, off: off, srq: srq)
        } else {
            let grouped = sync.grouped
            if grouped { e.memoryBarrier(scope: .buffers) }
            sync.grouped = false
            var input = x
            if srq.input.active {
                srqTo(src: x, dst: scratch, n: w.dims[0], s: srq.input)
                input = scratch
            }
            gemv(w, x: input, out: out, off: off)
            srqInPlace(x: out, n: w.dims[1], s: srq.output)
            sync.grouped = grouped
        }
    }

    func gemvSrq(_ w: GGUFTensor, x: MTLBuffer, out: MTLBuffer,
                 off: WeightRef, srq: SRQ) {
        let k = w.dims[0], m = w.dims[1]
        var a = GemvArgs(woff: off.local, K: UInt32(k), M: UInt32(m))
        var c = SrqPair(sIn: srq.input.scale, loIn: srq.input.lo,
                        hiIn: srq.input.hi, sOut: srq.output.scale,
                        loOut: srq.output.lo, hiOut: srq.output.hi)
        groups("q4_0_gemv_srq", (m + 7) / 8, tpg: 32) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(x, offset: 0, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
            e.setBytes(&c, length: MemoryLayout<SrqPair>.stride, index: 4)
        }
    }

    func accumOuter(h: MTLBuffer, src: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        push("accum_outer")
        let pipe = try! ctx.pipeline("accum_outer")
        e.setComputePipelineState(pipe)
        e.setBuffer(h, offset: 0, index: 0)
        e.setBuffer(src, offset: 0, index: 1)
        e.setBytes(&nn, length: 4, index: 2)
        e.dispatchThreads(MTLSize(width: n, height: n, depth: 1),
                          threadsPerThreadgroup:
                            MTLSize(width: 32, height: 8, depth: 1))
        pop()
    }

    // A barrier orders the tail append (directly bound, hazard-tracked) before
    // the bindless page reads.
    func attnPaged(q: MTLBuffer, kAddr: MTLBuffer, vAddr: MTLBuffer,
                   pages: [MTLResource], gate: MTLBuffer, out: MTLBuffer,
                   hd: Int, nH: Int, nKV: Int, T: Int, kvDim: Int, P: Int,
                   scale: Float, gated: Int, lo: Int = 0, at: Int = 0) {
        precondition(hd % 4 == 0 && hd <= 512,
                     "attn_head: half4 V slices need hd % 4 == 0, and the "
                     + "four-slice accumulator caps head dim at 512")
        var a = AttnArgs(hd: UInt32(hd), nH: UInt32(nH), nKV: UInt32(nKV),
                         T: UInt32(T), kvDim: UInt32(kvDim), P: UInt32(P),
                         scale: scale, gated: UInt32(gated), lo: UInt32(lo))
        e.memoryBarrier(scope: .buffers)
        e.useResources(pages, usage: .read)
        let tgmem = (5 * hd + 8) * MemoryLayout<Float>.stride
        let keys = T - lo
        let want = min(MetalEnc.attnSplits, (keys + 127) / 128)
        if want > 1 {
            attnSplit(q: q, kAddr: kAddr, vAddr: vAddr, gate: gate, out: out,
                      hd: hd, nH: nH, nKV: nKV, T: T, kvDim: kvDim, P: P,
                      scale: scale, gated: gated, lo: lo, want: want,
                      tgmem: tgmem, at: at)
        } else {
            groups("attn_head", nH, tpg: 128, tgmem: tgmem) {
                e in
                e.setBuffer(q, offset: at, index: 0)
                e.setBuffer(kAddr, offset: 0, index: 1)
                e.setBuffer(vAddr, offset: 0, index: 2)
                e.setBuffer(gate, offset: at, index: 3)
                e.setBuffer(out, offset: at, index: 4)
                e.setBytes(&a, length: MemoryLayout<AttnArgs>.stride,
                           index: 5)
            }
        }
    }

    static let attnSplits = 8

    func attnRows(qN: MTLBuffer, kAddr: MTLBuffer, vAddr: MTLBuffer,
                  pages: [MTLResource], gateN: MTLBuffer, outN: MTLBuffer,
                  hd: Int, nH: Int, nKV: Int, kvDim: Int, P: Int,
                  scale: Float, basePos: Int, N: Int, gated: Int,
                  window: Int = 0) {
        let row = nH * hd * MemoryLayout<Float>.stride
        for n in 0..<N {
            let T = basePos + n + 1
            attnPaged(q: qN, kAddr: kAddr, vAddr: vAddr, pages: pages,
                      gate: gateN, out: outN, hd: hd, nH: nH, nKV: nKV,
                      T: T, kvDim: kvDim, P: P, scale: scale, gated: gated,
                      lo: window == 0 || T <= window ? 0 : T - window,
                      at: n * row)
        }
    }

    static let attnTileHeadDims: Set<Int> = [128, 256, 512]

    func attnList(q: MTLBuffer, kAddr: MTLBuffer, vAddr: MTLBuffer,
                  pages: [MTLResource], gate: MTLBuffer, out: MTLBuffer,
                  cells: MTLBuffer, count: MTLBuffer, hd: Int, nH: Int,
                  nKV: Int, kvDim: Int, P: Int, scale: Float, stride: Int,
                  N: Int) {
        let splits = MetalEnc.attnSplits, fl = MemoryLayout<Float>.stride
        let span = ((stride + splits - 1) / splits + 31) / 32 * 32
        let parts = ctx.scratch(nH * splits * (hd + 2) * fl)
        var a = AttnSplitArgs(hd: UInt32(hd), nH: UInt32(nH),
                              nKV: UInt32(nKV), T: 0, kvDim: UInt32(kvDim),
                              P: UInt32(P), scale: scale, gated: 1, lo: 0,
                              splits: UInt32(splits), span: UInt32(span))
        e.memoryBarrier(scope: .buffers)
        e.useResources(pages, usage: .read)
        for t in 0..<N {
            parted("attn_list_part", AttnHeads(
                       q: q, kAddr: kAddr, vAddr: vAddr, gate: gate,
                       out: out, parts: parts, at: t * nH * hd * fl),
                   a: &a, tgmem: (5 * hd + 8) * fl) { e in
                e.setBuffer(cells, offset: t * stride * 4, index: 5)
                e.setBuffer(count, offset: t * 4, index: 6)
            }
        }
    }

    private struct AttnHeads {
        let q, kAddr, vAddr, gate, out, parts: MTLBuffer
        let at: Int
    }

    private func parted(_ name: String, _ h: AttnHeads,
                        a: inout AttnSplitArgs, tgmem: Int,
                        _ more: (MTLComputeCommandEncoder) -> Void) {
        precondition(!sync.grouped, "\(name) and attn_reduce are two "
                     + "dependent dispatches with no barrier of their own, "
                     + "so they cannot sit inside a group")
        var args = a
        groups(name, Int(a.nH * a.splits), tpg: 128, tgmem: tgmem) { e in
            e.setBuffer(h.q, offset: h.at, index: 0)
            e.setBuffer(h.kAddr, offset: 0, index: 1)
            e.setBuffer(h.vAddr, offset: 0, index: 2)
            e.setBuffer(h.parts, offset: 0, index: 3)
            e.setBytes(&args, length: MemoryLayout<AttnSplitArgs>.stride,
                       index: 4)
            more(e)
        }
        groups("attn_reduce", Int(a.nH), tpg: 32) { e in
            e.setBuffer(h.parts, offset: 0, index: 0)
            e.setBuffer(h.gate, offset: h.at, index: 1)
            e.setBuffer(h.out, offset: h.at, index: 2)
            e.setBytes(&args, length: MemoryLayout<AttnSplitArgs>.stride,
                       index: 3)
        }
    }

    private func attnSplit(q: MTLBuffer, kAddr: MTLBuffer, vAddr: MTLBuffer,
                           gate: MTLBuffer, out: MTLBuffer, hd: Int, nH: Int,
                           nKV: Int, T: Int, kvDim: Int, P: Int, scale: Float,
                           gated: Int, lo: Int, want: Int, tgmem: Int,
                           at: Int) {
        let keys = T - lo
        let span = ((keys + want - 1) / want + 31) / 32 * 32
        let splits = (keys + span - 1) / span
        let parts = ctx.scratch(nH * splits * (hd + 2)
                                * MemoryLayout<Float>.stride)
        var a = AttnSplitArgs(hd: UInt32(hd), nH: UInt32(nH),
                              nKV: UInt32(nKV), T: UInt32(T),
                              kvDim: UInt32(kvDim), P: UInt32(P),
                              scale: scale, gated: UInt32(gated),
                              lo: UInt32(lo), splits: UInt32(splits),
                              span: UInt32(span))
        parted("attn_head_part", AttnHeads(
                   q: q, kAddr: kAddr, vAddr: vAddr, gate: gate, out: out,
                   parts: parts, at: at), a: &a, tgmem: tgmem) { _ in }
    }

    func embedBatch(ids: MTLBuffer, weightOff: WeightRef, out: MTLBuffer,
                    nEmbd: Int, N: Int, type: GGUFType = .q2_0,
                    idsOffBytes: Int = 0) {
        if Blocks.superBlocked(type) {
            iqEmbedBatch(ids: ids, weightOff: weightOff, out: out,
                         nEmbd: nEmbd, N: N, type: type,
                         idsOffBytes: idsOffBytes)
        } else {
            packedEmbedBatch(ids: ids, weightOff: weightOff, out: out,
                             nEmbd: nEmbd, N: N, type: type,
                             idsOffBytes: idsOffBytes)
        }
    }

    private func iqEmbedBatch(ids: MTLBuffer, weightOff: WeightRef,
                              out: MTLBuffer, nEmbd: Int, N: Int,
                              type: GGUFType, idsOffBytes: Int) {
        var a = IQEmbedArgs(
            woff: weightOff.local, K: UInt32(nEmbd), M: UInt32(N),
            rowBytes: UInt32(GGUF.rowByteCount(type, nEmbd)),
            ty: UInt32(bitPattern: type.rawValue),
            blk: UInt32(GGUF.rowByteCount(type, Blocks.superBlock)))
        grid1D(MetalEnc.embedName(type),
               N * (nEmbd / Blocks.superBlock)) { e in
            e.setBuffer(weightOff.buf, offset: 0, index: 0)
            e.setBuffer(ids, offset: idsOffBytes, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<IQEmbedArgs>.stride, index: 3)
        }
    }

    private func packedEmbedBatch(ids: MTLBuffer, weightOff: WeightRef,
                                  out: MTLBuffer, nEmbd: Int, N: Int,
                                  type: GGUFType, idsOffBytes: Int) {
        var a = EmbedArgs(woff: weightOff.local, K: UInt32(nEmbd),
                          M: UInt32(N),
                          rowBytes: UInt32(GGUF.rowByteCount(type, nEmbd)))
        let found = type == .q2_0
            ? "embed_batch"
            : MetalEnc.kernel(type, "_embed_batch",
                              in: MetalEnc.packedRowTypes)
        precondition(found != nil,
                     "MetalEnc.embedBatch: no kernel for \(type)")
        grid1D(found!, N * nEmbd) { e in
            e.setBuffer(weightOff.buf, offset: 0, index: 0)
            e.setBuffer(ids, offset: idsOffBytes, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<EmbedArgs>.stride, index: 3)
        }
    }

    func kvAppendBatch(kCurN: MTLBuffer, vCurN: MTLBuffer, kAddr: MTLBuffer,
                       vAddr: MTLBuffer, pages: [MTLResource], kvDim: Int,
                       basePos: Int, P: Int, N: Int) {
        if N == 1, pages.count == 2, let k = pages[0] as? MTLBuffer,
           let v = pages[1] as? MTLBuffer {
            row(.kvAppend, [kCurN, vCurN, k, v], [kvDim, basePos % P],
                grid: kvDim)
        } else {
            e.useResources(pages, usage: .write)
            row(.kvAppendBatch, [kCurN, vCurN, kAddr, vAddr],
                [kvDim, basePos, P, N], grid: N * kvDim)
        }
    }

    // The matrix kernel reads a whole FA_Q=8 tile of rows whatever N is, so
    // `blocks` has to answer 8 rows past the batch.
    func attnBatch(qN: MTLBuffer, kAddr: MTLBuffer, vAddr: MTLBuffer,
                   pages: [MTLResource], gateN: MTLBuffer, outN: MTLBuffer,
                   hd: Int, nH: Int, nKV: Int, kvDim: Int, P: Int,
                   scale: Float,
                   basePos: Int, N: Int, gated: Int, window: Int = 0,
                   blocks: MTLBuffer? = nil,
                   matrix: Bool = true, picked: AttnPicked? = nil) {
        precondition(hd % 4 == 0 && hd <= 512,
                     "attn_batch: half4 V slices need hd % 4 == 0, and the "
                     + "four-slice accumulator caps head dim at 512")
        var a = AttnBatchArgs(hd: UInt32(hd), nH: UInt32(nH), nKV: UInt32(nKV),
                              kvDim: UInt32(kvDim), P: UInt32(P), scale: scale,
                              basePos: UInt32(basePos), N: UInt32(N),
                              gated: UInt32(gated), window: UInt32(window))
        let blk = blocks ?? ctx.noBlocks(N + 8)
        e.memoryBarrier(scope: .buffers)
        e.useResources(pages, usage: .read)
        // An 8-key block is ONE strided simdgroup_load, contiguous only inside
        // a page, so P is a multiple of 8; the P=4 self-test pool proves it.
        let mm = matrix && ctx.matrixUnits
            && MetalEnc.attnTileHeadDims.contains(hd) && P % 8 == 0
        precondition(picked == nil || mm,
                     "attn_batch: a block mask needs the matrix tile")
        var m = AttnBitsArgs(words: UInt32(picked?.words ?? 0),
                             pool: UInt32(picked?.pool ?? 1))
        if mm {
            // qs[8*hd half] | s[8*32 f32] | p[8*32 half] | m[8] | l[8] |
            // corr[64 half]
            let tgmem = 8 * hd * 2 + 256 * 4 + 256 * 2 + 8 * 4 + 8 * 4 + 64 * 2
            let tiles = (N + 7) / 8
            groups("attn_batch_h\(hd)_mm", tiles * nH, tpg: 128,
                   tgmem: tgmem) { e in
                e.setBuffer(qN, offset: 0, index: 0)
                e.setBuffer(kAddr, offset: 0, index: 1)
                e.setBuffer(vAddr, offset: 0, index: 2)
                e.setBuffer(gateN, offset: 0, index: 3)
                e.setBuffer(outN, offset: 0, index: 4)
                e.setBytes(&a, length: MemoryLayout<AttnBatchArgs>.stride,
                           index: 5)
                e.setBuffer(blk, offset: 0, index: 6)
                e.setBuffer(picked?.bits ?? blk, offset: 0, index: 7)
                e.setBytes(&m, length: MemoryLayout<AttnBitsArgs>.stride,
                           index: 8)
            }
        } else {
            let tgmem = (5 * hd + 8) * MemoryLayout<Float>.stride
            groups("attn_batch", N * nH, tpg: 128, tgmem: tgmem) { e in
                e.setBuffer(qN, offset: 0, index: 0)
                e.setBuffer(kAddr, offset: 0, index: 1)
                e.setBuffer(vAddr, offset: 0, index: 2)
                e.setBuffer(gateN, offset: 0, index: 3)
                e.setBuffer(outN, offset: 0, index: 4)
                e.setBytes(&a, length: MemoryLayout<AttnBatchArgs>.stride,
                           index: 5)
                e.setBuffer(blk, offset: 0, index: 6)
            }
        }
    }

    static func holdsTop(_ name: String, experts: Int, used: Int) {
        precondition(experts <= 256 && used <= 16,
                     "\(name) holds 256 experts and 16 picks")
    }

    static func iqArgs(_ ty: GGUFType) -> (ty: UInt32, blk: UInt32) {
        (UInt32(bitPattern: ty.rawValue),
         UInt32(GGUF.rowByteCount(ty, Blocks.superBlock)))
    }

    func gemvAt(_ w: GGUFTensor, rows m: Int, buf: MTLBuffer, x: MTLBuffer,
                xOffBytes: Int, out: MTLBuffer, outOffBytes: Int,
                args: MTLBuffer, argsOffBytes: Int) {
        let found = MetalEnc.kernel(w.type, "_gemv",
                                    in: MetalEnc.argGemvTypes)
        precondition(found != nil,
                     "gemvAt: no gemv that reads a block for \(w.type)")
        let split = MetalEnc.gemvSplit(w.type, m: m, k: w.dims[0])
        groups(found!, (m + 7) / 8, tpg: 32 * split) { e in
            e.setBuffer(buf, offset: 0, index: 0)
            e.setBuffer(x, offset: xOffBytes, index: 1)
            e.setBuffer(out, offset: outOffBytes, index: 2)
            e.setBuffer(args, offset: argsOffBytes, index: 3)
        }
    }

    static let idTileTypes: Set<GGUFType> = [
        .q4k, .q5k, .q6k, .iq4_xs, .q4_0, .q8_0,
    ]

    func gemmId(_ one: GGUFTensor, off: WeightRef, X: MTLBuffer,
                out: MTLBuffer, tiles: MTLBuffer, grid: MTLBuffer,
                gridOffBytes: Int) {
        let tensor = MetalEnc.kernelPrefix[one.type].map { p in
            p + TensorKernels.grouped
        }.flatMap { name in ctx.tensorPipeline(name) }
        let name = tensor?.name ?? MetalEnc.kernel(
            one.type, "_gemm_mm_id_h", in: MetalEnc.idTileTypes)!
        var a = GemvArgs(woff: off.local, K: UInt32(one.dims[0]),
                         M: UInt32(one.dims[1]))
        var stride = UInt64(one.byteCount)
        let pipe = try! ctx.pipeline(name)
        let threads = tensor.map { _ in
            pipe.threadExecutionWidth * TensorKernels.simdgroups
        } ?? 128
        push(name)
        e.setComputePipelineState(pipe)
        e.setBuffer(off.buf, offset: 0, index: 0)
        e.setBuffer(X, offset: 0, index: 1)
        e.setBuffer(out, offset: 0, index: 2)
        e.setBytes(&a, length: MemoryLayout<GemvArgs>.stride, index: 3)
        e.setBuffer(tiles, offset: 0, index: 4)
        e.setBytes(&stride, length: 8, index: 5)
        e.setThreadgroupMemoryLength(
            tensor == nil ? 8192 : TensorKernels.threadgroupBytes, index: 0)
        e.dispatchThreadgroups(
            indirectBuffer: grid, indirectBufferOffset: gridOffBytes,
            threadsPerThreadgroup: MTLSize(width: threads, height: 1,
                                           depth: 1))
        pop()
    }

    static let topBytes = (256 + 256 + 16 + 16) * 4
}

// Mirrors of the MSL kargs structs, same field order and types. Weight byte
// offsets are UInt64 (a weight buffer exceeds 4 GB) and lead for alignment.
struct SrqPair {
    var sIn: Float; var loIn: Float; var hiIn: Float
    var sOut: Float; var loOut: Float; var hiOut: Float
}
struct AttnArgs {
    var hd: UInt32; var nH: UInt32; var nKV: UInt32
    var T: UInt32; var kvDim: UInt32; var P: UInt32; var scale: Float
    var gated: UInt32; var lo: UInt32
}
struct AttnSplitArgs {
    var hd: UInt32; var nH: UInt32; var nKV: UInt32
    var T: UInt32; var kvDim: UInt32; var P: UInt32; var scale: Float
    var gated: UInt32; var lo: UInt32; var splits: UInt32; var span: UInt32
}
struct KVRope {
    let kvDim: Int
    let headDim: Int
    let nRot: Int
    let base: Float
}
struct AttnBatchArgs {
    var hd: UInt32; var nH: UInt32; var nKV: UInt32; var kvDim: UInt32
    var P: UInt32; var scale: Float; var basePos: UInt32; var N: UInt32
    var gated: UInt32; var window: UInt32
}
struct AttnBitsArgs { var words: UInt32; var pool: UInt32 }
struct AttnPicked { let bits: MTLBuffer; let words: Int; let pool: Int }
struct GemvArgs { var woff: UInt64; var K: UInt32; var M: UInt32 }
struct EmbedArgs {
    var woff: UInt64; var K: UInt32; var M: UInt32; var rowBytes: UInt32
}
struct IQArgs {
    var woff: UInt64; var K: UInt32; var M: UInt32
    var ty: UInt32; var blk: UInt32
}
struct IQEmbedArgs {
    var woff: UInt64; var K: UInt32; var M: UInt32; var rowBytes: UInt32
    var ty: UInt32; var blk: UInt32
}
