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

final class GPUProfile {
    struct Row {
        let kernel: String
        let tensor: String
        let bytes: Int
        let ms: Double
    }

    private let ctx: MetalContext
    private var cb: MTLCommandBuffer
    private(set) var rows: [Row] = []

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
        rows.append(Row(kernel: s.label, tensor: s.tensor, bytes: s.bytes,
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

    func parallel(_ body: () -> Void) {
        sync.grouped = sync.concurrent
        body()
        sync.grouped = false
        if sync.concurrent { e.memoryBarrier(scope: .buffers) }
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
        push(name)
        let pipe = try! ctx.pipeline(name)
        precondition(tpg <= pipe.maxTotalThreadsPerThreadgroup,
                     "\(name): \(tpg) threads exceed the pipeline max "
                     + "\(pipe.maxTotalThreadsPerThreadgroup)")
        e.setComputePipelineState(pipe)
        bind(e)
        if tgmem > 0 {
            let need = (tgmem + 15) & ~15
            precondition(need <= ctx.device.maxThreadgroupMemoryLength,
                "\(name): threadgroup memory \(need)B exceeds device max "
                + "\(ctx.device.maxThreadgroupMemoryLength)B")
            e.setThreadgroupMemoryLength(need, index: 0)
        }
        e.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tpg, height: 1, depth: 1))
        pop()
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

    static let unsplitTypes: Set<GGUFType> = [.iq1_s, .iq1_m]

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
        if N == 1 && MetalEnc.hasGemv(w.type) {
            gemmRows(w, X: X, out: out, off: off, N: N, at: at)
        } else if tiled {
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

    func assistTopClusters(x: MTLBuffer, out: MTLBuffer, n: Int, k: Int) {
        precondition(n <= 2048,
                     "assist_top_clusters stages the scores in s[2048]; "
                     + "asked for \(n)")
        var a = AssistTopArgs(n: UInt32(n), k: UInt32(k))
        groups("assist_top_clusters", 1, tpg: 256) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(out, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<AssistTopArgs>.stride,
                       index: 2)
        }
    }

    func assistClusterArgmax(_ w: GGUFTensor, h: MTLBuffer,
                             ordering: WeightRef, clusters: MTLBuffer,
                             out: MTLBuffer, off: WeightRef, dim: Int,
                             per: Int, k: Int) {
        precondition(w.type == .q4_0,
                     "assist_cluster_argmax reads the q4_0 row layout; "
                     + "\(w.name) is \(w.type)")
        var a = AssistPickArgs(
            woff: off.local, ooff: ordering.local, dim: UInt32(dim),
            per: UInt32(per), clusters: UInt32(k),
            rowBytes: UInt32(GGUF.rowByteCount(w.type, dim)))
        groups("assist_cluster_argmax", 1, tpg: 256) { e in
            e.setBuffer(off.buf, offset: 0, index: 0)
            e.setBuffer(h, offset: 0, index: 1)
            e.setBuffer(ordering.buf, offset: 0, index: 2)
            e.setBuffer(clusters, offset: 0, index: 3)
            e.setBuffer(out, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<AssistPickArgs>.stride,
                       index: 5)
        }
    }

    func argmaxRows(x: MTLBuffer, out: MTLBuffer, n: Int, rows: Int,
                    outOffBytes: Int = 0) {
        var nn = UInt32(n)
        groups("argmax_rows", rows, tpg: 256, tgmem: 0) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(out, offset: outOffBytes, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    func rmsnorm(x: MTLBuffer, weightOff: WeightRef, out: MTLBuffer, n: Int,
                 eps: Float, xOffBytes: Int = 0, outOffBytes: Int = 0) {
        var a = NormArgs(woff: weightOff.local, n: UInt32(n), eps: eps)
        groups("rmsnorm", 1, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: xOffBytes, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(out, offset: outOffBytes, index: 2)
            e.setBytes(&a, length: MemoryLayout<NormArgs>.stride, index: 3)
        }
    }

    func rmsnormBatch(x: MTLBuffer, weightOff: WeightRef, y: MTLBuffer, n: Int,
                      rows: Int, eps: Float, xOffBytes: Int = 0,
                      xStride: Int? = nil, yOffBytes: Int = 0,
                      yStride: Int? = nil) {
        var a = NormBatchArgs(woff: weightOff.local, n: UInt32(n), eps: eps,
                              xStride: UInt32(xStride ?? n),
                              yStride: UInt32(yStride ?? n))
        groups("rmsnorm_batch", rows, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: xOffBytes, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(y, offset: yOffBytes, index: 2)
            e.setBytes(&a, length: MemoryLayout<NormBatchArgs>.stride,
                       index: 3)
        }
    }

    func addRmsnormBatch(x: MTLBuffer, r: MTLBuffer, weightOff: WeightRef,
                         y: MTLBuffer, n: Int, rows: Int, eps: Float) {
        var a = NormBatchArgs(woff: weightOff.local, n: UInt32(n), eps: eps,
                              xStride: UInt32(n), yStride: UInt32(n))
        groups("add_rmsnorm_batch", rows, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(r, offset: 0, index: 1)
            e.setBuffer(weightOff.buf, offset: 0, index: 2)
            e.setBuffer(y, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<NormBatchArgs>.stride,
                       index: 4)
        }
    }

    func rmsnormRowsSilu(x: MTLBuffer, z: MTLBuffer, d: Int, rows: Int,
                         weightOff: WeightRef, eps: Float) {
        var a = RowArgs(woff: weightOff.local, d: UInt32(d), xoff: 0,
                        eps: eps)
        groups("rmsnorm_rows_silu", rows, tpg: 128, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(z, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<RowArgs>.stride, index: 3)
        }
    }

    func rmsnormRows(x: MTLBuffer, xoff: UInt32, d: Int, rows: Int,
                     weightOff: WeightRef, eps: Float) {
        var a = RowArgs(woff: weightOff.local, d: UInt32(d), xoff: xoff,
                        eps: eps)
        groups("rmsnorm_rows", rows, tpg: 128, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<RowArgs>.stride, index: 2)
        }
    }

    func l2normRows(x: MTLBuffer, xoff: UInt32, d: Int, rows: Int,
                    eps: Float) {
        var a = RowArgs(woff: 0, d: UInt32(d), xoff: xoff, eps: eps)
        groups("l2norm_rows", rows, tpg: 128, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RowArgs>.stride, index: 1)
        }
    }

    func l2normRowsBatch(x: MTLBuffer, d: Int, rowsPerTok: Int, tokStride: Int,
                         tokens: Int, eps: Float) {
        var a = RowBatchArgs(d: UInt32(d), rowsPerTok: UInt32(rowsPerTok),
                             tokStride: UInt32(tokStride), eps: eps)
        groups("l2norm_rows_batch", tokens * rowsPerTok, tpg: 128,
               tgmem: 128) {
            e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RowBatchArgs>.stride, index: 1)
        }
    }

    static let hadamardBlocks: Set<Int> = [512, 1024, 4096]

    func hadamard(x: MTLBuffer, out: MTLBuffer, signs: MTLBuffer, K: Int,
                  rows: Int, block: Int, inverse: Bool, xOffBytes: Int = 0,
                  outOffBytes: Int = 0) {
        precondition(MetalEnc.hadamardBlocks.contains(block)
                     && K % block == 0,
                     "hadamard: the block \(block) must be 512, 1024 or 4096 "
                     + "and divide K \(K)")
        let blocks = rows * (K / block)
        var a = HadArgs(K: UInt32(K), blocks: UInt32(blocks),
                        scale: 1 / Float(block).squareRoot())
        let name = "hadamard_\(block)" + (inverse ? "_inv" : "")
        let per = block == 512 ? 4 : 1
        let tpg = block == 512 ? 128 : 256
        let tgmem = block == 512 ? 0 : block * MemoryLayout<Float>.stride
        groups(name, (blocks + per - 1) / per, tpg: tpg, tgmem: tgmem) { e in
            e.setBuffer(x, offset: xOffBytes, index: 0)
            e.setBuffer(out, offset: outOffBytes, index: 1)
            e.setBuffer(signs, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<HadArgs>.stride, index: 3)
        }
    }

    func hadamardGroup(x: MTLBuffer, out: MTLBuffer, rows: Int,
                       _ g: HadamardFold.Grouping) {
        precondition(x !== out, "hadamard_group permutes across a row, so "
                     + "it cannot run in place")
        var a = GroupArgs(hd: UInt32(g.hd), nk: UInt32(g.nk),
                          rep: UInt32(g.rep), rows: UInt32(rows))
        grid1D("hadamard_group", rows * g.hd * g.nk * g.rep) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(out, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<GroupArgs>.stride, index: 2)
        }
    }

    static func fusesHadamard(block: Int, K: Int) -> Bool {
        block == 512 && K % 512 == 0 && K >= 512 && K / 16 <= 1024
    }

    func rmsnormHadamard(x: MTLBuffer, r: MTLBuffer?, weightOff: WeightRef,
                         y: MTLBuffer, rot: MTLBuffer, signs: MTLBuffer,
                         n: Int, rows: Int, eps: Float) {
        precondition(MetalEnc.fusesHadamard(block: 512, K: n),
                     "rmsnorm_had_512: the width \(n) must be a multiple of "
                     + "512 and at most 16384")
        var a = NormHadArgs(woff: weightOff.local, n: UInt32(n), eps: eps,
                            xStride: UInt32(n), yStride: UInt32(n),
                            scale: 1 / Float(512).squareRoot())
        let name = r == nil ? "rmsnorm_had_512" : "add_rmsnorm_had_512"
        groups(name, rows, tpg: n / 16, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(r ?? x, offset: 0, index: 1)
            e.setBuffer(weightOff.buf, offset: 0, index: 2)
            e.setBuffer(y, offset: 0, index: 3)
            e.setBuffer(rot, offset: 0, index: 4)
            e.setBuffer(signs, offset: 0, index: 5)
            e.setBytes(&a, length: MemoryLayout<NormHadArgs>.stride, index: 6)
        }
    }

    func rmsnormBF16(x: MTLBuffer, weightOff: WeightRef, out: MTLBuffer,
                     n: Int, eps: Float) {
        var a = NormArgs(woff: weightOff.local, n: UInt32(n), eps: eps)
        groups("rmsnorm_bf16", 1, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<NormArgs>.stride, index: 3)
        }
    }

    func rmsnormRowsBF16(x: MTLBuffer, xoff: UInt32, d: Int, rows: Int,
                         weightOff: WeightRef, eps: Float) {
        var a = RowArgs(woff: weightOff.local, d: UInt32(d), xoff: xoff,
                        eps: eps)
        groups("rmsnorm_rows_bf16", rows, tpg: 128, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<RowArgs>.stride, index: 2)
        }
    }

    func rmsnormRowsNoWeight(x: MTLBuffer, xoff: UInt32, d: Int, rows: Int,
                             eps: Float) {
        var a = RowArgs(woff: 0, d: UInt32(d), xoff: xoff, eps: eps)
        groups("rmsnorm_rows_noweight", rows, tpg: 128, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RowArgs>.stride, index: 1)
        }
    }

    func scaleInPlace(x: MTLBuffer, n: Int, s: Float, offBytes: Int = 0) {
        var nn = UInt32(n)
        var ss = s
        grid1D("scale_inplace", n) { e in
            e.setBuffer(x, offset: offBytes, index: 0)
            e.setBytes(&nn, length: 4, index: 1)
            e.setBytes(&ss, length: 4, index: 2)
        }
    }

    func addScaled(a: MTLBuffer, b: MTLBuffer, n: Int, s: Float) {
        var nn = UInt32(n)
        var ss = s
        grid1D("add_scaled", n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
            e.setBytes(&ss, length: 4, index: 3)
        }
    }

    func geluMul(a: MTLBuffer, b: MTLBuffer, n: Int, bOff: Int = 0) {
        var g = GeluMulArgs(n: UInt32(n), boff: UInt32(bOff))
        grid1D("gelu_mul", n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&g, length: MemoryLayout<GeluMulArgs>.stride, index: 2)
        }
    }

    func softcap(x: MTLBuffer, n: Int, cap: Float) {
        var nn = UInt32(n)
        var cc = cap
        grid1D("softcap", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&nn, length: 4, index: 1)
            e.setBytes(&cc, length: 4, index: 2)
        }
    }

    func rmsnormBatchBF16(x: MTLBuffer, weightOff: WeightRef, y: MTLBuffer,
                          n: Int, rows: Int, eps: Float) {
        var a = NormArgs(woff: weightOff.local, n: UInt32(n), eps: eps)
        groups("rmsnorm_batch_bf16", rows, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(y, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<NormArgs>.stride, index: 3)
        }
    }

    func gemmaVisionRope(x: MTLBuffer, cos: MTLBuffer, sin: MTLBuffer,
                         rowStride: Int, headDim: Int, nHead: Int, N: Int) {
        var a = GVRopeArgs(rowStride: UInt32(rowStride), off: 0,
                           headDim: UInt32(headDim), nHead: UInt32(nHead),
                           N: UInt32(N))
        grid1D("gemma_vit_rope", N * nHead * (headDim / 2)) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(cos, offset: 0, index: 1)
            e.setBuffer(sin, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<GVRopeArgs>.stride, index: 3)
        }
    }

    func gemmaVisionAttn(q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                         mask: MTLBuffer, out: MTLBuffer, n: Int, hd: Int,
                         nHead: Int) {
        precondition(hd <= 256,
                     "gemma_vit_attn: acc[8] caps head dim at 256, got \(hd)")
        var a = GVAttnArgs(n: UInt32(n), hd: UInt32(hd),
                           nHead: UInt32(nHead))
        groups("gemma_vit_attn", n * nHead, tpg: 32,
               tgmem: hd * MemoryLayout<Float>.stride) { e in
            e.setBuffer(q, offset: 0, index: 0)
            e.setBuffer(k, offset: 0, index: 1)
            e.setBuffer(v, offset: 0, index: 2)
            e.setBuffer(mask, offset: 0, index: 3)
            e.setBuffer(out, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<GVAttnArgs>.stride, index: 5)
        }
    }

    func activateMul(_ act: GemmaActivation, a: MTLBuffer, b: MTLBuffer,
                     n: Int, bOff: Int = 0) {
        switch act {
        case .geluTanh: geluMul(a: a, b: b, n: n, bOff: bOff)
        case .silu:
            precondition(bOff == 0, "silu_mul takes no b offset")
            siluMul(a: a, b: b, n: n)
        }
    }

    func activateMulRows(_ act: GemmaActivation, a: MTLBuffer, b: MTLBuffer,
                         n: Int, rows: Int, aStride: Int, bStride: Int,
                         bOff: Int) {
        precondition(act == .geluTanh,
                     "gelu_mul_rows is the only strided form; \(act) would "
                     + "need its own kernel")
        var g = GeluMulRowsArgs(n: UInt32(n), rows: UInt32(rows),
                                aStride: UInt32(aStride),
                                bStride: UInt32(bStride), boff: UInt32(bOff))
        grid1D("gelu_mul_rows", rows * n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&g, length: MemoryLayout<GeluMulRowsArgs>.stride,
                       index: 2)
        }
    }

    func activateInPlace(_ act: GemmaActivation, x: MTLBuffer, n: Int) {
        switch act {
        case .geluTanh: gelu(x: x, n: n)
        case .silu: siluInPlace(x: x, n: n)
        }
    }

    // A scale of 0 is an uncalibrated linear whose clamp is the identity, so it
    // is skipped rather than dispatched.
    func srqInPlace(x: MTLBuffer, n: Int, s: SRQ.Side) {
        if s.active {
            var a = SrqArgs(n: UInt32(n), s: s.scale, lo: s.lo, hi: s.hi)
            grid1D("srq_inplace", n) { e in
                e.setBuffer(x, offset: 0, index: 0)
                e.setBytes(&a, length: MemoryLayout<SrqArgs>.stride, index: 1)
            }
        }
    }

    func srqTo(src: MTLBuffer, dst: MTLBuffer, n: Int, s: SRQ.Side) {
        precondition(s.active, "srq_to has no identity case: an inactive "
                     + "side would clamp every value to lo")
        var a = SrqArgs(n: UInt32(n), s: s.scale, lo: s.lo, hi: s.hi)
        grid1D("srq_to", n) { e in
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<SrqArgs>.stride, index: 2)
        }
    }

    // The input is clamped into `scratch` because it is usually a shared buffer
    // (one norm feeds q, k and v); the output belongs to this linear alone.
    func linear(_ w: GGUFTensor, X: MTLBuffer, out: MTLBuffer, off: WeightRef,
                N: Int, srq: SRQ, scratch: MTLBuffer) {
        precondition(!sync.grouped, "linear(X:N:) is three dependent "
                     + "dispatches with no barrier of its own; it cannot "
                     + "sit inside parallel")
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

    func normAddNormBF16(x: MTLBuffer, c: MTLBuffer, post: WeightRef,
                         pre: WeightRef?, y: MTLBuffer, n: Int, rows: Int,
                         eps: Float, s: Float) {
        var a = NormAddArgs(woffPost: post.local, woffPre: pre?.local ?? 0,
                            n: UInt32(n), eps: eps, s: s,
                            pre: pre == nil ? 0 : 1)
        groups("norm_add_norm_bf16", rows, tpg: 256, tgmem: 256) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(c, offset: 0, index: 1)
            e.setBuffer(post.buf, offset: 0, index: 2)
            e.setBuffer((pre ?? post).buf, offset: 0, index: 3)
            e.setBuffer(y, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<NormAddArgs>.stride,
                       index: 5)
        }
    }

    func siluInPlace(x: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("silu_inplace", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&nn, length: 4, index: 1)
        }
    }

    func fmaInPlace(x: MTLBuffer, y: MTLBuffer, n: Int, s: Float) {
        var a = FmaArgs(n: UInt32(n), s: s)
        grid1D("fma_inplace", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(y, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<FmaArgs>.stride, index: 2)
        }
    }

    func gluRows(src: MTLBuffer, dst: MTLBuffer, rows: Int, width: Int) {
        var a = GluArgs(n: UInt32(rows), e: UInt32(width))
        grid1D("glu_rows", rows * width) { e in
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<GluArgs>.stride, index: 2)
        }
    }

    func depthwiseCausal(x: MTLBuffer, w: MTLBuffer, out: MTLBuffer,
                         rows: Int, width: Int, k: Int) {
        var a = DwArgs(n: UInt32(rows), e: UInt32(width), k: UInt32(k))
        grid1D("depthwise_causal", rows * width) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(w, offset: 0, index: 1)
            e.setBuffer(out, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<DwArgs>.stride, index: 3)
        }
    }

    func scaleHeadDims(x: MTLBuffer, scales: MTLBuffer, rows: Int,
                       width: Int, hd: Int) {
        var a = HeadScaleArgs(n: UInt32(rows), e: UInt32(width),
                              hd: UInt32(hd))
        grid1D("scale_head_dims", rows * width) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(scales, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<HeadScaleArgs>.stride,
                       index: 2)
        }
    }

    func gemmaAudioAttn(q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                        relk: MTLBuffer, out: MTLBuffer, rows: Int,
                        width: Int, heads: Int, hd: Int, chunk: Int,
                        context: Int, past: Int, cap: Float) {
        precondition(context <= 32,
                     "gemma_audio_attn stages one window's scores in a "
                     + "32-slot thread array")
        var a = AAttnArgs(n: UInt32(rows), e: UInt32(width),
                          heads: UInt32(heads), hd: UInt32(hd),
                          chunk: UInt32(chunk), ctx: UInt32(context),
                          past: UInt32(past), cap: cap)
        grid1D("gemma_audio_attn", rows * heads) { e in
            e.setBuffer(q, offset: 0, index: 0)
            e.setBuffer(k, offset: 0, index: 1)
            e.setBuffer(v, offset: 0, index: 2)
            e.setBuffer(relk, offset: 0, index: 3)
            e.setBuffer(out, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<AAttnArgs>.stride, index: 5)
        }
    }

    func ropeGemma(x: MTLBuffer, headDim: Int, nHead: Int, rotated: Int,
                   base: Float, pos: Int) {
        var a = RopeGemmaArgs(headDim: UInt32(headDim), nHead: UInt32(nHead),
                              rotated: UInt32(rotated), base: base,
                              pos: UInt32(pos))
        grid1D("rope_gemma", nHead * rotated) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RopeGemmaArgs>.stride,
                       index: 1)
        }
    }

    func rope(x: MTLBuffer, headDim: Int, nHead: Int, nRot: Int, base: Float,
              pos: Int) {
        var a = RopeArgs(headDim: UInt32(headDim), nHead: UInt32(nHead),
                         nRot: UInt32(nRot), base: base, pos: UInt32(pos))
        grid1D("rope_neox", nHead * (nRot / 2)) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RopeArgs>.stride, index: 1)
        }
    }

    func siluMul(a: MTLBuffer, b: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("silu_mul", n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    func mulSilu(a: MTLBuffer, b: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("mul_silu", n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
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

    func accumSq(dst: MTLBuffer, src: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("accum_sq", n) { e in
            e.setBuffer(dst, offset: 0, index: 0)
            e.setBuffer(src, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    func add(x: MTLBuffer, y: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("add_inplace", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(y, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    // The one dispatch reading TWO weights: ssm_dt and ssm_a are separate
    // tensors.
    func gdnGate(bPre: MTLBuffer, aPre: MTLBuffer, dtOff: WeightRef,
                 aOff: WeightRef, beta: MTLBuffer, g: MTLBuffer, nV: Int,
                 count: Int) {
        var a = GateArgs(dtOff: dtOff.local, aOff: aOff.local, nV: UInt32(nV))
        var total = UInt32(count)
        grid1D("gdn_gate", count) { e in
            e.setBuffer(bPre, offset: 0, index: 0)
            e.setBuffer(aPre, offset: 0, index: 1)
            e.setBuffer(dtOff.buf, offset: 0, index: 2)
            e.setBuffer(aOff.buf, offset: 0, index: 3)
            e.setBuffer(beta, offset: 0, index: 4)
            e.setBuffer(g, offset: 0, index: 5)
            e.setBytes(&a, length: MemoryLayout<GateArgs>.stride, index: 6)
            e.setBytes(&total, length: 4, index: 7)
        }
    }

    func gdnConv(qkvMix: MTLBuffer, convState: MTLBuffer, cwOff: WeightRef,
                 out: MTLBuffer, convDim: Int, dConv: Int) {
        var a = ConvArgs(cwOff: cwOff.local, convDim: UInt32(convDim),
                         dConv: UInt32(dConv))
        grid1D("gdn_conv", convDim) { e in
            e.setBuffer(qkvMix, offset: 0, index: 0)
            e.setBuffer(convState, offset: 0, index: 1)
            e.setBuffer(cwOff.buf, offset: 0, index: 2)
            e.setBuffer(out, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<ConvArgs>.stride, index: 4)
        }
    }

    func splitQGate(qFull: MTLBuffer, q: MTLBuffer, gate: MTLBuffer, hd: Int,
                    nH: Int) {
        var a = SplitArgs(hd: UInt32(hd), nH: UInt32(nH))
        grid1D("split_qgate", hd * nH) { e in
            e.setBuffer(qFull, offset: 0, index: 0)
            e.setBuffer(q, offset: 0, index: 1)
            e.setBuffer(gate, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<SplitArgs>.stride, index: 3)
        }
    }

    func kvAppend(kCur: MTLBuffer, vCur: MTLBuffer, K: MTLBuffer, V: MTLBuffer,
                  kvDim: Int, pos: Int) {
        var a = KVArgs(kvDim: UInt32(kvDim), pos: UInt32(pos))
        grid1D("kv_append", kvDim) { e in
            e.setBuffer(kCur, offset: 0, index: 0)
            e.setBuffer(vCur, offset: 0, index: 1)
            e.setBuffer(K, offset: 0, index: 2)
            e.setBuffer(V, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<KVArgs>.stride, index: 4)
        }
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

    func gdnConvBatch(qkvMixN: MTLBuffer, convState: MTLBuffer,
                      cwOff: WeightRef, outN: MTLBuffer, convDim: Int,
                      dConv: Int, N: Int, ring: StateRing = .inPlace) {
        precondition(dConv <= 4,
                     "gdn_conv_batch: ring[3] caps dConv at 4, got \(dConv)")
        var a = ConvBatchArgs(cwOff: cwOff.local, convDim: UInt32(convDim),
                              dConv: UInt32(dConv), N: UInt32(N),
                              slot0: UInt32(ring.slot0),
                              slots: UInt32(ring.slots),
                              stateElems: UInt32(convDim * (dConv - 1)))
        grid1D("gdn_conv_batch", convDim) { e in
            e.setBuffer(qkvMixN, offset: 0, index: 0)
            e.setBuffer(convState, offset: 0, index: 1)
            e.setBuffer(cwOff.buf, offset: 0, index: 2)
            e.setBuffer(outN, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<ConvBatchArgs>.stride,
                       index: 4)
        }
    }

    func gdnScanBatch(convOutN: MTLBuffer, keyDim: Int, valueDim: Int,
                      convDim: Int, gN: MTLBuffer, betaN: MTLBuffer,
                      S: MTLBuffer, oN: MTLBuffer, nV: Int, nK: Int, dS: Int,
                      qScale: Float, N: Int, ring: StateRing = .inPlace) {
        var a = ScanBatchArgs(nV: UInt32(nV), nK: UInt32(nK), dS: UInt32(dS),
                              qScale: qScale, N: UInt32(N),
                              convDim: UInt32(convDim), keyDim: UInt32(keyDim),
                              valueDim: UInt32(valueDim),
                              slot0: UInt32(ring.slot0),
                              slots: UInt32(ring.slots),
                              stateElems: UInt32(nV * dS * dS))
        let bind = { (e: MTLComputeCommandEncoder) in
            e.setBuffer(convOutN, offset: 0, index: 0)
            e.setBuffer(gN, offset: 0, index: 1)
            e.setBuffer(betaN, offset: 0, index: 2)
            e.setBuffer(S, offset: 0, index: 3)
            e.setBuffer(oN, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<ScanBatchArgs>.stride,
                       index: 5)
        }
        if [64, 128, 256].contains(dS) {
            let name = "gdn_scan_batch_k\(dS / 32)"
            push(name)
            let pipe = try! ctx.pipeline(name)
            e.setComputePipelineState(pipe)
            bind(e)
            e.dispatchThreadgroups(
                MTLSize(width: dS / 16, height: nV, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1,
                                               depth: 1))
            pop()
        } else {
            grid1D("gdn_scan_batch", nV * dS, bind)
        }
    }

    func splitQGateBatch(qFullN: MTLBuffer, qN: MTLBuffer, gateN: MTLBuffer,
                         hd: Int, nH: Int, N: Int) {
        var a = SplitArgs(hd: UInt32(hd), nH: UInt32(nH))
        var nn = UInt32(N)
        grid1D("split_qgate_batch", N * hd * nH) { e in
            e.setBuffer(qFullN, offset: 0, index: 0)
            e.setBuffer(qN, offset: 0, index: 1)
            e.setBuffer(gateN, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<SplitArgs>.stride, index: 3)
            e.setBytes(&nn, length: 4, index: 4)
        }
    }

    func ropeGemmaBatch(x: MTLBuffer, headDim: Int, nHead: Int, rotated: Int,
                        base: Float, basePos: Int, N: Int) {
        var a = RopeGemmaBatchArgs(headDim: UInt32(headDim),
                                   nHead: UInt32(nHead),
                                   rotated: UInt32(rotated), base: base,
                                   basePos: UInt32(basePos), N: UInt32(N))
        grid1D("rope_gemma_batch", N * nHead * rotated) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RopeGemmaBatchArgs>.stride,
                       index: 1)
        }
    }

    func ropeBatch(x: MTLBuffer, headDim: Int, nHead: Int, nRot: Int,
                   base: Float, basePos: Int, N: Int) {
        var a = RopeBatchArgs(headDim: UInt32(headDim), nHead: UInt32(nHead),
                              nRot: UInt32(nRot), base: base,
                              basePos: UInt32(basePos), N: UInt32(N))
        grid1D("rope_batch", N * nHead * (nRot / 2)) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&a, length: MemoryLayout<RopeBatchArgs>.stride,
                       index: 1)
        }
    }

    func ropeMBatch(x: MTLBuffer, pos3: MTLBuffer, headDim: Int, nHead: Int,
                    nRot: Int, base: Float, N: Int) {
        var a = RopeMBatchArgs(headDim: UInt32(headDim), nHead: UInt32(nHead),
                               nRot: UInt32(nRot), base: base, N: UInt32(N))
        grid1D("rope_mrope_batch", N * nHead * (nRot / 2)) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(pos3, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<RopeMBatchArgs>.stride,
                       index: 2)
        }
    }

    func kvAppendBatch(kCurN: MTLBuffer, vCurN: MTLBuffer, kAddr: MTLBuffer,
                       vAddr: MTLBuffer, pages: [MTLResource], kvDim: Int,
                       basePos: Int, P: Int, N: Int) {
        var a = KVBatchArgs(kvDim: UInt32(kvDim), basePos: UInt32(basePos),
                            P: UInt32(P), N: UInt32(N))
        e.useResources(pages, usage: .write)
        grid1D("kv_append_batch", N * kvDim) { e in
            e.setBuffer(kCurN, offset: 0, index: 0)
            e.setBuffer(vCurN, offset: 0, index: 1)
            e.setBuffer(kAddr, offset: 0, index: 2)
            e.setBuffer(vAddr, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<KVBatchArgs>.stride, index: 4)
        }
    }

    func kvShift(kAddr: MTLBuffer, vAddr: MTLBuffer, pages: [MTLResource],
                 scratch: MTLBuffer, rope: KVRope, from: Int, rows: Int,
                 delta: Int, P: Int) {
        precondition(!sync.grouped,
                     "kv_shift: the scatter reads what the gather wrote, so "
                     + "it needs the barrier a group would drop")
        var a = KVShiftArgs(kvDim: UInt32(rope.kvDim),
                            headDim: UInt32(rope.headDim),
                            nRot: UInt32(rope.nRot), base: rope.base,
                            from: UInt32(from), rows: UInt32(rows),
                            delta: UInt32(delta), P: UInt32(P))
        let vOff = rows * rope.kvDim * MemoryLayout<Float16>.stride
        e.useResources(pages, usage: [.read, .write])
        grid1D("kv_shift_gather", rows * rope.kvDim) { e in
            e.setBuffer(kAddr, offset: 0, index: 0)
            e.setBuffer(vAddr, offset: 0, index: 1)
            e.setBuffer(scratch, offset: 0, index: 2)
            e.setBuffer(scratch, offset: vOff, index: 3)
            e.setBytes(&a, length: MemoryLayout<KVShiftArgs>.stride, index: 4)
        }
        e.memoryBarrier(scope: .buffers)
        grid1D("kv_shift_scatter", rows * rope.kvDim) { e in
            e.setBuffer(scratch, offset: 0, index: 0)
            e.setBuffer(scratch, offset: vOff, index: 1)
            e.setBuffer(kAddr, offset: 0, index: 2)
            e.setBuffer(vAddr, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<KVShiftArgs>.stride, index: 4)
        }
        e.memoryBarrier(scope: .buffers)
    }

    func f16Gemm(_ w: MTLBuffer, X: MTLBuffer, out: MTLBuffer, K: Int, M: Int,
                 N: Int) {
        var a = F16WArgs(K: UInt32(K), M: UInt32(M))
        var nn = UInt32(N)
        // The spill path needs 8192 B of f32 temp; a fully in-bounds tile (M %
        // 64, N % 32) never spills and 6144 B suffices.
        let fullTile = M % 64 == 0 && N % 32 == 0
        precondition(ctx.matrixUnits,
                     "MetalEnc.f16Gemm: f16w_gemm_mm needs simdgroup matrix "
                     + "units; this GPU has none, so QwenMetalViT should never "
                     + "have been built (see QwenMetalBackend.supportsVision)")
        push("f16w_gemm_mm")
        let pipe = try! ctx.pipeline("f16w_gemm_mm")
        e.setComputePipelineState(pipe)
        e.setBuffer(w, offset: 0, index: 0)
        e.setBuffer(X, offset: 0, index: 1)
        e.setBuffer(out, offset: 0, index: 2)
        e.setBytes(&a, length: MemoryLayout<F16WArgs>.stride, index: 3)
        e.setBytes(&nn, length: 4, index: 4)
        e.setThreadgroupMemoryLength(fullTile ? 6144 : 8192, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: (N + 31) / 32, height: (M + 63) / 64, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        pop()
    }

    func layerNorm(x: MTLBuffer, w: MTLBuffer, b: MTLBuffer, y: MTLBuffer,
                   n: Int, rows: Int, eps: Float) {
        var a = LNArgs(n: UInt32(n), eps: eps)
        groups("vit_layernorm", rows, tpg: 256, tgmem: 256) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(w, offset: 0, index: 1)
            e.setBuffer(b, offset: 0, index: 2)
            e.setBuffer(y, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<LNArgs>.stride, index: 4)
        }
    }

    func addBiasRows(x: MTLBuffer, bias: MTLBuffer, m: Int, rows: Int) {
        var mm = UInt32(m)
        var total = UInt32(rows * m)
        grid1D("add_bias_rows", rows * m) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(bias, offset: 0, index: 1)
            e.setBytes(&mm, length: 4, index: 2)
            e.setBytes(&total, length: 4, index: 3)
        }
    }

    func gelu(x: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("gelu_tanh", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&nn, length: 4, index: 1)
        }
    }

    func visionRope(x: MTLBuffer, cos: MTLBuffer, sin: MTLBuffer,
                    rowStride: Int, off: Int, headDim: Int, nHead: Int,
                    N: Int) {
        var a = VRopeArgs(rowStride: UInt32(rowStride), off: UInt32(off),
                          headDim: UInt32(headDim), nHead: UInt32(nHead),
                          N: UInt32(N))
        grid1D("vit_rope", N * nHead * (headDim / 2)) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(cos, offset: 0, index: 1)
            e.setBuffer(sin, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<VRopeArgs>.stride, index: 3)
        }
    }

    func visionAttn(qkv: MTLBuffer, out: MTLBuffer, n: Int, embd: Int,
                    hd: Int, nHead: Int, scale: Float) {
        precondition(hd <= 128, "vit_attn lane slice caps head dim at 128")
        var a = VAttnArgs(n: UInt32(n), e: UInt32(embd), hd: UInt32(hd),
                          nHead: UInt32(nHead), scale: scale)
        let tq = 16
        let tgmem = ((2 * 32 + tq) * hd * MemoryLayout<Float>.stride + 15)
            & ~15
        precondition(tgmem <= ctx.device.maxThreadgroupMemoryLength,
                     "vit_attn: threadgroup memory \(tgmem)B exceeds the "
                     + "device max")
        push("vit_attn")
        let pipe = try! ctx.pipeline("vit_attn")
        e.setComputePipelineState(pipe)
        e.setBuffer(qkv, offset: 0, index: 0)
        e.setBuffer(out, offset: 0, index: 1)
        e.setBytes(&a, length: MemoryLayout<VAttnArgs>.stride, index: 2)
        e.setThreadgroupMemoryLength(tgmem, index: 0)
        e.dispatchThreadgroups(
            MTLSize(width: (n + tq - 1) / tq, height: nHead, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tq * 32, height: 1,
                                           depth: 1))
        pop()
    }

    func geluErf(x: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("gelu_erf", n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBytes(&nn, length: 4, index: 1)
        }
    }

    func addScaledRows(x: MTLBuffer, y: MTLBuffer, bias: MTLBuffer,
                       scale: MTLBuffer, m: Int, rows: Int) {
        var a = VResArgs(m: UInt32(m), total: UInt32(rows * m))
        grid1D("vit_add_scaled_rows", rows * m) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(y, offset: 0, index: 1)
            e.setBuffer(bias, offset: 0, index: 2)
            e.setBuffer(scale, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<VResArgs>.stride, index: 4)
        }
    }

    func adjacentRope(q: MTLBuffer, k: MTLBuffer, v: MTLBuffer,
                      qBias: MTLBuffer, kBias: MTLBuffer, vBias: MTLBuffer,
                      cos: MTLBuffer, sin: MTLBuffer, qkv: MTLBuffer,
                      embd: Int, headDim: Int, nHead: Int, N: Int) {
        var a = VQkvArgs(e: UInt32(embd), headDim: UInt32(headDim),
                         nHead: UInt32(nHead), N: UInt32(N))
        grid1D("vit_rope_adjacent_qkv", N * nHead * (headDim / 2)) { e in
            e.setBuffer(q, offset: 0, index: 0)
            e.setBuffer(k, offset: 0, index: 1)
            e.setBuffer(v, offset: 0, index: 2)
            e.setBuffer(qBias, offset: 0, index: 3)
            e.setBuffer(kBias, offset: 0, index: 4)
            e.setBuffer(vBias, offset: 0, index: 5)
            e.setBuffer(cos, offset: 0, index: 6)
            e.setBuffer(sin, offset: 0, index: 7)
            e.setBuffer(qkv, offset: 0, index: 8)
            e.setBytes(&a, length: MemoryLayout<VQkvArgs>.stride, index: 9)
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

    func q4GroupedNorm(x: MTLBuffer, weightOff: WeightRef, y: MTLBuffer,
                       n: Int, streams: Int, rows: Int, eps: Float) {
        var a = Q4NormArgs(woff: weightOff.local, n: UInt32(n),
                           streams: UInt32(streams), eps: eps)
        groups("q4_grouped_norm", rows, tpg: 256, tgmem: 128) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(weightOff.buf, offset: 0, index: 1)
            e.setBuffer(y, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4NormArgs>.stride, index: 3)
        }
    }

    func q4Lo(li: MTLBuffer, lo: MTLBuffer, width: Int, rank: Int,
              streams: Int, N: Int) {
        var a = Q4LoArgs(width: UInt32(width), rank: UInt32(rank),
                         streams: UInt32(streams), total: UInt32(N * width))
        grid1D("q4_lo", N * width) { e in
            e.setBuffer(li, offset: 0, index: 0)
            e.setBuffer(lo, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<Q4LoArgs>.stride, index: 2)
        }
    }

    func q4Mix(xn: MTLBuffer, gate: MTLBuffer, cur: MTLBuffer, n: Int,
               streams: Int, N: Int) {
        var a = Q4MixArgs(n: UInt32(n), streams: UInt32(streams),
                          total: UInt32(N * n))
        grid1D("q4_mix", N * n) { e in
            e.setBuffer(xn, offset: 0, index: 0)
            e.setBuffer(gate, offset: 0, index: 1)
            e.setBuffer(cur, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4MixArgs>.stride, index: 3)
        }
    }

    func q4Combine(r: MTLBuffer, out: MTLBuffer, li: MTLBuffer, n: Int,
                   streams: Int, width: Int, rank: Int, N: Int) {
        var a = Q4CombineArgs(n: UInt32(n), streams: UInt32(streams),
                              width: UInt32(width), rank: UInt32(rank),
                              total: UInt32(N * n * streams))
        grid1D("q4_combine", N * n * streams) { e in
            e.setBuffer(r, offset: 0, index: 0)
            e.setBuffer(out, offset: 0, index: 1)
            e.setBuffer(li, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4CombineArgs>.stride,
                       index: 3)
        }
    }

    func q4Spread(x: MTLBuffer, r: MTLBuffer, n: Int, streams: Int, N: Int) {
        var a = Q4MixArgs(n: UInt32(n), streams: UInt32(streams),
                          total: UInt32(N * n * streams))
        grid1D("q4_spread", N * n * streams) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(r, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<Q4MixArgs>.stride, index: 2)
        }
    }

    func q4MulSigmoid(a: MTLBuffer, b: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("q4_mul_sigmoid", n) { e in
            e.setBuffer(a, offset: 0, index: 0)
            e.setBuffer(b, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    func q4GatherRows(src: MTLBuffer, idx: MTLBuffer, idxOff: Int,
                      dst: MTLBuffer, width: Int, rows: Int) {
        var a = Q4RowsArgs(width: UInt32(width), rows: UInt32(rows))
        grid1D("q4_gather_rows", width * rows) { e in
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(idx, offset: idxOff, index: 1)
            e.setBuffer(dst, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4RowsArgs>.stride, index: 3)
        }
    }

    func q4ScatterAdd(src: MTLBuffer, idx: MTLBuffer, w: MTLBuffer,
                      off: Int, dst: MTLBuffer, width: Int, rows: Int) {
        var a = Q4RowsArgs(width: UInt32(width), rows: UInt32(rows))
        grid1D("q4_scatter_add", width * rows) { e in
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(idx, offset: off, index: 1)
            e.setBuffer(w, offset: off, index: 2)
            e.setBuffer(dst, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<Q4RowsArgs>.stride, index: 4)
        }
    }

    func q4GateShared(out: MTLBuffer, shared: MTLBuffer, s: MTLBuffer,
                      n: Int, N: Int) {
        var a = Q4GateArgs(n: UInt32(n), total: UInt32(N * n))
        grid1D("q4_gate_shared", N * n) { e in
            e.setBuffer(out, offset: 0, index: 0)
            e.setBuffer(shared, offset: 0, index: 1)
            e.setBuffer(s, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4GateArgs>.stride, index: 3)
        }
    }

    func q4PleGate(key: MTLBuffer, query: MTLBuffer, value: MTLBuffer,
                   gated: MTLBuffer, n: Int, streams: Int, N: Int) {
        var a = Q4MixArgs(n: UInt32(n), streams: UInt32(streams),
                          total: UInt32(N * n))
        groups("q4_ple_gate", N * streams, tpg: 256, tgmem: 128) { e in
            e.setBuffer(key, offset: 0, index: 0)
            e.setBuffer(query, offset: 0, index: 1)
            e.setBuffer(value, offset: 0, index: 2)
            e.setBuffer(gated, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<Q4MixArgs>.stride, index: 4)
        }
    }

    private static func holdsTop(_ name: String, experts: Int, used: Int) {
        precondition(experts <= 256 && used <= 16,
                     "\(name) holds 256 experts and 16 picks")
    }

    func q4Route(logits: MTLBuffer, weight: MTLBuffer, args: MTLBuffer,
                 route: Q4RouteArgs, row: Int = 0) {
        MetalEnc.holdsTop("q4_route", experts: Int(route.experts),
                          used: Int(route.used))
        var a = route
        let fl = MemoryLayout<Float>.stride
        groups("q4_route", 1, tpg: 256, tgmem: MetalEnc.topBytes) { e in
            e.setBuffer(logits, offset: row * Int(a.experts) * fl, index: 0)
            e.setBuffer(weight, offset: row * Int(a.used) * fl, index: 1)
            e.setBuffer(args, offset: row * 3 * Int(a.used) * 256, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4RouteArgs>.stride, index: 3)
        }
    }

    static func iqArgs(_ ty: GGUFType) -> (ty: UInt32, blk: UInt32) {
        (UInt32(bitPattern: ty.rawValue),
         UInt32(GGUF.rowByteCount(ty, Blocks.superBlock)))
    }

    func gemvAt(_ w: GGUFTensor, rows m: Int, buf: MTLBuffer, x: MTLBuffer,
                xOffBytes: Int, out: MTLBuffer, outOffBytes: Int,
                args: MTLBuffer, argsOffBytes: Int) {
        let found = MetalEnc.kernel(w.type, "_gemv", in: MetalEnc.kqGemvTypes)
        precondition(found != nil && Blocks.superBlocked(w.type),
                     "gemvAt: no super-block gemv for \(w.type)")
        let split = MetalEnc.gemvSplit(w.type, m: m, k: w.dims[0])
        groups(found!, (m + 7) / 8, tpg: 32 * split) { e in
            e.setBuffer(buf, offset: 0, index: 0)
            e.setBuffer(x, offset: xOffBytes, index: 1)
            e.setBuffer(out, offset: outOffBytes, index: 2)
            e.setBuffer(args, offset: argsOffBytes, index: 3)
        }
    }

    func q4Pool(raw: MTLBuffer, carry: MTLBuffer, pooled: MTLBuffer,
                normOff: WeightRef, firsts: MTLBuffer, args: Q4PoolArgs,
                blocks: Int) {
        precondition(args.nRot <= args.dim,
                     "q4_pool turns \(args.nRot) values of a key of "
                     + "\(args.dim)")
        var a = args
        groups("q4_pool", blocks, tpg: Int(a.dim),
               tgmem: (32 + Int(a.dim)) * 4) { e in
            e.setBuffer(raw, offset: 0, index: 0)
            e.setBuffer(carry, offset: 0, index: 1)
            e.setBuffer(pooled, offset: 0, index: 2)
            e.setBuffer(normOff.buf, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<Q4PoolArgs>.stride, index: 4)
            e.setBuffer(firsts, offset: 0, index: 5)
        }
    }

    func q4Carry(raw: MTLBuffer, from: MTLBuffer, to: MTLBuffer,
                 args: Q4CarryArgs) {
        var a = args
        grid1D("q4_carry", Int(a.pool * a.dim)) { e in
            e.setBuffer(raw, offset: 0, index: 0)
            e.setBuffer(from, offset: 0, index: 1)
            e.setBuffer(to, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4CarryArgs>.stride, index: 3)
        }
    }

    func q4Score(q: MTLBuffer, pooled: MTLBuffer, score: MTLBuffer,
                 args: Q4ScoreArgs) {
        var a = args
        grid1D("q4_score", Int(a.width * a.n)) { e in
            e.setBuffer(q, offset: 0, index: 0)
            e.setBuffer(pooled, offset: 0, index: 1)
            e.setBuffer(score, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4ScoreArgs>.stride, index: 3)
        }
    }

    func q4Bits(cells: MTLBuffer, count: MTLBuffer, args: Q4BitsArgs,
                bits: MTLBuffer, N: Int) {
        var a = args
        groups("q4_bits", N, tpg: 256) { e in
            e.setBuffer(cells, offset: 0, index: 0)
            e.setBuffer(count, offset: 0, index: 1)
            e.setBuffer(bits, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4BitsArgs>.stride, index: 3)
        }
    }

    func q4Select(score: MTLBuffer, cells: MTLBuffer, count: MTLBuffer,
                  args: Q4SelectArgs, N: Int) {
        var a = args
        groups("q4_select", N, tpg: 512, tgmem: (256 + 1024 + 8) * 4) { e in
            e.setBuffer(score, offset: 0, index: 0)
            e.setBuffer(cells, offset: 0, index: 1)
            e.setBuffer(count, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4SelectArgs>.stride,
                       index: 3)
        }
    }

    func q4Mean(r: MTLBuffer, dst: MTLBuffer, n: Int, streams: Int,
                stride: Int, off: Int, N: Int) {
        var a = Q4MeanArgs(n: UInt32(n), streams: UInt32(streams),
                           stride: UInt32(stride), off: UInt32(off),
                           total: UInt32(N * n))
        grid1D("q4_mean", N * n) { e in
            e.setBuffer(r, offset: 0, index: 0)
            e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&a, length: MemoryLayout<Q4MeanArgs>.stride, index: 2)
        }
    }

    func q4Dconv(x: MTLBuffer, dyn: MTLBuffer, baseOff: WeightRef,
                 out: MTLBuffer, n: Int, group: Int, kernel: Int, side: Int,
                 block: Int, dstride: Int, rows: Int) {
        var a = Q4DconvArgs(woff: baseOff.local, n: UInt32(n),
                            group: UInt32(group), taps: UInt32(kernel),
                            side: UInt32(side), block: UInt32(block),
                            dstride: UInt32(dstride),
                            total: UInt32(rows * n))
        grid1D("q4_dconv", rows * n) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(dyn, offset: 0, index: 1)
            e.setBuffer(baseOff.buf, offset: 0, index: 2)
            e.setBuffer(out, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<Q4DconvArgs>.stride, index: 4)
        }
    }

    func q4PleHist(x: MTLBuffer, old: MTLBuffer, hist: MTLBuffer,
                   wide: Int, cols: Int, m: Int) {
        var a = Q4HistArgs(wide: UInt32(wide), cols: UInt32(cols),
                           m: UInt32(m))
        grid1D("q4_ple_hist", wide) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(old, offset: 0, index: 1)
            e.setBuffer(hist, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4HistArgs>.stride, index: 3)
        }
    }

    static let idTileTypes: Set<GGUFType> = [.q4k, .q5k, .q6k, .iq4_xs]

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

    func q4Picks(logits: MTLBuffer, weight: MTLBuffer, seat: MTLBuffer,
                 experts: Int, used: Int, N: Int) {
        MetalEnc.holdsTop("q4_picks", experts: experts, used: used)
        var a = Q4PickArgs(experts: UInt32(experts), used: UInt32(used),
                           rows: UInt32(N))
        groups("q4_picks", N, tpg: 256, tgmem: MetalEnc.topBytes) { e in
            e.setBuffer(logits, offset: 0, index: 0)
            e.setBuffer(weight, offset: 0, index: 1)
            e.setBuffer(seat, offset: 0, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4PickArgs>.stride, index: 3)
        }
    }

    func q4Tiles(_ t: Q4TileBuffers, args: Q4TileArgs) {
        var a = args
        groups("q4_tiles", 1, tpg: 256) { e in
            for (k, b) in [t.seat, t.weight, t.rows, t.sorted, t.inv,
                           t.tiles, t.grid].enumerated() {
                e.setBuffer(b, offset: 0, index: k)
            }
            e.setBytes(&a, length: MemoryLayout<Q4TileArgs>.stride, index: 7)
        }
    }

    func q4PairSum(y: MTLBuffer, weight: MTLBuffer, inv: MTLBuffer,
                   out: MTLBuffer, n: Int, used: Int, N: Int) {
        var a = Q4PairArgs(n: UInt32(n), used: UInt32(used),
                           total: UInt32(N * n))
        grid1D("q4_pair_sum", N * n) { e in
            e.setBuffer(y, offset: 0, index: 0)
            e.setBuffer(weight, offset: 0, index: 1)
            e.setBuffer(inv, offset: 0, index: 2)
            e.setBuffer(out, offset: 0, index: 3)
            e.setBytes(&a, length: MemoryLayout<Q4PairArgs>.stride, index: 4)
        }
    }

    func q4Copy(src: MTLBuffer, dst: MTLBuffer, n: Int) {
        var nn = UInt32(n)
        grid1D("q4_copy", n) { e in
            e.setBuffer(src, offset: 0, index: 0)
            e.setBuffer(dst, offset: 0, index: 1)
            e.setBytes(&nn, length: 4, index: 2)
        }
    }

    func q4MoeSum(y: MTLBuffer, weight: MTLBuffer, out: MTLBuffer, n: Int,
                  used: Int, row: Int = 0) {
        var a = Q4SumArgs(n: UInt32(n), used: UInt32(used))
        let fl = MemoryLayout<Float>.stride
        grid1D("q4_moe_sum", n) { e in
            e.setBuffer(y, offset: row * used * n * fl, index: 0)
            e.setBuffer(weight, offset: row * used * fl, index: 1)
            e.setBuffer(out, offset: row * n * fl, index: 2)
            e.setBytes(&a, length: MemoryLayout<Q4SumArgs>.stride, index: 3)
        }
    }

    func q4PleConv(x: MTLBuffer, gated: MTLBuffer, r: MTLBuffer,
                   hist: MTLBuffer, weightOff: WeightRef, type: GGUFType,
                   wide: Int, N: Int, cols: Int, kernel: Int, dilation: Int) {
        precondition(type == .f16,
                     "q4_ple_conv reads its weight as half, not \(type)")
        var a = Q4ConvArgs(woff: weightOff.local, wide: UInt32(wide),
                           tokens: UInt32(N), cols: UInt32(cols),
                           kernel: UInt32(kernel),
                           dilation: UInt32(dilation))
        grid1D("q4_ple_conv", wide) { e in
            e.setBuffer(x, offset: 0, index: 0)
            e.setBuffer(gated, offset: 0, index: 1)
            e.setBuffer(r, offset: 0, index: 2)
            e.setBuffer(hist, offset: 0, index: 3)
            e.setBuffer(weightOff.buf, offset: 0, index: 4)
            e.setBytes(&a, length: MemoryLayout<Q4ConvArgs>.stride, index: 5)
        }
    }
}

struct Q4NormArgs { var woff: UInt64; var n: UInt32; var streams: UInt32
                    var eps: Float }
struct Q4LoArgs { var width: UInt32; var rank: UInt32; var streams: UInt32
                  var total: UInt32 }
struct Q4MixArgs { var n: UInt32; var streams: UInt32; var total: UInt32 }
struct Q4CombineArgs { var n: UInt32; var streams: UInt32; var width: UInt32
                       var rank: UInt32; var total: UInt32 }
struct Q4RowsArgs { var width: UInt32; var rows: UInt32 }
struct Q4RouteArgs { var gate: UInt64; var up: UInt64; var down: UInt64
                     var gateStride: UInt64; var upStride: UInt64
                     var downStride: UInt64; var experts: UInt32
                     var used: UInt32; var K: UInt32; var F: UInt32
                     var tyG: UInt32; var blkG: UInt32; var tyU: UInt32
                     var blkU: UInt32; var tyD: UInt32; var blkD: UInt32 }
struct Q4SumArgs { var n: UInt32; var used: UInt32 }
struct Q4PickArgs { var experts: UInt32; var used: UInt32
                    var rows: UInt32 }
struct Q4TileArgs { var rows: UInt32; var used: UInt32; var experts: UInt32
                    var rowsUp: UInt32; var rowsDown: UInt32 }
struct Q4TileBuffers {
    let seat, weight, rows, sorted, inv, tiles, grid: MTLBuffer
}
struct Q4PoolArgs { var woff: UInt64; var dim: UInt32; var pool: UInt32
                    var first: UInt32; var pos0: UInt32; var carried: UInt32
                    var nRot: UInt32; var base: Float; var eps: Float }
struct Q4CarryArgs { var dim: UInt32; var pos0: UInt32; var n: UInt32
                     var carried: UInt32; var pool: UInt32 }
struct Q4ScoreArgs { var dim: UInt32; var heads: UInt32; var pool: UInt32
                     var pos0: UInt32; var width: UInt32; var n: UInt32
                     var scale: Float }
struct Q4SelectArgs { var pool: UInt32; var top: UInt32; var pos0: UInt32
                      var width: UInt32; var stride: UInt32 }
struct Q4DconvArgs {
    var woff: UInt64; var n: UInt32; var group: UInt32; var taps: UInt32
    var side: UInt32; var block: UInt32; var dstride: UInt32; var total: UInt32
}
struct Q4HistArgs { var wide: UInt32; var cols: UInt32; var m: UInt32 }
struct Q4PairArgs { var n: UInt32; var used: UInt32; var total: UInt32 }
struct Q4MeanArgs { var n: UInt32; var streams: UInt32; var stride: UInt32
                    var off: UInt32; var total: UInt32 }
struct Q4GateArgs { var n: UInt32; var total: UInt32 }
struct Q4ConvArgs { var woff: UInt64; var wide: UInt32; var tokens: UInt32
                    var cols: UInt32; var kernel: UInt32
                    var dilation: UInt32 }

// Mirrors of the MSL kargs structs, same field order and types. Weight byte
// offsets are UInt64 (a weight buffer exceeds 4 GB) and lead for alignment.
struct NormArgs { var woff: UInt64; var n: UInt32; var eps: Float }
struct NormBatchArgs {
    var woff: UInt64; var n: UInt32; var eps: Float
    var xStride: UInt32; var yStride: UInt32
}
struct RowArgs {
    var woff: UInt64; var d: UInt32; var xoff: UInt32; var eps: Float
}
struct RowBatchArgs {
    var d: UInt32; var rowsPerTok: UInt32; var tokStride: UInt32
    var eps: Float
}
struct RopeGemmaBatchArgs {
    var headDim: UInt32; var nHead: UInt32; var rotated: UInt32
    var base: Float; var basePos: UInt32; var N: UInt32
}
struct RopeArgs {
    var headDim: UInt32; var nHead: UInt32; var nRot: UInt32
    var base: Float; var pos: UInt32
}
struct GeluMulArgs { var n: UInt32; var boff: UInt32 }
struct GeluMulRowsArgs {
    var n: UInt32; var rows: UInt32; var aStride: UInt32
    var bStride: UInt32; var boff: UInt32
}
struct GVAttnArgs { var n: UInt32; var hd: UInt32; var nHead: UInt32 }
struct GVRopeArgs {
    var rowStride: UInt32; var off: UInt32; var headDim: UInt32
    var nHead: UInt32; var N: UInt32
}
struct RopeGemmaArgs {
    var headDim: UInt32; var nHead: UInt32; var rotated: UInt32
    var base: Float; var pos: UInt32
}
struct AssistTopArgs { var n: UInt32; var k: UInt32 }
struct AssistPickArgs {
    var woff: UInt64; var ooff: UInt64
    var dim: UInt32; var per: UInt32; var clusters: UInt32
    var rowBytes: UInt32
}
struct FmaArgs { var n: UInt32; var s: Float }
struct SrqArgs { var n: UInt32; var s: Float; var lo: Float; var hi: Float }
struct SrqPair {
    var sIn: Float; var loIn: Float; var hiIn: Float
    var sOut: Float; var loOut: Float; var hiOut: Float
}
struct NormAddArgs {
    var woffPost: UInt64; var woffPre: UInt64; var n: UInt32; var eps: Float
    var s: Float; var pre: UInt32
}
struct GluArgs { var n: UInt32; var e: UInt32 }
struct HadArgs { var K: UInt32; var blocks: UInt32; var scale: Float }
struct NormHadArgs {
    var woff: UInt64; var n: UInt32; var eps: Float
    var xStride: UInt32; var yStride: UInt32; var scale: Float
}
struct GroupArgs { var hd: UInt32; var nk: UInt32; var rep: UInt32; var rows: UInt32 }
struct DwArgs { var n: UInt32; var e: UInt32; var k: UInt32 }
struct HeadScaleArgs { var n: UInt32; var e: UInt32; var hd: UInt32 }
struct AAttnArgs {
    var n: UInt32; var e: UInt32; var heads: UInt32; var hd: UInt32
    var chunk: UInt32; var ctx: UInt32; var past: UInt32; var cap: Float
}
struct GateArgs { var dtOff: UInt64; var aOff: UInt64; var nV: UInt32 }
struct ConvArgs { var cwOff: UInt64; var convDim: UInt32; var dConv: UInt32 }
struct SplitArgs { var hd: UInt32; var nH: UInt32 }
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
struct KVArgs { var kvDim: UInt32; var pos: UInt32 }
struct ConvBatchArgs {
    var cwOff: UInt64; var convDim: UInt32; var dConv: UInt32; var N: UInt32
    var slot0: UInt32; var slots: UInt32; var stateElems: UInt32
}
struct ScanBatchArgs {
    var nV: UInt32; var nK: UInt32; var dS: UInt32; var qScale: Float
    var N: UInt32; var convDim: UInt32; var keyDim: UInt32
    var valueDim: UInt32
    var slot0: UInt32; var slots: UInt32; var stateElems: UInt32
}
struct RopeBatchArgs {
    var headDim: UInt32; var nHead: UInt32; var nRot: UInt32
    var base: Float; var basePos: UInt32; var N: UInt32
}
struct RopeMBatchArgs {
    var headDim: UInt32; var nHead: UInt32; var nRot: UInt32
    var base: Float; var N: UInt32
}
struct KVBatchArgs {
    var kvDim: UInt32; var basePos: UInt32; var P: UInt32; var N: UInt32
}
struct KVShiftArgs {
    var kvDim: UInt32; var headDim: UInt32; var nRot: UInt32; var base: Float
    var from: UInt32; var rows: UInt32; var delta: UInt32; var P: UInt32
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
struct Q4BitsArgs { var stride: UInt32; var words: UInt32; var pool: UInt32 }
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
struct F16WArgs { var K: UInt32; var M: UInt32 }
struct LNArgs { var n: UInt32; var eps: Float }
struct VRopeArgs {
    var rowStride: UInt32; var off: UInt32; var headDim: UInt32
    var nHead: UInt32; var N: UInt32
}
struct VAttnArgs {
    var n: UInt32; var e: UInt32; var hd: UInt32; var nHead: UInt32
    var scale: Float
}
struct VResArgs { var m: UInt32; var total: UInt32 }
struct VQkvArgs {
    var e: UInt32; var headDim: UInt32; var nHead: UInt32; var N: UInt32
}
