import Foundation

enum Touch: UInt8 { case read, write, both }

enum ArgType: UInt8 { case u32, f32, u64 }

enum GridRule: UInt8 { case threads, groups, fitted }

struct KernelBind {
    let index: Int
    let touch: Touch
    let weight: Bool
}

struct KernelField {
    let name: String
    let type: ArgType
    let offset: Int
}

struct KernelArgs {
    let index: Int
    let fields: [KernelField]
    let stride: Int
}

struct KernelRow {
    let id: Int
    let name: String
    let binds: [KernelBind]
    let args: [KernelArgs]
    let rule: GridRule
    let lanes: Int
    let tgmem: Int
    let wide: Int

    func threads(most: Int, room: Int, wide: Int, width: Int,
                 asked: Int) -> Int {
        var out = asked
        if rule == .threads {
            out = most
        } else if rule == .fitted {
            out = min(wide, most)
        } else if self.wide >= 0 && wide <= Kernels.spreadGrid {
            let spread = min((width + 31) / 32 * 32, Kernels.spreadMost)
            out = min(max(asked, spread), room / 32 * 32)
        }
        return out
    }
}

package enum Kernel: Int, CaseIterable {
    case rmsnormBatch, addRmsnormBatch, rmsnormHad512, addRmsnormHad512
    case hadamard512, hadamard512Inv, hadamard1024, hadamard1024Inv
    case hadamard4096, hadamard4096Inv, hadamardGroup
    case siluMul, addInplace, mulSilu, accumSq
    case rmsnormRows, rmsnormRowsSilu, l2normRowsBatch
    case gdnGate, gdnConv, gdnConvBatch
    case gdnScanBatch, gdnScanBatchK2, gdnScanBatchK4, gdnScanBatchK8
    case splitQGate, splitQGateBatch
    case ropeNeox, ropeBatch, ropeMropeBatch
    case scaleInplace, addScaled, geluMul, geluMulRows
    case rmsnormRowsBF16, rmsnormRowsNoweight, rmsnormBatchBF16
    case normAddNormBF16, ropeGemma, ropeGemmaBatch
    case q4Spread, q4Mean, q4GroupedNorm, q4PleGate, q4PleConv, q4Lo
    case q4Mix, q4Combine, q4Pool, q4Carry, q4Score, q4Select, q4Bits
    case q4GateShared, moeRoute, moeSum, moePicks, moeTiles
    case moeGatherRows, moeScatterAdd, moePairSum, q4Copy, q4MulSigmoid
    case q4Dconv
    case argmaxRows, softcap, rmsnorm
    case rmsnormBF16, assistTopClusters, assistClusterArgmax
    case inkUnit, inkMix, inkDots, inkBlend, inkCtrlDown, inkCtrlMix
    case inkConv, inkPast, inkClip, inkStore, inkStoreH, inkCopy
    case inkScores, inkScoresH, inkSoft, inkAttend, inkAttendH, inkAdd
    case inkTop, inkRows, inkRowLanes, inkDense, inkSitu, inkSum, inkHeads
    case inkNear, inkNearH, inkSoftRows, inkWindow, inkWindowH, inkGate
    case inkGather, inkChosen, inkKeep, inkKeepH, inkGrow, inkGrowH
    case inkFuse, inkRope, inkDstore, inkDscores, inkDsoft, inkDattend
    case inkDsum, inkDsilu, inkMjoin, inkMstate, inkMlogits, inkMsure
    case gemmaVitRope, gemmaVitAttn, gemmaAudioAttn, geluTanh, siluInplace
    case fmaInplace, gluRows, depthwiseCausal, scaleHeadDims
    case f16wGemm, vitLayernorm, addBiasRows, geluErf
    case vitRope, vitRopeAdjacent, vitAttn, vitAddScaledRows
    case l2normRows, kvAppend, kvAppendBatch, kvShiftGather, kvShiftScatter
    case srqInplace, srqTo, q4PleHist
    case ropeNorm
    case vitCells
}

enum Kernels {

    static let rows: [KernelRow] = {
        let made = specs.map { s in
            let blocks = s.args.map { text in args(text) }
            return KernelRow(id: s.id.rawValue, name: s.name,
                             binds: binds(s.binds), args: blocks,
                             rule: s.rule, lanes: s.lanes, tgmem: s.tgmem,
                             wide: place(s.wide, blocks))
        }
        precondition(made.count == Kernel.allCases.count
                     && made.indices.allSatisfy { i in made[i].id == i },
                     "the kernel table is not in the order of Kernel")
        precondition(made.allSatisfy { row in
            row.args.allSatisfy { block in block.stride <= blockBytes }
        }, "an argument block passes \(blockBytes) bytes")
        return made
    }()

    static let blockBytes = 128

    static let spreadMost = Flags.int("norm-lanes") ?? 1024

    static let spreadGrid = Flags.int("norm-grid") ?? 32

    private struct Spec {
        let id: Kernel
        let name: String
        let binds: String
        let args: [String]
        let rule: GridRule
        let lanes: Int
        let tgmem: Int
        let wide: String
    }

    private static func s(_ id: Kernel, _ name: String, _ binds: String,
                          _ args: [String], _ rule: GridRule = .threads,
                          lanes: Int = 0, tgmem: Int = 0,
                          wide: String = "") -> Spec {
        Spec(id: id, name: name, binds: binds, args: args, rule: rule,
             lanes: lanes, tgmem: tgmem, wide: wide)
    }

    private static func place(_ name: String,
                              _ blocks: [KernelArgs]) -> Int {
        let names = blocks.flatMap { block in
            block.fields.map { field in field.name }
        }
        let at = names.firstIndex(of: name) ?? -1
        precondition(name.isEmpty || at >= 0, "no field \(name) in a row")
        return at
    }

    private static let norm =
        "woff:q n:u eps:f xStride:u yStride:u"
    private static let had = "K:u blocks:u scale:f"
    private static let row = "woff:q d:u xoff:u eps:f"
    private static let scan = "nV:u nK:u dS:u qScale:f N:u convDim:u "
        + "keyDim:u valueDim:u slot0:u slots:u stateElems:u"
    private static let conv = "cwOff:q convDim:u dConv:u"
    private static let mix = "width:u states:u queries:u s0:u s1:u s2:u "
        + "s3:u s4:u normed:u stride:u scale:f mixEps:f eps:f"
    private static let clip = "rows1:u width1:u unit1:u scaled1:u rows2:u "
        + "width2:u unit2:u scaled2:u base:u limit1:f mult:f eps:f "
        + "limit2:f logAlpha:f logFloor:f"
    private static let store = "width:u headDim:u ring:u base:u"
    private static let read = "ring:u headDim:u per:u nRel:u extent:u "
        + "window:u base:u reach:u heads:u from:u scale:f"
    private static let expert = "off:q width:u rows:u pair:u used:u token:u"
    private static let heads = "headDim:u heads:u tokens:u from:u"
    private static let near = "headDim:u span:u ring:u first:u last:u"
    private static let softRows = "span:u tokens:u nRel:u extent:u "
        + "window:u base:u first:u heads:u from:u scale:f"
    private static let window = "span:u ring:u first:u last:u"
    private static let keep = "width:u headDim:u ring:u back:u window:u "
        + "first:u"
    private static let grow = "headDim:u ring:u next:u"
    private static let drafted = "headDim:u heads:u per:u kvDim:u seen:u "
        + "from:u "
    private static let shift = "kvDim:u headDim:u nRot:u base:f from:u "
        + "rows:u delta:u P:u"
    private static let clamp = "n:u s:f lo:f hi:f"

    private static let specs: [Spec] = [
        s(.rmsnormBatch, "rmsnorm_batch", "rRw", ["3 " + norm], .groups,
          lanes: 256, tgmem: 128, wide: "n"),
        s(.addRmsnormBatch, "add_rmsnorm_batch", "brRw", ["4 " + norm],
          .groups, lanes: 256, tgmem: 128, wide: "n"),
        s(.rmsnormHad512, "rmsnorm_had_512", "rrRwwr",
          ["6 " + norm + " scale:f"], .groups, tgmem: 128),
        s(.addRmsnormHad512, "add_rmsnorm_had_512", "brRwwr",
          ["6 " + norm + " scale:f"], .groups, tgmem: 128),
        s(.hadamard512, "hadamard_512", "rwr", ["3 " + had], .groups,
          lanes: 128),
        s(.hadamard512Inv, "hadamard_512_inv", "rwr", ["3 " + had],
          .groups, lanes: 128),
        s(.hadamard1024, "hadamard_1024", "rwr", ["3 " + had], .groups,
          lanes: 256, tgmem: 4096),
        s(.hadamard1024Inv, "hadamard_1024_inv", "rwr", ["3 " + had],
          .groups, lanes: 256, tgmem: 4096),
        s(.hadamard4096, "hadamard_4096", "rwr", ["3 " + had], .groups,
          lanes: 256, tgmem: 16384),
        s(.hadamard4096Inv, "hadamard_4096_inv", "rwr", ["3 " + had],
          .groups, lanes: 256, tgmem: 16384),
        s(.hadamardGroup, "hadamard_group", "rw",
          ["2 hd:u nk:u rep:u rows:u"]),
        s(.siluMul, "silu_mul", "br", ["2 n:u"]),
        s(.addInplace, "add_inplace", "br", ["2 n:u"]),
        s(.mulSilu, "mul_silu", "br", ["2 n:u"]),
        s(.accumSq, "accum_sq", "br", ["2 n:u"]),
        s(.rmsnormRows, "rmsnorm_rows", "bR", ["2 " + row], .groups,
          lanes: 128, tgmem: 128, wide: "d"),
        s(.rmsnormRowsSilu, "rmsnorm_rows_silu", "bRr", ["3 " + row],
          .groups, lanes: 128, tgmem: 128, wide: "d"),
        s(.l2normRowsBatch, "l2norm_rows_batch", "b",
          ["1 d:u rowsPerTok:u tokStride:u eps:f"], .groups, lanes: 128,
          tgmem: 128, wide: "d"),
        s(.gdnGate, "gdn_gate", "rrRRww",
          ["6 dtOff:q aOff:q nV:u", "7 total:u"]),
        s(.gdnConv, "gdn_conv", "rbRw", ["4 " + conv]),
        s(.gdnConvBatch, "gdn_conv_batch", "rbRw",
          ["4 " + conv + " N:u slot0:u slots:u stateElems:u"]),
        s(.gdnScanBatch, "gdn_scan_batch", "rrrbw", ["5 " + scan]),
        s(.gdnScanBatchK2, "gdn_scan_batch_k2", "rrrbw", ["5 " + scan],
          .groups, lanes: 128),
        s(.gdnScanBatchK4, "gdn_scan_batch_k4", "rrrbw", ["5 " + scan],
          .groups, lanes: 128),
        s(.gdnScanBatchK8, "gdn_scan_batch_k8", "rrrbw", ["5 " + scan],
          .groups, lanes: 128),
        s(.splitQGate, "split_qgate", "rww", ["3 hd:u nH:u"]),
        s(.splitQGateBatch, "split_qgate_batch", "rww",
          ["3 hd:u nH:u", "4 N:u"]),
        s(.ropeNeox, "rope_neox", "b",
          ["1 headDim:u nHead:u nRot:u base:f pos:u"]),
        s(.ropeBatch, "rope_batch", "b",
          ["1 headDim:u nHead:u nRot:u base:f basePos:u N:u"]),
        s(.ropeMropeBatch, "rope_mrope_batch", "br",
          ["2 headDim:u nHead:u nRot:u base:f N:u"]),
        s(.scaleInplace, "scale_inplace", "b", ["1 n:u", "2 s:f"]),
        s(.addScaled, "add_scaled", "br", ["2 n:u", "3 s:f"]),
        s(.geluMul, "gelu_mul", "br", ["2 n:u boff:u"]),
        s(.geluMulRows, "gelu_mul_rows", "br",
          ["2 n:u rows:u aStride:u bStride:u boff:u"]),
        s(.rmsnormRowsBF16, "rmsnorm_rows_bf16", "bR", ["2 " + row],
          .groups, lanes: 128, tgmem: 128, wide: "d"),
        s(.rmsnormRowsNoweight, "rmsnorm_rows_noweight", "b", ["1 " + row],
          .groups, lanes: 128, tgmem: 128, wide: "d"),
        s(.rmsnormBatchBF16, "rmsnorm_batch_bf16", "rRw",
          ["3 woff:q n:u eps:f"], .groups, lanes: 256, tgmem: 128,
          wide: "n"),
        s(.normAddNormBF16, "norm_add_norm_bf16", "brRRw",
          ["5 woffPost:q woffPre:q n:u eps:f s:f pre:u"], .groups,
          lanes: 256, tgmem: 256, wide: "n"),
        s(.ropeGemma, "rope_gemma", "b",
          ["1 headDim:u nHead:u rotated:u base:f pos:u"]),
        s(.ropeGemmaBatch, "rope_gemma_batch", "b",
          ["1 headDim:u nHead:u rotated:u base:f basePos:u N:u"]),
        s(.q4Spread, "q4_spread", "rw", ["2 n:u streams:u total:u"]),
        s(.q4Mean, "q4_mean", "rw",
          ["2 n:u streams:u stride:u off:u total:u"]),
        s(.q4GroupedNorm, "q4_grouped_norm", "rRw",
          ["3 woff:q n:u streams:u eps:f"], .groups, lanes: 256, tgmem: 128),
        s(.q4PleGate, "q4_ple_gate", "rrrw", ["4 n:u streams:u total:u"],
          .groups, lanes: 256, tgmem: 128),
        s(.q4PleConv, "q4_ple_conv", "rrbbR",
          ["5 woff:q wide:u tokens:u cols:u kernel_:u dilation:u"]),
        s(.q4Lo, "q4_lo", "bw", ["2 width:u rank:u streams:u total:u"]),
        s(.q4Mix, "q4_mix", "rrw", ["3 n:u streams:u total:u"]),
        s(.q4Combine, "q4_combine", "brr",
          ["3 n:u streams:u width:u rank:u total:u"]),
        s(.q4Pool, "q4_pool", "rrwR_r",
          ["4 woff:q dim:u pool:u first:u pos0:u carried:u nRot:u base:f "
           + "eps:f"], .groups),
        s(.q4Carry, "q4_carry", "rrw",
          ["3 dim:u pos0:u n:u carried:u pool:u"]),
        s(.q4Score, "q4_score", "rrw",
          ["3 dim:u heads:u pool:u pos0:u width:u n:u scale:f"]),
        s(.q4Select, "q4_select", "rww",
          ["3 pool:u top:u pos0:u width:u stride:u"], .groups, lanes: 512,
          tgmem: (256 + 1024 + 8) * 4),
        s(.q4Bits, "q4_bits", "rrb", ["3 stride:u words:u pool:u"],
          .groups, lanes: 256),
        s(.q4GateShared, "q4_gate_shared", "wrr", ["3 n:u total:u"]),
        s(.moeRoute, "moe_route", "rww",
          ["3 gate:q up:q down:q gateStride:q upStride:q downStride:q "
           + "experts:u used:u K:u F:u tyG:u blkG:u tyU:u blkU:u tyD:u "
           + "blkD:u"], .groups, lanes: 256, tgmem: MetalEnc.topBytes),
        s(.moeSum, "moe_sum", "rrb", ["3 n:u used:u"]),
        s(.moePicks, "moe_picks", "rww", ["3 experts:u used:u rows:u"],
          .groups, lanes: 256, tgmem: MetalEnc.topBytes),
        s(.moeTiles, "moe_tiles", "rrwwwww",
          ["7 rows:u used:u experts:u rowsUp:u rowsDown:u"], .groups,
          lanes: 256),
        s(.moeGatherRows, "moe_gather_rows", "rrw", ["3 width:u rows:u"]),
        s(.moeScatterAdd, "moe_scatter_add", "rrrb", ["4 width:u rows:u"]),
        s(.moePairSum, "moe_pair_sum", "rrrb", ["4 n:u used:u total:u"]),
        s(.q4Copy, "q4_copy", "rw", ["2 n:u"]),
        s(.q4MulSigmoid, "q4_mul_sigmoid", "br", ["2 n:u"]),
        s(.q4Dconv, "q4_dconv", "rrRw",
          ["4 woff:q n:u group:u taps:u side:u block:u dstride:u total:u"]),
        s(.argmaxRows, "argmax_rows", "rw", ["2 n:u"], .groups, lanes: 256),
        s(.softcap, "softcap", "b", ["1 n:u", "2 cap:f"]),
        s(.rmsnorm, "rmsnorm", "rRw", ["3 woff:q n:u eps:f"], .groups,
          lanes: 256, tgmem: 128, wide: "n"),
        s(.rmsnormBF16, "rmsnorm_bf16", "rRw", ["3 woff:q n:u eps:f"],
          .groups, lanes: 256, tgmem: 128, wide: "n"),
        s(.assistTopClusters, "assist_top_clusters", "rw", ["2 n:u k:u"],
          .groups, lanes: 256),
        s(.assistClusterArgmax, "assist_cluster_argmax", "RrRrw",
          ["5 woff:q ooff:q dim:u per:u clusters:u rowBytes:u"], .groups,
          lanes: 256),
        s(.inkUnit, "ink_unit", "rwR", ["3 width:u weighted:u eps:f"],
          .groups),
        s(.inkMix, "ink_mix", "rbRwRRR", ["7 " + mix], .groups),
        s(.inkDots, "ink_dots", "rRw", ["3 " + mix], .groups),
        s(.inkBlend, "ink_blend", "rrw", ["3 " + mix], .fitted),
        s(.inkCtrlDown, "ink_ctrl_down", "rrRw",
          ["4 width:u rank:u eps:f"], .groups),
        s(.inkCtrlMix, "ink_ctrl_mix", "rrRRrw", ["6 width:u rank:u"],
          .fitted),
        s(.inkConv, "ink_conv", "rRbrw",
          ["5 width:u taps:u tapped:u heads:u rows:u scale:f"], .fitted),
        s(.inkPast, "ink_past", "rb", ["2 width:u taps:u rows:u"], .fitted),
        s(.inkClip, "ink_clip", "rRwrRw", ["6 " + clip], .fitted),
        s(.inkStore, "ink_store", "rrww", ["4 " + store], .fitted),
        s(.inkStoreH, "ink_store_h", "rrww", ["4 " + store], .fitted),
        s(.inkCopy, "ink_copy", "rw", ["2 n:u"], .fitted),
        s(.inkScores, "ink_scores", "rrrRrw", ["6 " + read], .fitted),
        s(.inkScoresH, "ink_scores_h", "rrrRrw", ["6 " + read], .fitted),
        s(.inkSoft, "ink_soft", "b", ["1 " + read], .groups),
        s(.inkAttend, "ink_attend", "rrrw", ["4 " + read], .groups),
        s(.inkAttendH, "ink_attend_h", "rrrw", ["4 " + read], .groups),
        s(.inkAdd, "ink_add", "rrw", ["3 n:u"], .fitted),
        s(.inkTop, "ink_top", "rRRRww",
          ["6 experts:u used:u biased:u scaled:u"], .fitted),
        s(.inkRows, "ink_rows", "Rrwr", ["4 " + expert], .fitted),
        s(.inkRowLanes, "ink_row_lanes", "Rrwr", ["4 " + expert], .groups),
        s(.inkDense, "ink_dense", "Rrw", ["3 off:q width:u rows:u bf16:u"],
          .groups),
        s(.inkSitu, "ink_situ", "rrwr",
          ["4 width:u used:u sorted:u beta:f linear:f"], .fitted),
        s(.inkSum, "ink_sum", "rrwr",
          ["4 width:u used:u sorted:u scale:f eps:f"], .fitted),
        s(.inkHeads, "ink_heads", "rw", ["2 " + heads], .fitted),
        s(.inkNear, "ink_near", "rw", ["2 " + near], .fitted),
        s(.inkNearH, "ink_near_h", "rw", ["2 " + near], .fitted),
        s(.inkSoftRows, "ink_soft_rows", "brRrw", ["5 " + softRows],
          .groups),
        s(.inkWindow, "ink_window", "rw", ["2 " + window], .fitted),
        s(.inkWindowH, "ink_window_h", "rw", ["2 " + window], .fitted),
        s(.inkGate, "ink_gate", "rrwr", ["4 " + heads], .fitted),
        s(.inkGather, "ink_gather", "rrw", ["3 width:u used:u"], .fitted),
        s(.inkChosen, "ink_chosen", "Rrw", ["3 off:q words:u"], .fitted),
        s(.inkKeep, "ink_keep", "bbb", ["3 " + keep], .fitted),
        s(.inkKeepH, "ink_keep_h", "bbb", ["3 " + keep], .fitted),
        s(.inkGrow, "ink_grow", "rrww", ["4 " + grow], .fitted),
        s(.inkGrowH, "ink_grow_h", "rrww", ["4 " + grow], .fitted),
        s(.inkFuse, "ink_fuse", "rw",
          ["2 width:u stride:u w0:f w1:f w2:f w3:f"], .fitted),
        s(.inkRope, "ink_rope", "b",
          ["1 headDim:u heads:u pairs:u pos:u base:f"], .fitted),
        s(.inkDstore, "ink_dstore", "rrww", ["4 width:u ring:u pos:u"],
          .fitted),
        s(.inkDscores, "ink_dscores", "rrrw",
          ["4 " + drafted + "total:u rows:u ring:u scale:f"], .fitted),
        s(.inkDsoft, "ink_dsoft", "b", ["1 count:u"], .groups),
        s(.inkDattend, "ink_dattend", "rrrw",
          ["4 " + drafted + "chunk:u total:u rows:u ring:u"], .groups),
        s(.inkDsum, "ink_dsum", "rw",
          ["2 headDim:u heads:u per:u chunks:u"], .fitted),
        s(.inkDsilu, "ink_dsilu", "rrw", ["3 n:u"], .fitted),
        s(.inkMjoin, "ink_mjoin", "rRrrrw",
          ["6 off:q rank:u width:u step:u rowBytes:u"], .fitted),
        s(.inkMstate, "ink_mstate", "rRbw", ["4 rank:u"], .fitted),
        s(.inkMlogits, "ink_mlogits", "rrRw", ["4 vocab:u from:u"],
          .fitted),
        s(.inkMsure, "ink_msure", "rrw", ["3 vocab:u step:u cap:f"],
          .groups),
        s(.gemmaVitRope, "gemma_vit_rope", "brr",
          ["3 rowStride:u off:u headDim:u nHead:u N:u"]),
        s(.gemmaVitAttn, "gemma_vit_attn", "rrrrw", ["5 n:u hd:u nHead:u"],
          .groups, lanes: 32),
        s(.gemmaAudioAttn, "gemma_audio_attn", "rrrrw",
          ["5 n:u e:u heads:u hd:u chunk:u ctx:u past:u cap:f"]),
        s(.geluTanh, "gelu_tanh", "b", ["1 n:u"]),
        s(.siluInplace, "silu_inplace", "b", ["1 n:u"]),
        s(.fmaInplace, "fma_inplace", "br", ["2 n:u s:f"]),
        s(.gluRows, "glu_rows", "rw", ["2 n:u e:u"]),
        s(.depthwiseCausal, "depthwise_causal", "rrw", ["3 n:u e:u k:u"]),
        s(.scaleHeadDims, "scale_head_dims", "br", ["2 n:u e:u hd:u"]),
        s(.f16wGemm, "f16w_gemm_mm", "rrw", ["3 K:u M:u", "4 N:u"], .groups,
          lanes: 128, tgmem: 8192),
        s(.vitLayernorm, "vit_layernorm", "rrrw", ["4 n:u eps:f"], .groups,
          lanes: 256, tgmem: 256),
        s(.addBiasRows, "add_bias_rows", "br", ["2 m:u", "3 total:u"]),
        s(.geluErf, "gelu_erf", "b", ["1 n:u"]),
        s(.vitRope, "vit_rope", "brr",
          ["3 rowStride:u off:u headDim:u nHead:u N:u"]),
        s(.vitRopeAdjacent, "vit_rope_adjacent_qkv", "rrrrrrrrw",
          ["9 e:u headDim:u nHead:u N:u"]),
        s(.vitAttn, "vit_attn", "rw", ["2 n:u e:u hd:u nHead:u scale:f"],
          .groups, lanes: 512),
        s(.vitAddScaledRows, "vit_add_scaled_rows", "brrr",
          ["4 m:u total:u"]),
        s(.l2normRows, "l2norm_rows", "b", ["1 " + row], .groups,
          lanes: 128, tgmem: 128, wide: "d"),
        s(.kvAppend, "kv_append", "rrww", ["4 kvDim:u pos:u"]),
        s(.kvAppendBatch, "kv_append_batch", "rrrr",
          ["4 kvDim:u basePos:u P:u N:u"]),
        s(.kvShiftGather, "kv_shift_gather", "rrww", ["4 " + shift]),
        s(.kvShiftScatter, "kv_shift_scatter", "rrrr", ["4 " + shift]),
        s(.srqInplace, "srq_inplace", "b", ["1 " + clamp]),
        s(.srqTo, "srq_to", "rw", ["2 " + clamp]),
        s(.q4PleHist, "q4_ple_hist", "rrw", ["3 wide:u cols:u m:u"]),
        s(.ropeNorm, "rope_norm", "b",
          ["1 headDim:u nHead:u nRot:u base:f basePos:u N:u"]),
        s(.vitCells, "vit_cells", "rrw", ["3 e:u per:u side:u total:u"]),
    ]

    private static func binds(_ text: String) -> [KernelBind] {
        var out: [KernelBind] = []
        for (index, ch) in text.enumerated() where ch != "_" {
            var touch = Touch.read
            if ch == "w" {
                touch = .write
            } else if ch == "b" {
                touch = .both
            }
            out.append(KernelBind(index: index, touch: touch,
                                  weight: ch == "R"))
        }
        return out
    }

    static func bytes(_ type: ArgType) -> Int { type == .u64 ? 8 : 4 }

    static func bits(_ value: Float) -> Int { Int(value.bitPattern) }

    static func put(_ value: Int, _ field: KernelField,
                    _ mem: UnsafeMutableRawBufferPointer) {
        if field.type == .u64 {
            mem.storeBytes(of: UInt64(value), toByteOffset: field.offset,
                           as: UInt64.self)
        } else {
            mem.storeBytes(of: UInt32(truncatingIfNeeded: value),
                           toByteOffset: field.offset, as: UInt32.self)
        }
    }

    private static func args(_ text: String) -> KernelArgs {
        let parts = text.split(separator: " ")
        var fields: [KernelField] = []
        var at = 0
        var widest = 4
        for part in parts.dropFirst() {
            let pair = part.split(separator: ":")
            var type = ArgType.u32
            if pair[1] == "q" {
                type = .u64
            } else if pair[1] == "f" {
                type = .f32
            }
            let size = bytes(type)
            at = (at + size - 1) / size * size
            fields.append(KernelField(name: String(pair[0]), type: type,
                                      offset: at))
            at += size
            widest = max(widest, size)
        }
        return KernelArgs(index: Int(parts[0])!, fields: fields,
                          stride: (at + widest - 1) / widest * widest)
    }
}
