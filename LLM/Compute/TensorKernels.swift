import Foundation
import Metal

enum TensorKernels {

    static let rows = 64
    static let columns = 128
    static let narrow = 32
    static let narrowed = "_narrow"
    static let grouped = "_gemm_tensor_id"
    static let depth = 32
    static let simdgroups = 4

    static let types: [GGUFType] = [.ptq1_0, .q4_0, .q2_0, .q8_0, .nvfp4]
    static let kquantTypes: [GGUFType] = [.q4k, .q5k, .q6k, .iq4_xs]

    static var threadgroupBytes: Int {
        rows * depth * MemoryLayout<Float16>.stride
    }

    static func name(_ t: GGUFType) -> String? {
        (types + kquantTypes).contains(t)
            ? MetalEnc.kernelPrefix[t].map { p in p + "_gemm_tensor" } : nil
    }

    static func dense(_ t: GGUFType) -> String? {
        t == .f32 ? "f32_gemm_tensor" : t == .f16 ? "f16_gemm_tensor" : nil
    }

    static func wanted(_ device: MTLDevice) -> Bool {
        var out = false
        if #available(macOS 26.0, iOS 26.0, *) {
            out = Flags.on("tensor") && device.supportsFamily(.apple10)
        }
        return out
    }

    @available(macOS 26.0, iOS 26.0, *)
    static func library(_ device: MTLDevice, _ bundle: Bundle) -> MTLLibrary? {
        var out: MTLLibrary? = nil
        if let url = bundle.url(forResource: "tensor",
                                withExtension: "metallib") {
            do {
                out = try device.makeLibrary(URL: url)
            } catch {
                Diag.shared.report("[metal] tensor.metallib does not load: "
                    + "\(error)")
            }
        } else {
            Diag.shared.report("[metal] no tensor.metallib in the bundle, "
                + "so no tensor kernels")
        }
        return out
    }

    static func build(_ device: MTLDevice, wanted: Bool, bundle: Bundle)
        -> [String: MTLComputePipelineState] {
        var out: [String: MTLComputePipelineState] = [:]
        let began = Date()
        if #available(macOS 26.0, iOS 26.0, *), wanted,
           let lib = library(device, bundle) {
            let functions = lib.functionNames.compactMap { name in
                lib.makeFunction(name: name)
            }
            do {
                let made = try MetalContext.pipelines(device, functions)
                for (function, pipe) in zip(functions, made) {
                    out[function.name] = pipe
                }
                Diag.shared.report(.perf, String(
                    format: "[metal] %d tensor kernels in %.2fs", out.count,
                    Date().timeIntervalSince(began)))
            } catch {
                Diag.shared.report("[metal] no tensor kernels: \(error)")
            }
        }
        return out
    }
}
