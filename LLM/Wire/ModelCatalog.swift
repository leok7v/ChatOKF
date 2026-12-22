import Foundation

public enum ModelCatalog {
    public struct Source: Sendable {
        public let repo: String
        public let revision: String
        public let bytes: Int64
        public let files: [String]?

        package init(repo: String, revision: String, bytes: Int64,
                    files: [String]? = nil) {
            self.repo = repo
            self.revision = revision
            self.bytes = bytes
            self.files = files
        }
    }

    package static let sources: [String: Source] = [
        "Qwen3.5-2B": Source(
            repo: "leok7v/Qwen3.5-2B",
            revision: "2e65cddd43931c2be3a4e18a28ae8389cd8b4e62",
            bytes: 1_916_698_624,
            files: ["Qwen3.5-2B-IQ4_NL.ggxf"]),
        "Qwen3.5-4B": Source(
            repo: "leok7v/Qwen3.5-4B",
            revision: "0aa2a28b493ae1c4c480b930699661f65d9d5061",
            bytes: 3_663_088_256,
            files: ["Qwen3.5-4B-UD-Q4_K_XL.ggxf"]),
        "Qwen3.5-9B": Source(
            repo: "leok7v/Qwen3.5-9B",
            revision: "efa929be9c80e2e5148b88d6df0c479b7fe121e8",
            bytes: 7_053_200_960,
            files: ["Qwen3.5-9B-UD-Q4_K_XL.ggxf"]),
        "Qwen3.8-27B-IQ1_S": Source(
            repo: "leok7v/Qwen3.8-27B",
            revision: "455d15270199764b3e6bb27bde0a9306cfd76f5c",
            bytes: 7_385_847_936,
            files: ["Qwen3.8-27B-IQ1_S.ggxf"]),
        "Qwen3.8-27B-IQ2_XXS": Source(
            repo: "leok7v/Qwen3.8-27B",
            revision: "455d15270199764b3e6bb27bde0a9306cfd76f5c",
            bytes: 8_459_696_256,
            files: ["Qwen3.8-27B-IQ2_XXS.ggxf"]),
        "Qwen3.8-27B-IQ3_XXS": Source(
            repo: "leok7v/Qwen3.8-27B",
            revision: "455d15270199764b3e6bb27bde0a9306cfd76f5c",
            bytes: 11_862_468_736,
            files: ["Qwen3.8-27B-IQ3_XXS.ggxf"]),
        "Qwen3.8-27B-IQ4_XS": Source(
            repo: "leok7v/Qwen3.8-27B",
            revision: "455d15270199764b3e6bb27bde0a9306cfd76f5c",
            bytes: 15_180_454_016,
            files: ["Qwen3.8-27B-IQ4_XS.ggxf"]),
        "Qwen3.8-27B-Q4_K_S": Source(
            repo: "leok7v/Qwen3.8-27B",
            revision: "455d15270199764b3e6bb27bde0a9306cfd76f5c",
            bytes: 16_285_821_056,
            files: ["Qwen3.8-27B-Q4_K_S.ggxf"]),
        "Ternary-Bonsai-27B": Source(
            repo: "leok7v/Ternary-Bonsai-27B-gguf",
            revision: "369aa33df3d8a8255a35a160305b6632eeb3f1a1",
            bytes: 7_794_369_344,
            files: ["Ternary-Bonsai-27B-Q2_0.ggxf"]),
        "Ternary-Bonsai-1.7B": Source(
            repo: "leok7v/Ternary-Bonsai-1.7B-gguf",
            revision: "0fb751628b00550b9656984c5870e4cfdea392a7",
            bytes: 463_292_000,
            files: ["Ternary-Bonsai-1.7B-Q2_0.ggxf"]),
        "Ternary-Bonsai-2-2B": Source(
            repo: "leok7v/Ternary-Bonsai-2-2B-gguf",
            revision: "d41a89acfcc65a667c4a19224cf23bc3244047c0",
            bytes: 797_229_056,
            files: ["Ternary-Bonsai-2-2B-PTQ1_0.ggxf"]),
        "Ternary-Bonsai-2-4B": Source(
            repo: "leok7v/Ternary-Bonsai-2-4B-gguf",
            revision: "32def764e8586332b1d01d4661da67324184c5cd",
            bytes: 1_448_411_136,
            files: ["Ternary-Bonsai-2-4B-PTQ1_0-MTP.ggxf"]),
        "Ternary-Bonsai-2-9B": Source(
            repo: "leok7v/Ternary-Bonsai-2-9B-gguf",
            revision: "37eb73f3c9baecf177cbec79b2f1c95723bbd7ea",
            bytes: 2_885_484_544,
            files: ["Ternary-Bonsai-2-9B-PTQ1_0-MTP.ggxf"]),
        "Ternary-Bonsai-2-27B": Source(
            repo: "leok7v/Ternary-Bonsai-2-27B-gguf",
            revision: "6dd1d6eda9b11954e68721efc0780fb60b054409",
            bytes: 8_263_434_240,
            files: ["Ternary-Bonsai-2-27B-Q2_0.ggxf"]),
        "Ternary-Bonsai-2.5-27B": Source(
            repo: "leok7v/Ternary-Bonsai-2.5-27B-gguf",
            revision: "c19b64e69ee14554550d559a22e6bf9aaafa7d7e",
            bytes: 6_870_335_488,
            files: ["Ternary-Bonsai-2.5-27B-PTQ1_0-MTP.ggxf"]),
        "Inkling-2-Mini": Source(
            repo: "leok7v/Inkling-2-Mini",
            revision: "21409272353b247877f295e5f0ae8c114a168a41",
            bytes: 17_651_384_320,
            files: ["Inkling-2-Mini-UD-Q4_K_M-MTP.ggxf"]),
        "Qwen4-35B-A3B": Source(
            repo: "leok7v/Qwen4-35B-A3B",
            revision: "363991a8b711763822bee6468353eb746fa2749c",
            bytes: 36_514_889_728,
            files: ["Qwen4-35B-A3B-UD-Q4_K_M-ALL.ggxf"]),
        "gemma-4-E2B": Source(
            repo: "leok7v/gemma-4-e2b-it-qat",
            revision: "a98d8daed9141ec98f68f54fafa7a08efa8ca580",
            bytes: 2_665_414_656,
            files: ["gemma-4-e2b-it-qat.ggxf"]),
        "gemma-4-E4B": Source(
            repo: "leok7v/gemma-4-e4b-it-qat",
            revision: "712cfb35aad315ed3f8fc3f92c0c04b83ee2023f",
            bytes: 3_794_550_784,
            files: ["gemma-4-e4b-it-qat.ggxf"]),
        "gemma-4-12B": Source(
            repo: "leok7v/gemma-4-12b-it-qat",
            revision: "5e2780b22b34c107f97f7437042b893f41549067",
            bytes: 7_060_897_792,
            files: ["gemma-4-12b-it-qat-mtp.ggxf"]),
        "Qwen4-35B-A3B-Q8": Source(
            repo: "leok7v/Qwen4-35B-A3B",
            revision: "dd6ec8e4ec5b3d940383295686f922789b4490f8",
            bytes: 61_323_542_528,
            files: ["Qwen4-35B-A3B-Q8_0-ALL.ggxf"]),
        "gemma-4-26B-A4B": Source(
            repo: "leok7v/gemma-4-26b-a4b-it-qat",
            revision: "b3b8446aaa27da6e753cbb0011277f97ed8e8088",
            bytes: 15_829_827_584,
            files: ["gemma-4-26b-a4b-it-qat-mtp.ggxf"]),
        "gemma-4-31B": Source(
            repo: "leok7v/gemma-4-31b-it-qat",
            revision: "d6b5ce09fd6c947833cdbf1b20490286291250f7",
            bytes: 19_073_630_208,
            files: ["gemma-4-31b-it-qat-mtp.ggxf"]),
        "Muse-Glimmer-1.5-30B": Source(
            repo: "leok7v/Muse-Glimmer-1.5-30B",
            revision: "08139dbc731215c5015e4166d5fc56dd5791aa44",
            bytes: 19_231_358_976,
            files: ["Muse-Glimmer-1.5-30B-UD-Q4_K_XL-ALL.ggxf"]),
        "gemma-4-E2B-MTP": Source(
            repo: "leok7v/gemma-4-e2b-it-qat",
            revision: "9572f8df2aa70e2ca5a10faa680bfe1e52563328",
            bytes: 3_097_968_640,
            files: ["gemma-4-e2b-it-qat-mtp.ggxf"]),
        "gemma-4-E4B-MTP": Source(
            repo: "leok7v/gemma-4-e4b-it-qat",
            revision: "8b44354d1de72eff09f443ae1255bf326d30bb1f",
            bytes: 4_698_226_688,
            files: ["gemma-4-e4b-it-qat-mtp.ggxf"]),
        "gemma-4-12B-MTP": Source(
            repo: "leok7v/gemma-4-12b-it-qat",
            revision: "5e2780b22b34c107f97f7437042b893f41549067",
            bytes: 7_060_897_792,
            files: ["gemma-4-12b-it-qat-mtp.ggxf"]),
    ]

    package struct Earlier: Sendable {
        package let revision: String
        package let file: String
    }

    package static let earlier: [String: [Earlier]] = [
        "Ternary-Bonsai-2-2B": [Earlier(
            revision: "b8c9e0a0b668fbea4d687cd60a1c1cf145650566",
            file: "Ternary-Bonsai-2-2B-Q2_0.ggxf")],
        "Ternary-Bonsai-2-4B": [Earlier(
            revision: "24d6972c7dfe646dd3bae662e5c39b272ec16d71",
            file: "Ternary-Bonsai-2-4B-Q2_0.ggxf")],
        "Ternary-Bonsai-2-9B": [Earlier(
            revision: "f04260b62dc4ec34cd79504aae7b2f46cdacea29",
            file: "Ternary-Bonsai-2-9B-Q2_0.ggxf")],
        "Inkling-2-Mini": [Earlier(
            revision: "8078d149286eec7193795413b9e0643da6d11fa1",
            file: "Inkling-2-Mini-UD-Q4_K_M.gguf")],
        "gemma-4-12B": [Earlier(
            revision: "5e2780b22b34c107f97f7437042b893f41549067",
            file: "gemma-4-12b-it-qat.ggxf")],
    ]

    public static func source(_ name: String) -> Source? {
        sources[name]
    }

    package static let ggufFiles: [String: String] =
        sources.compactMapValues { src in src.files?.first }

    public static func ggufPath(_ name: String, in dest: URL) -> String? {
        var result: String? = nil
        if let pinned = ggufFiles[name], let set = localSet(name, in: dest) {
            let old = earlier[name]?.first { e in
                e.revision == set.lastPathComponent
            }
            let new = set.appendingPathComponent(pinned).path
            let landed = set.lastPathComponent == source(name)?.revision
                && FileManager.default.fileExists(atPath: new)
            dropStale(name, in: dest)
            result = landed ? new
                : set.appendingPathComponent(old?.file ?? pinned).path
        }
        return result
    }

    package static func dropStale(_ name: String, in dest: URL) {
        let fm = FileManager.default
        if let set = localSet(name, in: dest), let src = source(name) {
            let home = dest.appendingPathComponent(name, isDirectory: true)
            let kept = [set.lastPathComponent, src.revision]
            let kids = (try? fm.contentsOfDirectory(
                at: home, includingPropertiesForKeys: nil)) ?? []
            for kid in kids where !kept.contains(kid.lastPathComponent) {
                try? fm.removeItem(at: kid)
            }
        }
    }

    // The pin IS the sha, so the app names the set dir offline with no
    // round-trip.
    public static func localSet(_ name: String, in dest: URL) -> URL? {
        var result: URL? = nil
        if let src = source(name) {
            let home = dest.appendingPathComponent(name, isDirectory: true)
            let pinned = home.appendingPathComponent(src.revision,
                                                     isDirectory: true)
            let held = (earlier[name] ?? []).map { e in
                home.appendingPathComponent(e.revision, isDirectory: true)
            }
            result = ([pinned] + held).first(where: isComplete) ?? pinned
        }
        return result
    }

    // Present ONLY with HubFetch's .complete sentinel: a half-download would
    // send Engine.loadEssential down a wrong file-presence branch.
    public static func isComplete(_ setDir: URL) -> Bool {
        FileManager.default.fileExists(
            atPath: setDir.appendingPathComponent(HubFetch.sentinel).path)
    }
}
