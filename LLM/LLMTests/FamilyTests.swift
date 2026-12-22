import Foundation
import Metal
import Testing
@testable import LLM

@Suite(.serialized)
struct FamilyTests {

    private static func planted(_ architecture: String?) throws -> String {
        let path = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString + ".gguf").path
        let w = try GGUFWriter(path: path, alignment: 32)
        if let architecture {
            w.meta("general.architecture", .string(architecture))
        }
        w.meta("general.name", .string("planted"))
        w.declare("token_embd.weight", dims: [4, 1], type: .f32)
        w.finishHeader()
        try [Float](repeating: 0, count: 4).withUnsafeBytes { raw in
            try w.append(raw, expecting: "token_embd.weight")
        }
        try w.close()
        return path
    }

    private static func fault(_ architecture: String?) throws -> String {
        let path = try planted(architecture)
        defer { unlink(path) }
        var text = ""
        do {
            _ = try Family.load(path)
        } catch {
            text = "\(error)"
        }
        let file = URL(fileURLWithPath: path).lastPathComponent
        #expect(text.contains(file), "no file name in: \(text)")
        return text
    }

    @Test func aFileOfAnUnknownArchitectureFailsItsLoadWithTheName() throws {
        #expect(try FamilyTests.fault("mamba").contains("mamba"))
        #expect(try FamilyTests.fault(nil).contains("general.architecture"))
    }

    @Test func eachArchitectureOfTheCatalogHasARow() {
        #expect(Set(Family.loads.keys) == [
            "gemma4", "inkling2_loop", "qwen4exp", "qwen35", "qwen3",
            "muse-glimmer",
        ])
    }

    static let models = ["Ternary-Bonsai-2-4B", "gemma-4-E4B", "gemma-4-12B",
                         "gemma-4-26B-A4B", "Inkling-2-Mini",
                         "Qwen4-35B-A3B"]
        .compactMap { name in TestWeights.find(name) }
        + [museGgufPath].compactMap { path in path }

    @Test(arguments: FamilyTests.models)
    func theDraftsOfAMindAreTheMostTokensOfOneCycle(path: String) throws {
        let mind = try Family.load(path)
        let name = URL(fileURLWithPath: path).lastPathComponent
        let said = "\(name): \(mind.drafts) drafts, headed \(mind.headed)"
        print("MIND \(said)")
        switch mind.backend.engine {
        case let e as Gemma4MetalEngine:
            let head = e.hasAssist && e.specN > 1
            #expect(mind.headed == head, "\(said)")
            #expect(mind.drafts == (head ? e.specN - 1 : 0), "\(said)")
        case let e as QwenMetalEngine:
            #expect(mind.headed == e.mtpReady, "\(said)")
            #expect(mind.drafts == QwenMetalChat.lookup.longest, "\(said)")
        case let e as Qwen4MetalEngine:
            #expect(mind.headed == e.headed && mind.drafts == 4, "\(said)")
        case let e as InklingMetal:
            let loaded = e.spool.look.lookup != nil
            #expect(mind.headed == (e.head != nil), "\(said)")
            #expect(mind.drafts == (loaded ? InklingChat.drafts : 0),
                    "\(said)")
        case is MuseMetalEngine:
            #expect(!mind.headed && mind.drafts == 0, "\(said)")
        default:
            Issue.record("an engine with no case")
        }
    }
}
