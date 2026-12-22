import Testing
@testable import LLM

struct ModelTraitsTests {

    @Test func aModelIsFoundByItsNameAndByTheNameOfItsFile() {
        #expect(ModelTraits.of("Ternary-Bonsai-2-2B").brief)
        #expect(!ModelTraits.of("Ternary-Bonsai-2-2B").judges)
        let file = "/a/b/"
            + (ModelCatalog.ggufFiles["Ternary-Bonsai-2-2B"] ?? "none")
        #expect(ModelTraits.of(file: file).brief)
        #expect(!ModelTraits.of(file: "/a/b/none.gguf").brief)
    }

    @Test func aModelWithNoRowGetsTheDefaultsAndIsItsOwnFamily() {
        let facts = ModelTraits.of("no-such-model")
        #expect(facts.family == "no-such-model")
        #expect(facts.shift == .off && facts.judges && !facts.brief)
        #expect(facts.overthink == 1)
        #expect(facts.recall(thinking: false) == .lines)
        #expect(facts.recall(thinking: true) == .lines)
    }

    @Test func theRecipeOfAModelNamesTheRecallOfEachMode() {
        let small = ModelTraits.of("Ternary-Bonsai-2-2B")
        #expect(small.recall(thinking: false) == .lines)
        #expect(small.recall(thinking: true) == .picks)
        #expect(ModelTraits.of("gemma-4-12B-MTP").recipe
                == ModelTraits.of("gemma-4-12B").recipe)
        #expect(ModelTraits.of("Qwen4-35B-A3B").recall(thinking: true)
                == .notes)
    }

    @MainActor @Test func theBonsai2BTellsOneLineOfTheUserAndNoAnswer() {
        let lean = ModelTraits.told("Ternary-Bonsai-2-2B")
        #expect(lean == ModelTraits.Told(lines: 1, answers: 0, past: true,
                                         asks: false))
        let wide = ModelTraits.Told(lines: 7, answers: 2, past: false,
                                    asks: true)
        #expect(ModelTraits.told("Ternary-Bonsai-2-4B") == wide)
        #expect(ModelTraits.told("no-such-model") == wide)
        #expect(wide.lines == Memories.nearLimit + Memories.kinLimit + 1)
    }

    @Test func eachModelOfTheListHasASourceAndEachSourceARow() {
        #expect(Set(ModelTraits.names) == Set(ModelCatalog.sources.keys))
        #expect(ModelTraits.names.count == Set(ModelTraits.names).count)
    }

    @Test func theHybridsButTheQwen35Of2BShiftAFullContext() {
        for name in ["Qwen3.5-4B", "Qwen3.5-9B",
                     "Ternary-Bonsai-2-4B", "Ternary-Bonsai-2-9B",
                     "Ternary-Bonsai-2-27B", "Ternary-Bonsai-2.5-27B"] {
            #expect(ModelTraits.shift(name) == .soft, "\(name)")
        }
        #expect(ModelTraits.of("Ternary-Bonsai-2-2B").slides)
        for name in ["Qwen3.5-2B", "gemma-4-E2B", "Ternary-Bonsai-2-2B",
                     "gemma-4-E4B", "gemma-4-12B", "Qwen3.8-27B-IQ1_S",
                     "Ternary-Bonsai-1.7B", "Ternary-Bonsai-27B",
                     ModelTraits.inkling] {
            #expect(ModelTraits.shift(name) == .off, "\(name)")
        }
    }

    @Test func aBuildOfAnotherModelBelongsToTheFamilyOfIt() {
        #expect(ModelTraits.of("gemma-4-12B-MTP").family == "gemma-4-12B")
        #expect(ModelTraits.of("gemma-4-12B-MTP").headOf == "gemma-4-12B")
        #expect(ModelTraits.of("Qwen4-35B-A3B-Q8").headOf == nil)
        #expect(ModelTraits.of("other-MTP").headOf == nil)
        #expect(ModelTraits.of("Qwen3.8-27B-IQ1_S").family
                == ModelTraits.of("Qwen3.8-27B-Q4_K_S").family)
    }
}
