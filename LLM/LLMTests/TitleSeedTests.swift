import Foundation
import Testing
@testable import LLM

// What a title turn appends to the generation prompt, per template. No weights
// and no engine here.
struct TitleSeedTests {
    private static func fixture(_ name: String) throws -> String {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures/" + name)
        return try String(contentsOf: url, encoding: .utf8)
    }

    // The generation prompt as ChatSession sees it: render the same turn with
    // and without it and take the suffix.
    private static func genSuffix(_ template: String) throws -> String {
        let msgs = [AgentMessage(role: "user", content: "x")]
        let closed = try renderPrompt(
            template: template, messages: msgs, tools: [],
            addGenerationPrompt: false, enableThinking: true, bosToken: "")
        let full = try renderPrompt(
            template: template, messages: msgs, tools: [],
            addGenerationPrompt: true, enableThinking: true, bosToken: "")
        return full.hasPrefix(closed)
            ? String(full.dropFirst(closed.count)) : ""
    }

    @Test func gemmaGetsOnlyTheTextBlock() throws {
        let template = try TitleSeedTests.fixture("gemma4-chat-template.jinja")
        let wire = ChatWire.derive(template)
        let gen = try TitleSeedTests.genSuffix(template)
        #expect(!wire.opensReasoning(gen), "gen: \(gen.debugDescription)")
        #expect(!wire.closesReasoning(gen), "gen: \(gen.debugDescription)")
        #expect(ChatSession.titleSeed(gen, wire) == ChatSession.metaBlock)
    }

    // Qwen3.5 OPENS the marker and leaves it open, so the seed closes it and
    // must not open a second one. This is the branch that shipped unproven.
    @Test func qwenGetsOnlyTheClosingMarker() throws {
        let template = try TitleSeedTests.fixture("qwen35-chat-template.jinja")
        let wire = ChatWire.derive(template)
        let gen = try TitleSeedTests.genSuffix(template)
        #expect(wire.opensReasoning(gen), "gen: \(gen.debugDescription)")
        #expect(!wire.closesReasoning(gen), "gen: \(gen.debugDescription)")
        #expect(ChatSession.titleSeed(gen, wire)
                == wire.reasoningClose + ChatSession.metaBlock)
    }

    // A template that already bakes the closed block wants nothing, and would
    // be corrupted by a second one.
    @Test func anAlreadyClosedPromptIsLeftAlone() throws {
        let template = try TitleSeedTests.fixture("qwen35-chat-template.jinja")
        let wire = ChatWire.derive(template)
        let baked = wire.reasoningOpen + wire.reasoningClose
        #expect(ChatSession.titleSeed(baked, wire) == ChatSession.metaBlock)
    }

    // The seed is idempotent: applying it and asking again yields nothing.
    // A turn that seeded twice would lay two blocks into the KV.
    @Test func seedingTwiceClosesNothingTwice() throws {
        let template = try TitleSeedTests.fixture("qwen35-chat-template.jinja")
        let wire = ChatWire.derive(template)
        let gen = try TitleSeedTests.genSuffix(template)
        let once = gen + ChatSession.titleSeed(gen, wire)
        #expect(ChatSession.titleSeed(once, wire) == ChatSession.metaBlock)
    }

    static let toolCallRaw = "<tool_call>\n<function=calculator>\n"
        + "<parameter=expression>\n1.10 - 1.00\n</parameter>\n</function>\n"
        + "</tool_call>"

    @Test func aToolCallNeverBecomesATitle() {
        #expect(ChatSession.cleanTitle(TitleSeedTests.toolCallRaw) == "")
    }

    @Test func aToolCallNeverBecomesAFollowup() {
        #expect(ChatSession.cleanFollowup(TitleSeedTests.toolCallRaw) == "")
    }

    @Test func reasoningMarkersAreStripped() {
        #expect(ChatSession.cleanTitle("<think>hm</think>Bat and ball")
                == "hmBat and ball")
        #expect(ChatSession.cleanTitle("<|im_end|>") == "")
    }

    @Test func aTitleWithoutLettersIsRejected() {
        #expect(ChatSession.cleanTitle("1.10 - 1.00") == "")
        #expect(ChatSession.cleanTitle("42") == "")
    }

    @Test func ordinaryTitlesSurvive() {
        #expect(ChatSession.cleanTitle("Bat and ball puzzle")
                == "Bat and ball puzzle")
        #expect(ChatSession.cleanTitle("Title: Riddle Solution")
                == "Riddle Solution")
    }

    @Test func anUnmatchedAngleIsNotATag() {
        #expect(ChatSession.withoutMarkup("5 < 6 and more") == "5 < 6 and more")
    }

    @Test func aRealFollowupSurvives() {
        let q = "How did you get 0.05 from the equation?"
        #expect(ChatSession.cleanFollowup(q) == q)
    }

    static let narratedTitle = "The\nThe user wants a short title for the "
        + "conversation.\nConstraints:\n1.  "

    static let narratedOneLine = "präzise: The user wants a short title for "
        + "the conversation, summarizing its topic."

    @Test func deliberationNeverBecomesATitle() {
        #expect(ChatSession.cleanTitle(TitleSeedTests.narratedTitle) == "")
        #expect(ChatSession.cleanTitle(TitleSeedTests.narratedOneLine) == "")
        #expect(ChatSession.cleanTitle("prä") == "")
    }

    @Test func aOneWordTitleIsRejected() {
        #expect(ChatSession.cleanTitle("Animals") == "")
        #expect(ChatSession.cleanTitle("The") == "")
    }

    @Test func realTitlesFromTheStoreSurvive() {
        for title in ["Savings Account Interest Calculation",
                      "Compound Interest Calculation",
                      "Dark Matter Dark Energy",
                      "Weather forecast Los Angeles",
                      "Bat and Ball Cost Puzzle",
                      "Harvest Report Analysis",
                      "Riddle Solution"] {
            #expect(ChatSession.cleanTitle(title) == title)
        }
    }

    @Test func topicTitleRanksByFrequencyAndReadsInOrder() {
        let texts = ["Tell me about dark matter and dark energy.",
                     "Dark matter is matter that does not emit light. "
                     + "Dark energy drives expansion."]
        #expect(TopicTitle.from(texts) == "Dark Matter Energy")
    }

    @Test func topicTitleKeepsASingleSubject() {
        #expect(TopicTitle.from(["Tell me about animals",
                                 "Animals are wonderful"]) == "Animals")
    }

    @Test func topicTitleIsEmptyWithoutSubstance() {
        #expect(TopicTitle.from([]) == "")
        #expect(TopicTitle.from(["Hi", "Hello", "How are you?"]) == "")
    }

    @Test func topicTitleDropsStopWordsAndShortTokens() {
        #expect(TopicTitle.from(["The the the savings savings"])
                == "Savings")
    }

    static let quantum = "\u{91CF}\u{5B50}\u{8BA1}\u{7B97}"

    @Test func aTitleInAScriptWithNoSpacesSurvives() {
        for title in [TitleSeedTests.quantum + "\u{5165}\u{95E8}",
                      "\u{6771}\u{4EAC}\u{65C5}\u{884C}\u{306E}\u{8A08}\u{753B}",
                      "\u{0E01}\u{0E32}\u{0E23}\u{0E40}\u{0E14}\u{0E34}\u{0E19}"
                      + "\u{0E17}\u{0E32}\u{0E07}\u{0E44}\u{0E1B}\u{0E40}"
                      + "\u{0E0A}\u{0E35}\u{0E22}\u{0E07}\u{0E43}\u{0E2B}"
                      + "\u{0E21}\u{0E48}"] {
            #expect(ChatSession.cleanTitle(title) == title)
        }
    }

    @Test func aQuestionWithTheMarkOfItsScriptSurvives() {
        let asked = "\u{6771}\u{4EAC}\u{304B}\u{3089}\u{4EAC}\u{90FD}\u{307E}"
            + "\u{3067}\u{65B0}\u{5E79}\u{7DDA}\u{3067}\u{3069}\u{306E}\u{304F}"
            + "\u{3089}\u{3044}\u{304B}\u{304B}\u{308A}\u{307E}\u{3059}\u{304B}"
            + "\u{FF1F}"
        #expect(ChatSession.cleanFollowup(asked) == asked)
        #expect(ChatSession.cleanFollowup(asked + "\u{3042}") == asked)
        let greek = "\u{041A}\u{0430}\u{043A}\u{0430}\u{044F} \u{043F}\u{043E}"
            + "\u{0433}\u{043E}\u{0434}\u{0430} \u{0432} \u{041C}\u{043E}"
            + "\u{0441}\u{043A}\u{0432}\u{0435}\u{037E}"
        #expect(ChatSession.cleanFollowup(greek) == greek)
    }

    @Test func aRepeatedQuestionWithNoSpacesIsSeenAsARepeat() {
        let first = ChatSession.bagOfWords(TitleSeedTests.quantum
            + "\u{673A}\u{662F}\u{5982}\u{4F55}\u{5DE5}\u{4F5C}\u{7684}")
        let again = ChatSession.bagOfWords(TitleSeedTests.quantum
            + "\u{673A}\u{5982}\u{4F55}\u{5DE5}\u{4F5C}")
        let share = Double(first.intersection(again).count)
            / Double(max(first.union(again).count, 1))
        #expect(share >= ChatSession.echoOverlap)
    }

    @Test func topicTitleCountsTheWordsOfAScriptWithNoSpaces() {
        let title = TopicTitle.from([
            TitleSeedTests.quantum + "\u{5165}\u{95E8}",
            TitleSeedTests.quantum + "\u{7684}\u{5E94}\u{7528}"])
        #expect(title.contains("\u{91CF}\u{5B50}"))
        #expect(!title.contains("\u{7684}"))
    }

    @Test func aMessageAboutItsWriterIsKnownInAScriptWithNoSpaces() {
        #expect(Memories.mentionsSelf(
            "\u{6211}\u{5728}\u{94F6}\u{884C}\u{5DE5}\u{4F5C}"))
        #expect(Memories.mentionsSelf("\u{79C1}\u{306F}\u{6771}\u{4EAC}\u{306B}"
            + "\u{4F4F}\u{3093}\u{3067}\u{3044}\u{307E}\u{3059}"))
        #expect(Memories.mentionsSelf("I'm moving to Boston"))
        #expect(!Memories.mentionsSelf(
            "\u{94F6}\u{884C}\u{5173}\u{95E8}\u{4E86}"))
        #expect(!Memories.mentionsSelf("the bank is closed"))
    }

    @Test func topicTitleIgnoresWordsSeenOnce() {
        #expect(TopicTitle.from(["a unique unrepeated sentence"]) == "")
    }
}
