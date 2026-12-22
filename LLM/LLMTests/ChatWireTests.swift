import XCTest
@testable import LLM

// The wire a template speaks must come OUT OF THAT TEMPLATE.
final class ChatWireTests: XCTestCase {

    private func gemmaTemplate() throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        return try String(
            contentsOf: root.appendingPathComponent(
                "fixtures/gemma4-chat-template.jinja"),
            encoding: .utf8)
    }

    // A ChatML template that renders BOTH a reasoning channel and a tool call,
    // i.e. one that actually speaks so the derivation has something to read.
    private let qwenish = "{% for m in messages %}"
        + "<|im_start|>{{ m.role }}\n"
        + "{% if m.reasoning_content %}"
        + "<think>\n{{ m.reasoning_content }}\n</think>\n\n"
        + "{% endif %}"
        + "{{ m.content }}"
        + "{% for tc in m.tool_calls %}"
        + "<tool_call>\n<function={{ tc.name }}>"
        + "</function>\n</tool_call>"
        + "{% endfor %}"
        + "<|im_end|>\n"
        + "{% endfor %}"
        + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

    // The silence case: no reasoning, no tool markup rendered anywhere.
    private let silent = "{% for m in messages %}"
        + "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        + "{% endfor %}"
        + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

    private func fixture(_ name: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
        return try String(
            contentsOf: root.appendingPathComponent(
                "fixtures/\(name)-chat-template.jinja"),
            encoding: .utf8)
    }

    func testQwen4TemplateRendersAsItsEncoderDoes() throws {
        let call = AgentToolCall(name: "clock", arguments: [
            ToolArg(name: "zone", value: "UTC")])
        let msgs = [
            AgentMessage(role: "system", content: "S"),
            AgentMessage(role: "user", content: "U"),
            AgentMessage(role: "assistant", content: " A ", reasoning: " R "),
            AgentMessage(role: "user", content: "V"),
            AgentMessage(role: "assistant", content: "", toolCalls: [call]),
            AgentMessage(role: "tool", content: "12:00", name: "clock"),
            AgentMessage(role: "assistant", content: "B")]
        let head = "<|im_start|>system\nS<|im_end|>\n"
            + "<|im_start|>user\nU<|im_end|>\n"
            + "<|im_start|>assistant\n<think>R</think>A<|im_end|>\n"
            + "<|im_start|>user\nV<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think><tool_call>\n"
            + "<function=clock>\n<parameter=zone>\nUTC\n</parameter>\n"
            + "</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>tool\n12:00\n<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>B<|im_end|>\n"
            + "<|im_start|>assistant\n<think>"
        let effort = "<|im_start|>system\nReasoning effort is set to "
        let t = try fixture("qwen4")
        let low = try renderPrompt(
            template: t, messages: msgs, tools: [],
            addGenerationPrompt: true, enableThinking: true,
            reasoningEffort: "low")
        XCTAssertEqual(low, effort + "low.<|im_end|>\n" + head)
        let off = try renderPrompt(
            template: t, messages: msgs, tools: [],
            addGenerationPrompt: true, enableThinking: false)
        XCTAssertEqual(off, effort + "off.<|im_end|>\n" + head + "</think>")
        XCTAssertThrowsError(try renderPrompt(
            template: t, messages: msgs, tools: [],
            addGenerationPrompt: true, enableThinking: true,
            reasoningEffort: "medium"))
    }

    func testQwen35WireStaysAsItWas() throws {
        let w = ChatWire.derive(try fixture("qwen35"))
        XCTAssertEqual(w.reasoningOpen, "<think>")
        XCTAssertEqual(w.reasoningClose, "</think>")
        XCTAssertEqual(w.toolCallOpen, "<tool_call>")
        XCTAssertEqual(w.toolCallClose, "</tool_call>")
        XCTAssertEqual(w.turnOpen, "<|im_start|>user\n")
        XCTAssertEqual(w.turnClose, "<|im_end|>\n")
        XCTAssertFalse(w.derivedReasoning)
        XCTAssertFalse(w.segmented)
        XCTAssertFalse(w.nameLeads)
    }

    func testGemmaWireStaysAsItWas() throws {
        let w = ChatWire.derive(try gemmaTemplate())
        XCTAssertEqual(w.turnOpen, "<|turn>user\n")
        XCTAssertEqual(w.turnClose, "<turn|>\n")
        XCTAssertFalse(w.segmented)
        XCTAssertFalse(w.nameLeads)
    }

    func testDerivesQwen4Wire() throws {
        let t = try fixture("qwen4")
        let w = ChatWire.derive(t)
        XCTAssertEqual(w.reasoningOpen, "<think>")
        XCTAssertEqual(w.reasoningClose, "</think>")
        XCTAssertEqual(w.toolCallOpen, "<tool_call>")
        XCTAssertEqual(w.toolCallClose, "</tool_call>")
        XCTAssertEqual(w.turnOpen, "<|im_start|>user\n")
        XCTAssertEqual(w.turnClose, "<|im_end|>\n")
        XCTAssertFalse(w.derivedReasoning)
        XCTAssertFalse(w.segmented)
        XCTAssertFalse(w.nameLeads)
        XCTAssertTrue(w.reasons(template: t))
        XCTAssertTrue(w.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n<think>", enabled: true))
        XCTAssertFalse(w.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n<think></think>",
            enabled: true))
        XCTAssertEqual(templateEffortLevels(t), ["low", "high", "xhigh"])
    }

    func testDerivesInklingWire() throws {
        let t = try fixture("inkling2")
        let w = ChatWire.derive(t)
        XCTAssertEqual(w.header, "<|message_model|>")
        XCTAssertEqual(w.reasoningOpen, "<|content_thinking|>")
        XCTAssertEqual(w.reasoningClose, "<|end_message|>")
        XCTAssertEqual(w.answerOpen, "<|content_text|>")
        XCTAssertEqual(w.answerClose, "<|end_message|>")
        XCTAssertEqual(w.toolCallOpen, "<|content_invoke_tool_json|>")
        XCTAssertEqual(w.toolCallClose, "<|end_message|>")
        XCTAssertTrue(w.nameLeads)
        XCTAssertEqual(w.lead, "")
        XCTAssertEqual(w.headEnd, "")
        XCTAssertEqual(w.turnOpen, "<|message_user|><|content_text|>")
        XCTAssertEqual(w.turnClose, "<|end_message|>")
        XCTAssertTrue(w.derivedReasoning)
        XCTAssertTrue(w.segmented)
        XCTAssertTrue(w.reasons(template: t))
        XCTAssertEqual(templateEffortLevels(t),
                       ["low", "medium", "high", "xhigh"])
    }

    func testMarkersThatAreAlwaysWrittenAreFound() {
        let t = "{% for m in messages %}<|s|>{{ m.role }}\n"
            + "{% if m.role == 'assistant' %}<muse>"
            + "{{ m.reasoning_content }}</muse>{% endif %}"
            + "{{ m.content }}<|e|>\n{% endfor %}"
            + "{% if add_generation_prompt %}<|s|>assistant\n<muse>"
            + "{% endif %}"
        let w = ChatWire.derive(t)
        XCTAssertEqual(w.reasoningOpen, "<muse>")
        XCTAssertEqual(w.reasoningClose, "</muse>")
        XCTAssertFalse(w.derivedReasoning)
        XCTAssertTrue(w.reasons(template: t))
    }

    func testDerivesQwenWire() {
        let w = ChatWire.derive(qwenish)
        XCTAssertEqual(w.reasoningOpen, "<think>")
        XCTAssertEqual(w.reasoningClose, "</think>")
        XCTAssertEqual(w.toolCallOpen, "<tool_call>")
        XCTAssertEqual(w.toolCallClose, "</tool_call>")
        XCTAssertEqual(w.turnOpen, "<|im_start|>user\n")
        XCTAssertEqual(w.turnClose, "<|im_end|>\n")
        XCTAssertTrue(w.derivedReasoning)
        XCTAssertFalse(w.segmented)
        XCTAssertFalse(w.nameLeads)
    }

    func testDerivesGemmaWire() throws {
        let w = ChatWire.derive(try gemmaTemplate())
        XCTAssertEqual(w.reasoningOpen, "<|channel>thought")
        XCTAssertEqual(w.reasoningClose, "<channel|>")
        XCTAssertEqual(w.toolCallOpen, "<|tool_call>")
        XCTAssertEqual(w.toolCallClose, "<tool_call|>")
        XCTAssertTrue(w.derivedReasoning)
    }

    // A silent template keeps the Qwen wire, so every session built on one
    // behaves exactly as it did before the wire was derived at all.
    func testSilentTemplateKeepsTheDefault() {
        let w = ChatWire.derive(silent)
        XCTAssertEqual(w.reasoningOpen, ChatWire.defaultReasoningOpen)
        XCTAssertEqual(w.reasoningClose, ChatWire.defaultReasoningClose)
        XCTAssertEqual(w.toolCallOpen, ChatWire.defaultToolCallOpen)
        XCTAssertEqual(w.toolCallClose, ChatWire.defaultToolCallClose)
        XCTAssertFalse(w.derivedReasoning)
    }

    // Whether decoding starts inside the reasoning region is the template's
    // call.
    func testStartsInReasoningAcrossShapes() throws {
        let gemma = ChatWire.derive(try gemmaTemplate())
        XCTAssertFalse(gemma.startsInReasoning(genPrompt: "<|turn>model\n",
                                               enabled: true),
                       "gemma opens its own channel; decoding starts in "
                       + "content")
        XCTAssertTrue(gemma.startsInReasoning(
            genPrompt: "<|channel>thought\n", enabled: true),
            "after a tool response gemma DOES open the channel")

        let qwen = ChatWire.derive(qwenish)
        XCTAssertTrue(qwen.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n<think>\n", enabled: true))
        XCTAssertFalse(qwen.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            enabled: true))

        // Silence on the DEFAULT wire keeps the historical permissive
        // reading, which the reduced test templates depend on.
        let quiet = ChatWire.derive(silent)
        XCTAssertTrue(quiet.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n", enabled: true))
        XCTAssertFalse(quiet.startsInReasoning(
            genPrompt: "<|im_start|>assistant\n", enabled: false))
    }

    // The bug F15 predicted and Phase 3b measured: gemma reasons, but the old
    func testGemmaReportsThinkingSupported() throws {
        let t = try gemmaTemplate()
        XCTAssertTrue(ChatWire.derive(t).reasons(template: t))
        XCTAssertTrue(templateSupportsThinking(t),
                      "gemma's reasoning capability is still invisible")
    }

    func testThinkingWithUnreadMarkersFailsTheLoadByName() {
        let t = "{% for m in messages %}"
            + "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            + "{% endfor %}{% if add_generation_prompt %}"
            + "<|im_start|>assistant\n"
            + "{% if enable_thinking %}<reason>\n{% endif %}{% endif %}"
        let named = WireErr.unreadThinking(file: "planted.gguf")
        XCTAssertThrowsError(try ChatWire.check(t, file: "planted.gguf")) {
            error in
            XCTAssertEqual("\(error)", "\(named)")
        }
    }

    func testTemplateThatDoesNotThinkLoads() {
        XCTAssertNoThrow(try ChatWire.check(silent, file: "silent.gguf"))
    }

    func testEveryShippedTemplateLoads() throws {
        for name in ["bonsai25-27b", "gemma4", "inkling2", "muse-glimmer",
                     "qwen35", "qwen4", "qwen4-file"] {
            XCTAssertNoThrow(try ChatWire.check(try fixture(name),
                                                file: name), name)
        }
    }

    // The dense-Qwen3 shape (a baked CLOSED empty block, enable_thinking
    // never mentioned) must still report NO reasoning.
    func testBakedClosedThinkStillReportsUnsupported() {
        let direct = "{% for m in messages %}"
            + "<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            + "{% endfor %}{% if add_generation_prompt %}"
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}"
        XCTAssertFalse(templateSupportsThinking(direct))
    }
}
