import Foundation
import LLM

let args = CommandArgs(expanded(CommandLine.arguments))
let rawArgs = args.all
let refused = refusals(rawArgs)
if !refused.isEmpty {
    err(refused.joined())
    exit(2)
}
keepScratchClean()
let useGPU = !args.flag("--cpu") || args.flag("--metal")
// No memory reason to cap: the paged KV grows lazily.
let capVal = args.int("-n")
let maxTokens = capVal ?? Int.max
args.consume("--spec-n", hasValue: true)
let specNVal = Flags.int("spec-n")
// The plain bench decodes at ~640, where the KV cache is ~1% of a token's
// bytes; at 8K it is the dominant term on a dense model.
let benchCtxVal = args.int("--ctx")
// The acceptance test for a kernel REFACTOR, where cosine cannot see one ulp.
let metalGoldenDir = args.value("--metal-golden")
// Anything but `none` enables thinking; absent means empty-think.
let reVal = args.value("--reasoning-effort")
let enableThinking = (reVal.map { $0 != "none" } ?? false)
    || args.flag("--think")
let reasoningEffort = reVal.flatMap { v in
    ["none", "on"].contains(v) ? nil : v
}
args.consume("--seed", hasValue: true)
args.consume("--verbosity", hasValue: true)
args.consume("--diagnostics", hasValue: true)
args.consume("--reasoning-note", hasValue: true)
args.consume("--encoder-folder", hasValue: true)
args.consume("--read-budget", hasValue: true)
args.consume("--context", hasValue: true)
args.consume("--shift", hasValue: true)
args.consume("--site-answer", hasValue: true)
args.consume("--read-floor-mb", hasValue: true)
args.consume("--chat-floor-mb", hasValue: true)
args.consume("--shift-floor-mb", hasValue: true)
args.consume("--floor-at-tokens", hasValue: true)
args.consume("--told-lines", hasValue: true)
let seedVal = Flags.uint64("seed") ?? 0
let contextVal = Flags.int("context") ?? 0
// Biases the curated branch-opening tokens down while thinking (arxiv
// 2606.00206).
let overthink = args.float("--overthink")
    ?? ModelTraits.of(file: args.rest.first ?? "").overthink
// A no-EOS thinking runaway cannot hang; the n-gram loop breaker is always on.
let maxReasoning = args.int("--max-reasoning") ?? 0
// SOFT cap: end <think> at the next paragraph break past N, a cleaner cut.
let softReasoning = args.int("--soft-reasoning") ?? 0
// Leave the reasoning block open but spend none of it, which is what a
// system-block template (gemma-4) takes mid-conversation.
let suppressReasoning = args.flag("--no-reason")
let systemPrompt = args.text("--system") ?? ChatSetup().system
let memoryDrill: MemoryDrill? = args.value("--memories").map { root in
    let model = ModelTraits.of(file: args.rest.first ?? "")
    return MemoryDrill(root: root, network: args.flag("--tools"),
                       brief: args.flag("--brief-notes") || model.brief,
                       model: model.name)
}
args.consume("--import", hasValue: true)
let toolRunner: (any ToolRunner)? = args.flag("--no-tools") ? nil
    : memoryDrill?.runner ?? ToolSet.standard(network: args.flag("--tools"))
// One JSON line per turn; the captured stderr is the full log, this the
// companion.
let trVal = args.value("--trace")
let traceURL: URL? = trVal.map { p in
    let dir = URL(fileURLWithPath: p, isDirectory: true)
    try? FileManager.default.createDirectory(
        at: dir, withIntermediateDirectories: true)
    let file = dir.appendingPathComponent("session.jsonl")
    FileManager.default.createFile(atPath: file.path, contents: nil)
    return file
}
// The TTFT cache, per backend.
let pkVal = args.value("--precook")
let imageBudget = args.int("--image-budget") ?? SoftTokens.standard
let greedyDecode = args.flag("--greedy")
let stopAtVal = args.int("--stop-at")
let lettersVal = args.int("--letters")
let quickAfterVal = args.int("--quick-after")
var stopArmed = true

if args.flag("--emit-iq-tables") {
    print(IQTablesEmit.header(), terminator: "")
    exit(0)
}

try probeTTS()
try probeASR()
try probeVit()
try probeDecoded()
try probeInklingVit()
try probeMuseVit()

let arg1 = args.rest.first ?? ""
var turnArgs: [String] { args.turns }

await probeNet()

if args.flag("--meta") { runMeta(args) }
if args.flag("--graft") { runGraft(args) }
if args.flag("--drafter") { runDrafter(args) }
if args.flag("--table") { runTable(args) }
if args.flag("--draft-head") { runDraftHead(args) }
if args.flag("--head-in") { runHead(args) }
if args.flag("--assist") { runAssist(args) }
if args.flag("--splice") { runSplice(args) }
if ModelFile.isModel(arg1), args.flag("--replay-make") {
    try runReplayMake(arg1, args)
}
if ModelFile.isModel(arg1), args.flag("--replay") {
    try runReplayScore(arg1, args)
}
if ModelFile.isModel(arg1), rawArgs.contains("--pplit") {
    try runPplit(arg1, args)
}
if ModelFile.isModel(arg1), rawArgs.contains("--kld")
    || rawArgs.contains("--kld-dump") { try runDivergence(arg1, args) }
if args.flag("--puzzle-rescore") { runPuzzleRescore(args) }
if args.flag("--puzzle-gate") { await runPuzzleGate(args) }
if args.flag("--recall-bench") { await runRecallBench(args) }
if args.flag("--recall-probe") { runRecallProbe(args) }
if ModelFile.isModel(arg1), args.flag("--cost") { probeCost(arg1) }
if ModelFile.isModel(arg1), args.flag("--ladder") { runLadder(arg1, args) }
if ModelFile.isModel(arg1) { try await runEngineProbes(arg1) }
if ModelFile.isModel(arg1), args.flag("--q4-ab") || args.flag("--q4-prefill")
    || args.flag("--q4-kernels") || args.flag("--q4-router") {
    try runQwen4(arg1, args)
}
if ModelFile.isModel(arg1), InklingGate.isModel(arg1) {
    try runInkling(arg1, args)
}
if ModelFile.isModel(arg1) { try await runGgufMain() }

err("\(arg1): not a .ggxf -- this build runs GGUF models only\n")
exit(2)
