import XCTest
@testable import LLM

final class MachineTests: XCTestCase {

    static let qwen4File = 36_514_889_728
    static let inklingFile = 17_651_384_320

    static let macs: [(gb: Int, reserve: Int, spare: Int, ring: Int,
                       batch: Int, half: Bool)] = [
        (gb: 3, reserve: 805_306_368, spare: 0, ring: 161_061_273,
         batch: 32, half: true),
        (gb: 4, reserve: 1_073_741_824, spare: 0, ring: 214_748_364,
         batch: 32, half: true),
        (gb: 6, reserve: 1_610_612_736, spare: 0, ring: 322_122_547,
         batch: 128, half: true),
        (gb: 8, reserve: 2_147_483_648, spare: 0, ring: 429_496_729,
         batch: 128, half: true),
        (gb: 16, reserve: 4_294_967_296, spare: 0, ring: 858_993_459,
         batch: 128, half: true),
        (gb: 24, reserve: 6_442_450_944, spare: 0, ring: 1_288_490_188,
         batch: 128, half: true),
        (gb: 48, reserve: 8_589_934_592, spare: 4_826_087_424,
         ring: 2_576_980_377, batch: 128, half: false),
        (gb: 128, reserve: 8_589_934_592, spare: 69_250_596_864,
         ring: 6_871_947_673, batch: 128, half: false),
    ]

    static let phones: [(gb: Int, reserve: Int, spare: Int, fits: Int)] = [
        (gb: 3, reserve: 805_306_368, spare: 0, fits: 0),
        (gb: 4, reserve: 1_073_741_824, spare: 0, fits: 0),
        (gb: 6, reserve: 1_610_612_736, spare: 0, fits: 0),
        (gb: 8, reserve: 2_147_483_648, spare: 0, fits: 0),
        (gb: 16, reserve: 4_294_967_296, spare: 0, fits: 0),
        (gb: 24, reserve: 6_442_450_944, spare: 0, fits: 0),
        (gb: 48, reserve: 12_884_901_888, spare: 1_604_861_952,
         fits: 144_583),
        (gb: 128, reserve: 34_359_738_368, spare: 49_923_244_032,
         fits: 693_256),
    ]

    static func inkling(_ ram: Int) -> MemoryCost {
        InklingChat.half(ram: ram) ? InklingPackTests.narrow
                                   : InklingPackTests.wide
    }

    func testTheTierOfAMemorySizeIsItsNearestGigabyte() {
        for row in MachineTests.macs {
            XCTAssertEqual(Machine.gigabytes(of: row.gb << 30), row.gb)
        }
        XCTAssertEqual(Machine.gigabytes(of: 2_861_563_904), 3)
        XCTAssertEqual(Machine.gigabytes(of: 8_052_956_305), 7)
        XCTAssertEqual(Machine.gigabytes(of: 8_289_286_881), 8)
    }

    func testTheRuleOfAMacGivesTheSpareOfEachMemorySize() {
        for row in MachineTests.macs {
            let ram = row.gb << 30
            let said = "\(row.gb) GB"
            XCTAssertEqual(
                MemoryCost.reserve(ram, ceiling: Reserve.ceiling),
                row.reserve, said)
            XCTAssertEqual(
                MemoryCost.spare(ram: ram, file: MachineTests.qwen4File),
                row.spare, said)
        }
    }

    func testTheRuleOfAPhoneHasNoCeilingOnTheReserve() {
        for row in MachineTests.phones {
            let ram = row.gb << 30
            let said = "\(row.gb) GB"
            let reserve = MemoryCost.reserve(ram, ceiling: Int.max)
            XCTAssertEqual(reserve, row.reserve, said)
            XCTAssertEqual(
                MemoryCost.spare(ram: ram, file: MachineTests.qwen4File,
                                 reserve: reserve),
                row.spare, said)
            XCTAssertEqual(
                MachineTests.inkling(ram).most(MemoryCost.spare(
                    ram: ram, file: MachineTests.inklingFile,
                    reserve: reserve)),
                row.fits, said)
        }
    }

    func testEachEngineTakesItsShareOfEachMemorySize() {
        let share = QwenMetalEngine.ringShare
        for row in MachineTests.macs {
            let ram = row.gb << 30
            let said = "\(row.gb) GB"
            XCTAssertTrue(
                QwenMetalEngine.ringFits(row.ring, ram: ram, share: share),
                said)
            XCTAssertFalse(
                QwenMetalEngine.ringFits(row.ring + 1, ram: ram,
                                         share: share), said)
            XCTAssertEqual(Gemma4MetalEngine.batchOf(gigabytes: row.gb),
                           row.batch, said)
            XCTAssertEqual(InklingChat.half(ram: ram), row.half, said)
        }
        XCTAssertTrue(InklingChat.half(ram: 32 << 30))
        XCTAssertFalse(InklingChat.half(ram: (32 << 30) + 1))
    }

    static let trained = [("Ternary-Bonsai-2.5-27B", 262_144),
                          ("Inkling-2-Mini", 1_048_576),
                          ("Qwen4-35B-A3B", 1_048_576)]

    func testEachModelGivesItsTrainedContextOnAMacOfEachSize() throws {
        try XCTSkipUnless(MetalContext.supported, "a load needs the GPU")
        let held = MachineTests.trained.compactMap { name, tokens in
            TestWeights.find(name).map { path in (name, path, tokens) }
        }
        try XCTSkipIf(held.isEmpty, "no model file on this machine")
        for (name, path, tokens) in held {
            for gb in [24, 48] {
                let context = try autoreleasepool {
                    try Machine.$assumed.withValue(gb << 30) {
                        try Family.load(path).shape.trainedContext
                    }
                }
                XCTAssertEqual(context, tokens, "\(name) on \(gb) GB")
            }
        }
    }

    func testTheProcessReadsItsOwnMemory() {
        XCTAssertGreaterThan(Machine.memory, 0)
        XCTAssertGreaterThan(Machine.footprint, 0)
        XCTAssertEqual(Machine.left, 0)
        XCTAssertGreaterThan(Machine.pages().wired, 0)
    }
}
