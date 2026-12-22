import LLM
import XCTest
@testable import Chat
@testable import ChatOKF

final class MemoryTableTests: XCTestCase {

    static let rows: [(gb: Int, floor: Int, warm: Int, park: Int,
                       pack: String, video: Bool, speech: Bool)] = [
        (3, 150, 2_147_483_648, 483_183_820, "q4", false, true),
        (4, 200, 2_863_311_530, 644_245_094, "q4", true, true),
        (6, 250, 4_294_967_296, 966_367_641, "q8", true, true),
        (8, 250, 5_726_623_060, 1_288_490_188, "q8", true, true),
        (16, 250, 11_453_246_122, 2_576_980_377, "q8", true, true),
        (24, 250, 17_179_869_184, 3_865_470_566, "q8", true, true),
        (48, 250, 34_359_738_368, 7_730_941_132, "q8", true, true),
        (128, 250, 91_625_968_980, 20_615_843_020, "q8", true, true),
    ]

    func testTheDriverTakesItsShareOfEachMemorySize() {
        for row in MemoryTableTests.rows {
            let ram = row.gb << 30
            let said = "\(row.gb) GB"
            let budget = ParkBudget(free: Int.max, ram: ram)
            XCTAssertEqual(MemoryFloor.chatMB(row.gb), row.floor, said)
            XCTAssertEqual(Session.warmRoom(ram), row.warm, said)
            XCTAssertNil(budget.refusal(for: row.park), said)
            XCTAssertNotNil(budget.refusal(for: row.park + 1), said)
        }
    }

    func testTheWarmSetOfQwen4FitsTheRoomOf48GBAndNotOf32GB() {
        let qwen4 = 23_720_000_000
        XCTAssertLessThan(qwen4, Session.warmRoom(48 << 30))
        XCTAssertGreaterThan(qwen4, Session.warmRoom(32 << 30))
    }

    func testTheAppOffersTheFeaturesOfEachMemorySize() {
        for row in MemoryTableTests.rows {
            let said = "\(row.gb) GB"
            XCTAssertEqual(
                VoicePack.fitting(gigabytes: row.gb, phone: true).name,
                row.pack, said)
            XCTAssertEqual(
                VoicePack.fitting(gigabytes: row.gb, phone: false).name,
                "q8", said)
            XCTAssertEqual(ChatModel.watches(gigabytes: row.gb), row.video,
                           said)
            XCTAssertEqual(row.gb >= VoicePlayer.speechFloorDefault,
                           row.speech, said)
        }
    }
}
