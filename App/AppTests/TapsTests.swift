import XCTest
@testable import ChatOKF

@MainActor final class TapsTests: XCTestCase {

    private let screen = CGRect(x: 0, y: 0, width: 375, height: 667)
    private let reach = CGRect(x: 320, y: 100, width: 44, height: 44)

    private func spot(_ id: UUID, _ frame: CGRect,
                      _ act: @escaping () -> Void) -> Taps.Spot {
        let press = Taps.Press()
        press.act = act
        return Taps.Spot(id: id, frame: frame, press: press)
    }

    func testADisabledButtonIsAFaultAndIsNotPressed() async {
        let taps = Taps()
        taps.screen = screen
        var pressed = 0
        let dead = spot(UUID(), reach, { pressed += 1 })
        dead.press.live = false
        taps.place("Download", dead)
        let passed = await taps.tap("Download", hold: 0)
        XCTAssertFalse(passed)
        XCTAssertEqual(pressed, 0)
    }

    func testAButtonOutOfReachIsAFault() {
        XCTAssertNil(Taps.fault(reach, on: screen))
        XCTAssertNotNil(Taps.fault(nil, on: screen))
        XCTAssertNotNil(Taps.fault(reach.offsetBy(dx: 30, dy: 0), on: screen))
        XCTAssertNotNil(Taps.fault(reach.offsetBy(dx: 0, dy: -150),
                                   on: screen))
        XCTAssertNotNil(Taps.fault(
            CGRect(x: 10, y: 10, width: 44, height: 8), on: screen))
    }

    func testACopyOffTheScreenDoesNotHideTheButton() async {
        let taps = Taps()
        taps.screen = screen
        let (real, ghost) = (UUID(), UUID())
        taps.place("Done", spot(real, reach, { taps.drop("Done", real) }))
        taps.place("Done", spot(
            ghost, CGRect(x: -18, y: -18, width: 36, height: 36), {}))
        let closes = await taps.tap("Done", hold: 0)
        XCTAssertTrue(closes)
    }

    func testATapClosesOrIsAFault() async {
        let taps = Taps()
        taps.screen = screen
        let none = await taps.tap("Close", hold: 0)
        XCTAssertFalse(none, "a panel with no button passed")
        let (stuck, good) = (UUID(), UUID())
        taps.place("Close", spot(stuck, reach, {}))
        let stays = await taps.tap("Close", hold: 0)
        XCTAssertFalse(stays, "a panel that stays passed")
        taps.place("Close", spot(good, reach, { taps.drop("Close", good) }))
        let closes = await taps.tap("Close", hold: 0)
        XCTAssertTrue(closes)
    }
}
