import UIKit

@MainActor enum KeepAwake {

    private(set) static var held = false

    static func hold(_ on: Bool) {
        held = on
        UIApplication.shared.isIdleTimerDisabled = on
    }

}
