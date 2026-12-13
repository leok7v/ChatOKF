import SwiftUI
import UIKit

// Scale multiplies on top of this device's Dynamic Type; never add it twice.

func appTextFont(_ style: Font.TextStyle, _ scale: CGFloat) -> Font {
    let base = UIFont.preferredFont(forTextStyle: appTextStyle(style))
    return Font(base.withSize(base.pointSize * scale))
}

func appTextPoints(_ style: Font.TextStyle) -> CGFloat {
    UIFont.preferredFont(forTextStyle: appTextStyle(style)).pointSize
}

extension UIFont.TextStyle: PlatformTextStyle {}
