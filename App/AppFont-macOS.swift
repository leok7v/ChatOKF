import AppKit
import SwiftUI

func appTextFont(_ style: Font.TextStyle, _ scale: CGFloat) -> Font {
    let base = NSFont.preferredFont(forTextStyle: appTextStyle(style))
    let sized = NSFont(descriptor: base.fontDescriptor,
                       size: base.pointSize * scale)
    return Font(sized ?? base)
}

func appTextPoints(_ style: Font.TextStyle) -> CGFloat {
    NSFont.preferredFont(forTextStyle: appTextStyle(style)).pointSize
}

extension NSFont.TextStyle: PlatformTextStyle {}
