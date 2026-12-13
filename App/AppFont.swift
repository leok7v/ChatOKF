import SwiftUI

private struct AppTextScaleKey: EnvironmentKey {
    static let defaultValue: CGFloat = 1
}

extension EnvironmentValues {
    var appTextScale: CGFloat {
        get { self[AppTextScaleKey.self] }
        set { self[AppTextScaleKey.self] = newValue }
    }
}

extension View {
    func appFont(_ style: Font.TextStyle) -> some View {
        modifier(AppFontModifier(style: style))
    }
}

struct AppFontModifier: ViewModifier {

    @Environment(\.appTextScale) private var scale
    let style: Font.TextStyle

    func body(content: Content) -> some View {
        content.font(appTextFont(style, scale))
    }
}

protocol PlatformTextStyle {
    static var largeTitle: Self { get }
    static var title1: Self { get }
    static var title2: Self { get }
    static var title3: Self { get }
    static var headline: Self { get }
    static var subheadline: Self { get }
    static var body: Self { get }
    static var callout: Self { get }
    static var footnote: Self { get }
    static var caption1: Self { get }
    static var caption2: Self { get }
}

func appTextStyle<S: PlatformTextStyle>(_ style: Font.TextStyle) -> S {
    let result: S
    switch style {
    case .largeTitle:  result = .largeTitle
    case .title:       result = .title1
    case .title2:      result = .title2
    case .title3:      result = .title3
    case .headline:    result = .headline
    case .subheadline: result = .subheadline
    case .body:        result = .body
    case .callout:     result = .callout
    case .footnote:    result = .footnote
    case .caption:     result = .caption1
    case .caption2:    result = .caption2
    default:           result = .body
    }
    return result
}
