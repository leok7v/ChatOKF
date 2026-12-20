import CoreGraphics

struct Zoom: Equatable {

    static let limit = 2

    let notch: Int

    init(_ notch: Int = 0) {
        self.notch = min(max(notch, -Zoom.limit), Zoom.limit)
    }

    init(nearest scale: CGFloat) {
        self.init(Int(((min(max(scale, 0.5), 2) - 1) * 10).rounded()))
    }

    var scale: CGFloat { 1 + CGFloat(notch) / 10 }

    var larger: Zoom { Zoom(notch + 1) }

    var smaller: Zoom { Zoom(notch - 1) }

}
