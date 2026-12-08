import SwiftUI

extension View {

    func tip(_ english: String) -> some View {
        help(Words.say(english))
    }

}
