import SwiftUI

struct SiteAlerts: ViewModifier {

    let question: SiteQuestion

    func body(content: Content) -> some View {
        content
            .alert("Read a page on \(question.site ?? "")?",
                   isPresented: Binding(
                get: { question.site != nil
                    && question.cargo == nil },
                set: { _ in }
            )) {
                Button("Allow Once") { question.press(.once) }
                Button("Always Allow") { question.press(.always) }
                Button("Deny", role: .cancel) {
                    question.press(.deny)
                }
            } message: {
                Text(Words.say("The site sees your network address and the "
                               + "address of the page:")
                     + "\n" + String(question.page.prefix(300)))
            }
            .alert("Send your text to \(question.site ?? "")?",
                   isPresented: Binding(
                get: { question.site != nil
                    && question.cargo != nil },
                set: { _ in }
            )) {
                Button("Send Anyway", role: .destructive) {
                    question.press(.once)
                }
                Button("Deny", role: .cancel) {
                    question.press(.deny)
                }
            } message: {
                Text(Words.say("The assistant put this into the address of a "
                               + "page. It may be from your notes, documents "
                               + "or messages:")
                     + "\n" + String((question.cargo ?? "")
                                        .prefix(300)))
            }
    }
}
