import Chat
import LLM
import SwiftUI
import UIKit
import UniformTypeIdentifiers

final class AppDelegate: NSObject, UIApplicationDelegate {
    nonisolated(unsafe) static var completion: (() -> Void)?
    nonisolated static let refillSeconds = 3.0

    func application(
        _ app: UIApplication,
        didFinishLaunchingWithOptions opts:
            [UIApplication.LaunchOptionsKey: Any]? = nil) -> Bool {
        Relay.idle = {
            DispatchQueue.main.asyncAfter(
                deadline: .now() + AppDelegate.refillSeconds) {
                AppDelegate.completion?()
                AppDelegate.completion = nil
            }
        }
        Relay.shared.start()
        return true
    }

    func application(_ app: UIApplication,
                     handleEventsForBackgroundURLSession id: String,
                     completionHandler: @escaping () -> Void) {
        AppDelegate.completion = completionHandler
        Relay.shared.start()
    }
}

@main struct ChatOKFApp: App {
    @State private var model = LaunchWipe.model()
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @Environment(\.scenePhase) private var scenePhase
    var body: some Scene {
        WindowGroup {
            // Never wrap this in a NavigationStack or NavigationSplitView:
            // nested navigation containers render black on iPhone.
            ContentView(model: model)
                .onChange(of: scenePhase) { _, phase in
                    BackgroundGate.shared.setBackgrounded(phase != .active)
                    model.sceneChanged(ChatOKFApp.scene(phase))
                    if phase == .background { commitInBackground() }
                    if phase != .active, model.fetching { holdForHandover() }
                }
        }
    }

    static func scene(_ phase: ScenePhase) -> ChatModel.Scene {
        var out = ChatModel.Scene.inactive
        if phase == .active {
            out = .active
        } else if phase == .background {
            out = .background
        }
        return out
    }

    static let handoverSeconds = 12.0

    private func holdForHandover() {
        let ticket = UIApplication.shared.beginBackgroundTask()
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(
                ChatOKFApp.handoverSeconds))
            UIApplication.shared.endBackgroundTask(ticket)
        }
    }

    private func commitInBackground() {
        let ticket = UIApplication.shared.beginBackgroundTask()
        model.commitCurrent()
        Task { @MainActor in
            await ConversationStore.shared.settled()
            UIApplication.shared.endBackgroundTask(ticket)
        }
    }
}

@MainActor func quitApp() { exit(0) }

func setClipboard(_ plain: String, html: String? = nil) {
    if let html {
        UIPasteboard.general.items = [[
            UTType.utf8PlainText.identifier: plain,
            UTType.html.identifier: html,
        ]]
    } else {
        UIPasteboard.general.string = plain
    }
}

var isOS: Bool { return true }

@MainActor func applyAppearance(_ scheme: ColorScheme?) {}
