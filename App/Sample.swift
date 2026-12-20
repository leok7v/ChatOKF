import Chat
import CoreGraphics
import Foundation
import LLM

struct PictureSample: Equatable, Sendable {

    let id: String
    let file: String
    let prompt: String
    let title: String
    let subtitle: String

    var data: Data? {
        Bundle.main.url(forResource: file, withExtension: "jpg")
            .flatMap { url in try? Data(contentsOf: url) }
    }

    static let all: [PictureSample] = [
        PictureSample(id: "picture", file: "dogs-beach",
                      prompt: Texts.text("sample-story"),
                      title: Words.say("Picture Understanding"),
                      subtitle: Words.say(
                          "It writes a story about this photo")),
        PictureSample(id: "earth", file: "IMG_4127",
                      prompt: Texts.text("sample-earth"),
                      title: Words.say("Where on Earth?"),
                      subtitle: Words.say("A view from orbit")),
        PictureSample(id: "roses", file: "roses-ab",
                      prompt: Texts.text("sample-roses"),
                      title: Words.say("Real or AI?"),
                      subtitle: Words.say(
                          "One rose grew, one was generated")),
        PictureSample(id: "room", file: "living-room",
                      prompt: Texts.text("sample-room"),
                      title: Words.say("Count What's There"),
                      subtitle: Words.say(
                          "Glasses, plants, and where they stand")),
    ]

    static let thumbs: [String: CGImage] = {
        var out: [String: CGImage] = [:]
        for sample in all {
            if let thumb = sample.data.flatMap({ data in
                VisionPreprocess.thumbnail(data, maxPx: 128)
            }) {
                out[sample.id] = thumb
            }
        }
        return out
    }()

}

enum Sample: Equatable, Identifiable {

    case research
    case euler
    case interest
    case cookies
    case picture(PictureSample)
    case video
    case document

    static let clip: URL? = Bundle.main
        .url(forResource: "dogs-beach", withExtension: "mp4")

    static let report: URL? = Bundle.main
        .url(forResource: "harvest-report", withExtension: "pdf")

    static let clipThumb: CGImage? = Bundle.main
        .url(forResource: "dogs-beach-poster", withExtension: "jpg")
        .flatMap { url in try? Data(contentsOf: url) }
        .flatMap { data in VisionPreprocess.thumbnail(data, maxPx: 128) }

    static let fixed: [Sample] = [.research, .euler, .interest, .cookies,
                                  .video, .document]

    static let prompts: Set<String> = Set(
        (fixed + PictureSample.all.map { picture in .picture(picture) })
            .map { sample in
                sample.prompt.split(whereSeparator: { c in c.isWhitespace })
                    .joined(separator: " ")
            })

    var id: String {
        let out: String
        switch self {
        case .research: out = "research"
        case .euler: out = "euler"
        case .interest: out = "interest"
        case .cookies: out = "cookies"
        case .picture(let picture): out = picture.id
        case .video: out = "video"
        case .document: out = "document"
        }
        return out
    }

    var mark: String {
        let out: String
        switch self {
        case .euler, .interest, .cookies: out = "calc"
        case .research, .picture, .video, .document: out = id
        }
        return out
    }

    var prompt: String {
        let out: String
        switch self {
        case .research: out = Texts.text("sample-research")
        case .euler: out = Texts.text("sample-euler")
        case .interest: out = Texts.text("sample-interest")
        case .cookies: out = Texts.text("sample-cookies")
        case .picture(let picture): out = picture.prompt
        case .video: out = Texts.text("sample-clip")
        case .document: out = Texts.text("sample-report")
        }
        return out
    }

}
