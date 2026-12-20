import Foundation

package struct WebTools: ToolRunner {
    package static let roundSeconds: TimeInterval = 30

    let seconds: TimeInterval

    package init(seconds: TimeInterval = WebTools.roundSeconds) {
        self.seconds = seconds
    }

    package var leads: Bool { true }

    package func prose(network: Bool) -> String {
        let out: String
        if network {
            out = "When a question names a year, a product, a model or an "
                + "event you may not know, or asks what is current, search "
                + "the web before answering instead of guessing, read the "
                + "best result with fetch_url rather than answering from "
                + "snippets, and say when something is past what you know."
        } else {
            out = "You are offline: no web search or page fetching is "
                + "available. Answer from your own knowledge; do not call any "
                + "search or lookup tool."
        }
        return out
    }

    package func turned(network: Bool) -> String {
        let out: String
        if network {
            let calls = tools.map { tool in Tools.signature(tool.spec) }
            out = "[Web access is on now, you are online. From this message "
                + "on you can also call these tools: "
                + calls.joined(separator: ", ") + ". Call them the way you "
                + "call your other tools.]"
        } else {
            out = "[Web access is off now, you are offline. From this "
                + "message on no web search or page fetching is available. "
                + "Answer from your own knowledge.]"
        }
        return out
    }

    private var policy: ToolPolicy {
        ToolPolicy(network: true, seconds: seconds)
    }

    package var tools: [Tool] {
        (SearchProvider.any ? [search] : []) + [wikipedia, page, news, weather]
    }

    private var search: Tool {
        Tool(Tools.webSearchSpec,
             look: ToolLook(label: "Web Search", symbol: "magnifyingglass",
                            spoken: "Let me search the web."),
             policy: policy,
             aliases: ["tavily_search", "google_web_search"]) { args, turn in
            await Tools.runWebsearch(args, turn)
        }
    }

    private var wikipedia: Tool {
        Tool(Tools.wikipediaSpec,
             look: ToolLook(label: "Wikipedia", symbol: "books.vertical",
                            spoken: "Let me see what Wikipedia says.",
                            edition: ("simple", "Simple Wikipedia")),
             policy: policy, kept: Tools.keptArticle) { args, turn in
            await Tools.runWikipedia(args, turn)
        }
    }

    private var page: Tool {
        Tool(Tools.fetchUrlSpec,
             look: ToolLook(label: "URL Fetch", symbol: "link",
                            spoken: "Let me open that page."),
             policy: ToolPolicy(network: true, seconds: seconds,
                                pagedBy: "url"),
             aliases: ["tavily_fetch"], kept: Tools.keptPage,
             reach: Tools.reached) { args, turn in
            await Tools.runFetch(args, turn)
        }
    }

    private var news: Tool {
        Tool(Tools.getNewsSpec,
             look: ToolLook(label: "News", symbol: "newspaper",
                            spoken: "Let me check the headlines."),
             policy: policy) { args, _ in
            await Tools.news(Tools.findArg(args, "topic"))
        }
    }

    private var weather: Tool {
        Tool(Tools.getWeatherSpec,
             look: ToolLook(label: "Weather", symbol: "cloud.sun",
                            spoken: "Let me check the forecast."),
             policy: policy) { args, _ in
            await Tools.weather(Tools.findArg(args, "location") ?? "")
        }
    }
}
