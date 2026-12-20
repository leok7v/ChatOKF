import Foundation

extension Tools {

    static let getWeatherSpec = ToolSpec(
        name: "get_weather",
        description: "Get current weather plus a multi-day forecast (today and "
            + "the next few days). The location is OPTIONAL: when the user does "
            + "not name a place (e.g. 'weather here', 'my weather', 'weather "
            + "tomorrow'), call this with NO arguments -- it resolves the "
            + "caller's own location automatically. NEVER ask the user where "
            + "they are. Pass `location` only when they name a specific city.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"location\":{\"type\":\"string\",\"description\":\"City or "
            + "place, e.g. 'Tokyo' or 'Paris, France'. Omit for the caller's "
            + "own location.\"}},\"required\":[]}")

    package static func weather(_ location: String) async -> ToolResult {
        var coord: String? = nil
        var place: String? = nil
        if isLatLon(location) {
            coord = location
        } else if location.isEmpty {
            let ip = await ipInfo()
            coord = ip?.coord; place = ip?.city
        } else {
            let geo = await geocode(location)
            coord = geo?.coord; place = geo?.place
        }
        var found: String? = nil
        if let coord {
            found = await weatherNWS(coord)
            if found == nil { found = await weatherOpenMeteo(coord, place) }
        }
        let what = location.isEmpty ? "your location" : location
        return found.map { text in ToolResult(text) }
            ?? .failed("error: could not get weather for \(what)")
    }

    static func isLatLon(_ s: String) -> Bool {
        let parts = s.split(separator: ",")
        var result = false
        if parts.count == 2, let lat = Double(parts[0]),
           let lon = Double(parts[1]) {
            result = lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180
        }
        return result
    }

    private static func ipInfo() async -> (coord: String, city: String?)? {
        var result: (String, String?)? = nil
        if let url = URL(string: "https://ipinfo.io/json") {
            let fetched = try? await URLSession.shared.data(from: url)
            if let (data, _) = fetched,
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let loc = obj["loc"] as? String, isLatLon(loc) {
                result = (loc, obj["city"] as? String)
            }
        }
        return result
    }

    private static func geocode(_ name: String)
        async -> (coord: String, place: String)? {
        var result: (String, String)? = nil
        let enc = name.addingPercentEncoding(
            withAllowedCharacters: .urlQueryAllowed) ?? name
        let url = "https://geocoding-api.open-meteo.com/v1/search?name="
            + "\(enc)&count=1"
        if let u = URL(string: url),
           let (data, _) = try? await URLSession.shared.data(from: u),
           let obj = try? JSONSerialization.jsonObject(with: data)
               as? [String: Any],
           let r = (obj["results"] as? [[String: Any]])?.first,
           let lat = r["latitude"] as? Double,
           let lon = r["longitude"] as? Double {
            let nm = r["name"] as? String ?? name
            let country = r["country"] as? String ?? ""
            let place = country.isEmpty ? nm : "\(nm), \(country)"
            result = (String(format: "%.4f,%.4f", lat, lon), place)
        }
        return result
    }

    static let nwsAgent = "(github.com/leok7v/ChatOKF)"

    package static func weatherNWS(_ coord: String) async -> String? {
        var result: String? = nil
        let pts = "https://api.weather.gov/points/\(nwsRound(coord))"
        if let (props, _) = await nwsJSON(pts),
           let furl = props["forecast"] as? String,
           let (fprops, _) = await nwsJSON(furl),
           let periods = fprops["periods"] as? [[String: Any]], !periods.isEmpty {
            var parts: [String] = []
            for p in periods.prefix(6) {
                let name = p["name"] as? String ?? "?"
                let temp = p["temperature"] as? Int ?? 0
                let unit = p["temperatureUnit"] as? String ?? "F"
                let sf = p["shortForecast"] as? String ?? ""
                parts.append("\(name): \(temp)\(unit) \(sf)")
            }
            result = "Weather forecast for \(nwsPlace(props)): "
                + parts.joined(separator: "; ")
        }
        return result
    }

    private static func nwsJSON(_ url: String) async
        -> (props: [String: Any], relative: [String: Any]?)? {
        var result: (props: [String: Any], relative: [String: Any]?)? = nil
        if let u = URL(string: url) {
            var req = URLRequest(url: u)
            req.setValue(nwsAgent, forHTTPHeaderField: "User-Agent")
            let fetched = try? await URLSession.shared.data(for: req)
            if let (data, resp) = fetched,
               (resp as? HTTPURLResponse)?.statusCode == 200,
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let props = obj["properties"] as? [String: Any] {
                result = (props, nil)
            }
        }
        return result
    }

    private static func nwsPlace(_ props: [String: Any]) -> String {
        var result = "your area"
        if let rel = (props["relativeLocation"] as? [String: Any])?["properties"]
            as? [String: Any], let city = rel["city"] as? String {
            let state = rel["state"] as? String ?? ""
            result = state.isEmpty ? city : "\(city), \(state)"
        }
        return result
    }

    private static func nwsRound(_ coord: String) -> String {
        let parts = coord.split(separator: ",")
        var result = coord
        if parts.count == 2, let a = Double(parts[0]), let b = Double(parts[1]) {
            result = String(format: "%.4f,%.4f", a, b)
        }
        return result
    }

    static func weatherOpenMeteo(_ coord: String, _ place: String?)
        async -> String? {
        var result: String? = nil
        let parts = coord.split(separator: ",")
        if parts.count == 2 {
            let url = "https://api.open-meteo.com/v1/forecast?latitude="
                + "\(parts[0])&longitude=\(parts[1])&current=temperature_2m,"
                + "apparent_temperature,relative_humidity_2m,weather_code,"
                + "wind_speed_10m&daily=temperature_2m_max,temperature_2m_min,"
                + "weather_code&timezone=auto&forecast_days=4"
            if let u = URL(string: url),
               let (data, _) = try? await URLSession.shared.data(from: u),
               let obj = try? JSONSerialization.jsonObject(with: data)
                   as? [String: Any],
               let cur = obj["current"] as? [String: Any] {
                result = openMeteoFormat(cur, obj["daily"] as? [String: Any],
                                         place ?? "your area")
            }
        }
        return result
    }

    private static func openMeteoFormat(_ cur: [String: Any],
                                        _ daily: [String: Any]?,
                                        _ place: String) -> String {
        let t = cur["temperature_2m"] as? Double ?? 0
        let feels = cur["apparent_temperature"] as? Double ?? t
        let hum = cur["relative_humidity_2m"] as? Int ?? 0
        let wind = cur["wind_speed_10m"] as? Double ?? 0
        let cond = wmoText(cur["weather_code"] as? Int ?? 0)
        var line = "Weather now in \(place): \(cond), \(cf(t)) "
            + "(feels \(cf(feels))), humidity \(hum)%, wind \(Int(wind)) km/h"
        if let daily, let hi = daily["temperature_2m_max"] as? [Double],
           let lo = daily["temperature_2m_min"] as? [Double],
           let codes = daily["weather_code"] as? [Int] {
            let labels = ["today", "tomorrow"]
            var parts: [String] = []
            var i = 0
            while i < hi.count && i < lo.count && i < codes.count && i < 3 {
                let label = i < labels.count ? labels[i] : "day \(i + 1)"
                parts.append("\(label) \(cfRange(lo[i], hi[i])) "
                    + wmoText(codes[i]))
                i += 1
            }
            if !parts.isEmpty { line += ". Forecast: " + parts.joined(
                separator: "; ") }
        }
        return line + " (Weather data by Open-Meteo.com)"
    }

    private static func cf(_ c: Double) -> String {
        String(format: "%.0fC/%.0fF", c, c * 9 / 5 + 32)
    }

    private static func cfRange(_ loC: Double, _ hiC: Double) -> String {
        String(format: "%.0f-%.0fC (%.0f-%.0fF)",
               loC, hiC, loC * 9 / 5 + 32, hiC * 9 / 5 + 32)
    }

    private static let wmoCodes: [Int: String] = [
        0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
        61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
        67: "Freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow",
        77: "Snow grains", 80: "Light showers", 81: "Showers",
        82: "Violent showers", 85: "Snow showers", 86: "Snow showers",
        95: "Thunderstorm", 96: "Thunderstorm with hail",
        99: "Thunderstorm with hail",
    ]

    private static func wmoText(_ code: Int) -> String {
        wmoCodes[code] ?? "code \(code)"
    }
}
