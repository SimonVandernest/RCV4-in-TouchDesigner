#include "options.hpp"
#include <nlohmann/json.hpp>

using json = nlohmann::json;

Options Options::fromOfferBody(const std::string& jsonBody) {
    Options o;
    try {
        auto j = json::parse(jsonBody);
        if (j.contains("options") && j["options"].is_object()) {
            const auto& opt = j["options"];
            if (opt.contains("depth_backend")) {
                std::string b = opt["depth_backend"].get<std::string>();
                if (b == "sgbm" || b == "stereo") o.depth_backend = b;
            }
        }
    } catch (...) {
        // keep defaults on malformed input
    }
    return o;
}
