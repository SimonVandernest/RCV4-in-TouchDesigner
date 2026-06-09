#pragma once
#include <string>

// Mirrors utils/options_wrapper.py. Depth stream is forced to 1280x800 (as the
// Python server does); only the depth backend is client-selectable.
struct Options {
    std::string depth_backend = "stereo";  // "stereo" (on-device) | "sgbm" (host GPU)
    int width = 1280;
    int height = 800;

    // Parse an /offer request body; reads options.depth_backend if present.
    static Options fromOfferBody(const std::string& jsonBody);
};
