#pragma once

// Static per-device GPU tuning passed from the command line into the miner.
//
// gpuSleep is a duty-cycle throttle: the hasher thread sleeps this many
// milliseconds after each finished launch, which frees package power for the
// CPU on a shared-power APU. It is attached to the device list, for example
// --gpus=0:5,2,3:1.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>

struct GpuSleepConfig {
    std::map<uint32_t, double> perDevice;

    double for_device(uint32_t index) const
    {
        auto it = perDevice.find(index);
        return it != perDevice.end() ? it->second : 0.0;
    }
};

namespace mining_config {

inline std::string trim(const std::string& s)
{
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos)
        return {};
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

// Accepts "5", "5ms" and "5.0ms". The unit is always milliseconds.
inline double parse_gpu_sleep_ms(const std::string& raw)
{
    std::string s = trim(raw);
    if (s.size() >= 2 && s.compare(s.size() - 2, 2, "ms") == 0)
        s = trim(s.substr(0, s.size() - 2));

    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (!end || end == s.c_str() || *end != '\0' || !std::isfinite(v)
        || v < 0.0 || v > 100.0)
        throw std::runtime_error("invalid GPU sleep value: " + raw);
    return v;
}

} // namespace mining_config
