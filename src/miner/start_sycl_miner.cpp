#include "device_pool.hpp"
#include "sycl/sycl_hasher.hpp"

#include "spdlog/spdlog.h"

#include <algorithm>
#include <charconv>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

[[nodiscard]] static std::map<uint32_t, double> parse_gpus(const std::string& gpus)
{
    std::map<uint32_t, double> s;
    std::size_t p0 = 0;
    while (true) {
        const auto p1 = gpus.find(',', p0);
        const std::string entry = mining_config::trim(gpus.substr(p0,
            p1 == std::string::npos ? std::string::npos : p1 - p0));
        p0 = p1 == std::string::npos ? gpus.size() : p1 + 1;
        if (!entry.empty()) {
            const auto colon = entry.find(':');
            const std::string index_str = mining_config::trim(entry.substr(0, colon));
            const double ms = colon == std::string::npos
                ? 0.0
                : mining_config::parse_gpu_sleep_ms(entry.substr(colon + 1));
            uint32_t v {};
            const auto res = std::from_chars(index_str.data(),
                index_str.data() + index_str.size(), v);
            if (index_str.empty() || res.ptr != index_str.data() + index_str.size())
                throw std::runtime_error("Cannot parse SYCL device list.");
            if (!s.emplace(v, ms).second)
                spdlog::warn("SYCL device {} was specified multiple times", v);
        }
        if (p1 == std::string::npos)
            break;
    }
    return s;
}

int start_miner(std::string gpus, size_t threads, ConnectionArg connectionArg)
{
    srand(time(0));

    auto devices = sycl_devices();
    if (devices.empty()) {
        std::cerr << "No SYCL devices detected. Check the AdaptiveCpp installation and target.\n";
        return -1;
    }

    std::cout << "SYCL devices detected:\n";
    for (const auto& d : devices) {
        std::cout << "[" << d.index << "]: " << d.name;
        if (!d.vendor.empty())
            std::cout << " (" << d.vendor;
        if (!d.driver.empty())
            std::cout << ", driver " << d.driver;
        if (!d.vendor.empty())
            std::cout << ")";
        std::cout << "\n";
    }

    std::vector<SyclDevice> selected;
    GpuSleepConfig gpuSleep;
    if (gpus.empty()) {
        std::cout << "Using all SYCL devices.\n";
        selected = devices;
    } else {
        std::cout << "Using specified SYCL devices:\n";
        auto wanted = parse_gpus(gpus);
        for (const auto& [index, ms] : wanted) {
            const bool found = std::any_of(devices.begin(), devices.end(),
                [&](const SyclDevice& d) { return d.index == index; });
            if (!found) {
                spdlog::error("SYCL device {} was specified but was not detected", index);
                return -1;
            }
            gpuSleep.perDevice[index] = ms;
        }
        for (const auto& d : devices) {
            if (!wanted.contains(d.index))
                continue;
            selected.push_back(d);
            std::cout << "[" << d.index << "]: " << d.name << "\n";
        }
        if (selected.empty()) {
            spdlog::error("No SYCL devices selected.");
            return -1;
        }
    }

    std::cout << "Using " << threads << " CPU threads for Verushash\n";
    for (const auto& d : selected)
        spdlog::info("GPU [{}] duty sleep: {:.2f} ms", d.index, gpuSleep.for_device(d.index));
    connectionArg.set_gpu_sleep(gpuSleep);

    MiningCoordinator(selected, threads, connectionArg).run();
    return 0;
}
