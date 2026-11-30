// Isolated sha256t GPU benchmark.
//
// It runs the miner's exact selection kernel on a synthetic 80-byte header and
// reports the best of N timed launches after a warmup. No CPU verus threads, no
// fake pool and no feedback loop, so schedule and launch-shape experiments can
// be compared without the run-to-run noise of the full miner.
//
// Usage:
//   gpu-bench [--schedule 16|64] [--workgroup N] [--items N]
//             [--density PERCENT] [--runs N]

#include "sycl/sha256t.hpp"
#include "sycl/sha256t_kernel.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point start)
{
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

sycl::device pick_device()
{
    for (const auto& d : sycl::device::get_devices()) {
        if (d.is_gpu())
            return d;
    }
    return sycl::device { sycl::default_selector_v };
}

struct Options {
    bool use64 { false };
    size_t work_group { 64 };
    size_t items { 1u << 22 };
    int hashes { 1 };
    bool grouped { false };
    bool exact { false };
    double density { 1.0 };
    double warmup_seconds { 2.0 };
    int runs { 9 };
};

size_t parse_size(const char* s, const char* what)
{
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0' || v == 0) {
        std::fprintf(stderr, "invalid %s: %s\n", what, s);
        std::exit(2);
    }
    return size_t(v);
}

Options parse(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--schedule") {
            const size_t v = parse_size(value(), "schedule");
            if (v != 16 && v != 64) {
                std::fprintf(stderr, "schedule must be 16 or 64\n");
                std::exit(2);
            }
            o.use64 = v == 64;
        } else if (a == "--workgroup") {
            o.work_group = parse_size(value(), "workgroup");
        } else if (a == "--items") {
            o.items = parse_size(value(), "items");
        } else if (a == "--hashes") {
            o.hashes = int(parse_size(value(), "hashes"));
        } else if (a == "--grouped") {
            o.grouped = true;
        } else if (a == "--exact") {
            o.exact = true;
        } else if (a == "--density") {
            o.density = std::atof(value());
        } else if (a == "--warmup") {
            o.warmup_seconds = std::atof(value());
        } else if (a == "--runs") {
            o.runs = int(parse_size(value(), "runs"));
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            std::exit(2);
        }
    }
    return o;
}

} // namespace

int main(int argc, char** argv)
{
    const Options opt = parse(argc, argv);

    sycl::device device = pick_device();
    const std::string name = device.get_info<sycl::info::device::name>();
    size_t max_wg = 256;
    try {
        max_wg = device.get_info<sycl::info::device::max_work_group_size>();
    } catch (...) {
    }
    if (opt.work_group > max_wg)
        std::fprintf(stderr, "workgroup %zu exceeds device maximum %zu\n",
            opt.work_group, max_wg);

    const size_t n = opt.items;
    size_t M = size_t(double(n) * std::max(0.0, opt.density) / 100.0);
    if (M == 0)
        M = 1;
    if (M > n)
        M = n;
    const uint32_t threshold = sha256t::band_upper(M, n);

    std::array<uint8_t, 80> header {};
    for (size_t i = 0; i < 32; ++i)
        header[i] = 0x11;
    for (size_t i = 32; i < 76; ++i)
        header[i] = uint8_t(0x22 + i);
    const auto mid = sha256t::midstate(header.data());

    sycl::queue q(device, sycl::property::queue::in_order {});
    uint32_t* results = sycl::malloc_device<uint32_t>(1 + 2 * M, q);
    if (!results) {
        std::fprintf(stderr, "device allocation failed\n");
        return 1;
    }

    auto launch = [&] {
        auto run = [&](auto use64_tag, auto shape) {
            constexpr bool use64 = decltype(use64_tag)::value;
            sha256t::launch_kernel<use64, decltype(shape)>(
                q, mid, 0, n, opt.work_group, threshold, uint32_t(M), results);
        };
        if (opt.grouped) {
            if (opt.use64)
                run(std::true_type {}, sha256t::GroupedResults<true> {});
            else
                run(std::false_type {}, sha256t::GroupedResults<true> {});
            return;
        }
        if (opt.exact) {
            if (opt.use64)
                run(std::true_type {}, sha256t::ExactGrid {});
            else
                run(std::false_type {}, sha256t::ExactGrid {});
            return;
        }
        switch (opt.hashes) {
        case 1:
            if (opt.use64) run(std::true_type {}, sha256t::OneHashPerItem {});
            else run(std::false_type {}, sha256t::OneHashPerItem {});
            break;
        case 2:
            if (opt.use64) run(std::true_type {}, sha256t::HashesPerItem<2> {});
            else run(std::false_type {}, sha256t::HashesPerItem<2> {});
            break;
        case 4:
            if (opt.use64) run(std::true_type {}, sha256t::HashesPerItem<4> {});
            else run(std::false_type {}, sha256t::HashesPerItem<4> {});
            break;
        case 8:
            if (opt.use64) run(std::true_type {}, sha256t::HashesPerItem<8> {});
            else run(std::false_type {}, sha256t::HashesPerItem<8> {});
            break;
        default:
            std::fprintf(stderr, "hashes must be 1, 2, 4 or 8\n");
            std::exit(2);
        }
    };

    // Warmup: compiles the kernel and brings the GPU to a steady clock.
    q.memset(results, 0, sizeof(uint32_t));
    launch();
    q.wait();

    const auto warmup_start = clock_type::now();
    int warmup_launches = 0;
    while (seconds_since(warmup_start) < opt.warmup_seconds) {
        q.memset(results, 0, sizeof(uint32_t));
        launch();
        q.wait();
        ++warmup_launches;
    }

    // Sanity check: the hit count must be in the expected ballpark. It also
    // proves the threshold and the kernel data path agree with the host.
    uint32_t count = 0;
    q.memcpy(&count, results, sizeof(count)).wait();
    const double expected = double(n) * std::max(0.0, opt.density) / 100.0;
    std::printf("gpu-bench: %s\n", name.c_str());
    std::printf("schedule:  %d-word, workgroup %zu, items %zu, hashes %d%s%s, density %.2f%%\n",
        opt.use64 ? 64 : 16, opt.work_group, n, opt.hashes,
        opt.grouped ? ", grouped" : "", opt.exact ? ", exact" : "", opt.density);
    std::printf("threshold: 0x%08x, expected hits %.0f, warmup hits %u, %d warmup launches\n",
        threshold, expected, count, warmup_launches);
    if (expected >= 16.0 && (count < expected * 0.9 || count > expected * 1.1)) {
        std::fprintf(stderr, "hit count outside 10%% of expectation\n");
        sycl::free(results, q);
        return 1;
    }

    std::vector<double> rates;
    rates.reserve(size_t(opt.runs));
    for (int i = 0; i < opt.runs; ++i) {
        q.memset(results, 0, sizeof(uint32_t));
        const auto start = clock_type::now();
        launch();
        q.wait();
        const double sec = seconds_since(start);
        const double rate = double(n) / sec / 1e6;
        rates.push_back(rate);
        std::printf("run %2d: %8.3f ms  %8.2f MH/s\n", i + 1, sec * 1e3, rate);
    }

    std::sort(rates.begin(), rates.end());
    const double best = rates.back();
    const double median = rates[rates.size() / 2];
    std::printf("best:   %.2f MH/s\n", best);
    std::printf("median: %.2f MH/s\n", median);

    sycl::free(results, q);
    return 0;
}
