// CPU-only verus benchmark.
//
// It calls measure_cpu_rate(), which builds one synthetic hard Stratum job and
// runs JanusMinerOpt over a cyclic candidate buffer with N threads. This
// measures the raw verus hash rate of this build without the GPU feedback
// loop, so a low mining CPU rate can be separated from the CPU code.

#include "cpu_rate.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv)
{
    size_t threads = 1;
    if (argc > 1)
        threads = size_t(std::max(1, std::atoi(argv[1])));

    constexpr size_t candidates = 1u << 16;
    auto res = measure_cpu_rate(threads, candidates);
    if (!res.ok) {
        std::fprintf(stderr, "could not build the synthetic CPU benchmark job\n");
        return 1;
    }

    const double rate = res.rate();
    std::printf("cpu-bench: %zu thread%s, %zu candidates per thread, %llu total\n",
        threads, threads == 1 ? "" : "s", candidates,
        static_cast<unsigned long long>(res.total));
    std::printf("time:      %.3f s\n", res.seconds);
    std::printf("processed: %llu\n", static_cast<unsigned long long>(res.processed));
    std::printf("verus rate: %.2f kH/s (%.2f H/s per thread)\n",
        rate / 1000.0, rate / double(threads));
    return 0;
}
