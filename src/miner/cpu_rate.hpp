#pragma once

// Raw verus CPU rate measurement.
//
// Two forms:
//
//   measure_cpu_rate()          standalone benchmark, used by cpu-bench
//   build_cpu_calibration_job() a synthetic queued job the live workers can
//                               process to report their capacity without
//                               pausing, so the APU stays in its mining power
//                               state
//
// Both use candidates that pass scaled_threshold, so processed == total and
// the result is the hashing capacity of the CPU, independent of the GPU
// selection band and of any pool target.

#include "cpu/verus_job.hpp"

#include <cstddef>
#include <memory>

struct CpuRateMeasurement {
    bool ok { false };
    double seconds { 0.0 };
    size_t processed { 0 };
    size_t total { 0 };

    double rate() const { return seconds > 0.0 ? double(processed) / seconds : 0.0; }
};

// candidates_per_thread defaults to a run of roughly 50 ms per thread at the
// current CPU speed.
CpuRateMeasurement measure_cpu_rate(size_t threads, size_t candidates_per_thread = 1u << 16);

std::shared_ptr<Verus::QueuedJob> build_cpu_calibration_job(size_t candidates);
