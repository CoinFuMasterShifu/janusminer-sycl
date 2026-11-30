#pragma once

// SYCL replacement for the OpenCL sha256t hasher.
//
// The data flow is the same as the OpenCL implementation:
//
//   device workers -> cyclic buffer -> CPU verus workers
//
// One Sha256tSyclGPUHasher per device. Each one owns a SYCL queue and two in
// flight launches, so the next kernel is already running while the previous
// result is copied back and handed to the CPU pool.

#include "cyclic_queue.hpp"
#include "hashrate.hpp"
#include "job.hpp"
#include "mined_values.hpp"
#include "mining_config.hpp"
#include "mine_job.hpp"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

// Device description that does not pull SYCL headers into host translation
// units. The index is the position in the list returned by sycl_devices().
struct SyclDevice {
    uint32_t index { 0 };
    std::string name;
    std::string vendor;
    std::string driver;
};

// Enumerates the GPUs visible to AdaptiveCpp. If no GPU is present the CPU
// device is returned instead, which is useful for testing.
std::vector<SyclDevice> sycl_devices();

struct HashrateDelta {
    int64_t delta;
};

struct JobNonceRange {
    job::Job j;
    uint32_t offset;
    uint32_t N;
};

// Splits the 32-bit nonce space of one job into ranges. A fresh job is pulled
// from the generator when a tracker is exhausted.
class JobNonceTracker {
    job::Job j;
    size_t remaining;
    uint32_t offset;

public:
    bool exhausted() const { return remaining == 0; }
    JobNonceTracker(job::Job j);
    std::optional<JobNonceRange> get_job(size_t N);
};

class Sha256tSyclHasher;

class Sha256tSyclGPUHasher {
    friend class Sha256tSyclHasher;

public:
    Sha256tSyclGPUHasher(Sha256tSyclHasher& parent, const SyclDevice& device, double gpuSleepMs);
    Sha256tSyclGPUHasher(const Sha256tSyclGPUHasher&) = delete;
    Sha256tSyclGPUHasher& operator=(const Sha256tSyclGPUHasher&) = delete;
    ~Sha256tSyclGPUHasher();

    uint32_t deviceIndex;
    const std::string deviceName;

private:
    std::pair<Hashrate, int64_t> hashrate();
    void try_start();
    void stop_mining();
    void reset_start();

    Sha256tSyclHasher& parent;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class Sha256tSyclHasher {
public:
    using Job = job::Job;
    using JobGenerator = job::Generator;
    using callback_t = std::function<void(TripleSha::MinedValues)>;

    friend class Sha256tSyclGPUHasher;
    friend struct Sha256tSyclGPUHasher::Impl;

    Sha256tSyclHasher(std::vector<SyclDevice> devices, callback_t callback, size_t queuesizeGB,
        const GpuSleepConfig& gpuSleep = {});
    ~Sha256tSyclHasher();
    Sha256tSyclHasher(const Sha256tSyclHasher&) = delete;
    Sha256tSyclHasher& operator=(const Sha256tSyclHasher&) = delete;

    std::pair<uint64_t, std::vector<std::tuple<uint32_t, std::string, uint64_t>>> hashrates();
    void stop_mining();
    void update_verushashrate(Hashrate);
    void set_work(job::GeneratorArg);

private:
    void handle_finished_job(TripleSha::MinedValues, HashrateDelta);
    void allocation_possible();
    std::optional<Job> generate_job();
    void update_fraction_locked();
    double fraction_value() const { return fraction.load(); }

    callback_t on_mined;
    // Conservative until the first raw CPU calibration. A wide initial band
    // floods the candidate queue before the CPU can report its capacity.
    std::atomic<double> fraction { 0.005 };
    std::shared_ptr<CyclicQueue> cyclicQueue;

    std::mutex m;
    job::Generator jobGenerator;
    int64_t totalHashrate { 0 };
    std::optional<Hashrate> verushashrate;

    std::mutex allocation_mutex;
    std::atomic<bool> shutting_down { false };

    std::vector<std::unique_ptr<Sha256tSyclGPUHasher>> hashers;
};
