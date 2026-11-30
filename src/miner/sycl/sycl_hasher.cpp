#include "sycl/sycl_hasher.hpp"
#include "sycl/sha256t.hpp"
#include "sycl/sha256t_kernel.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;

// GPUs first. If the machine has no GPU, fall back to the CPU device so the
// project can still be tested. The order is stable, which is what the index in
// SyclDevice refers to.
std::vector<sycl::device> filtered_devices()
{
    std::vector<sycl::device> gpus;
    for (const auto& d : sycl::device::get_devices()) {
        if (d.is_gpu())
            gpus.push_back(d);
    }
    if (!gpus.empty())
        return gpus;

    std::vector<sycl::device> all;
    for (const auto& d : sycl::device::get_devices())
        all.push_back(d);
    return all;
}

uint32_t random_nonce()
{
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
        v = (v << 8) | uint32_t(std::rand() & 0xff);
    return v;
}

} // namespace

std::vector<SyclDevice> sycl_devices()
{
    std::vector<SyclDevice> out;
    auto devices = filtered_devices();
    for (size_t i = 0; i < devices.size(); ++i) {
        SyclDevice d;
        d.index = uint32_t(i);
        d.name = devices[i].get_info<sycl::info::device::name>();
        try {
            d.vendor = devices[i].get_info<sycl::info::device::vendor>();
        } catch (...) {
        }
        try {
            d.driver = devices[i].get_info<sycl::info::device::driver_version>();
        } catch (...) {
        }
        out.push_back(std::move(d));
    }
    return out;
}

JobNonceTracker::JobNonceTracker(job::Job j)
    : j(std::move(j))
    , remaining(size_t(std::numeric_limits<uint32_t>::max()) + 1)
    , offset(random_nonce())
{
}

std::optional<JobNonceRange> JobNonceTracker::get_job(size_t N)
{
    N = std::min(N, remaining);
    if (N == 0)
        return {};
    remaining -= N;
    const auto start = offset;
    offset += uint32_t(N);
    return JobNonceRange {
        .j { j },
        .offset = start,
        .N = uint32_t(N)
    };
}

struct Sha256tSyclGPUHasher::Impl {
    Sha256tSyclGPUHasher& owner;
    Sha256tSyclHasher& parent;

    sycl::device device;
    sycl::queue queue;

    // Two launches in flight so a result readback overlaps the next kernel.
    struct KernelRunner;
    std::unique_ptr<KernelRunner> runner1;
    std::unique_ptr<KernelRunner> runner2;

    std::mutex m;
    std::condition_variable cv;
    bool shutdown { false };
    std::atomic<bool> active { false };

    // The 32-bit nonce space of the current job. Protected by job_mutex. The
    // shared lock is held for the lifetime of a launch (see CurrentJob).
    std::optional<JobNonceTracker> job;
    std::shared_mutex job_mutex;

    size_t N { 10000000 };
    size_t gpu_sleep_us { 0 };
    size_t work_group { 64 };
    size_t max_results { 1u << 20 };

    HashrateWatcher hashrate_watcher;
    ssize_t prev_hashrate { 0 };

    std::thread worker;

    Impl(Sha256tSyclGPUHasher& owner, Sha256tSyclHasher& parent,
        const SyclDevice& info, double gpuSleepMs)
        : owner(owner)
        , parent(parent)
        , device(filtered_devices().at(info.index))
        , queue(device, sycl::property::queue::in_order {})
    {
        gpu_sleep_us = size_t(std::max(0.0, gpuSleepMs) * 1000.0);
        std::cout << "[" << info.index << "] " << info.name
                  << ": compiling SYCL kernels (first run can take a while)\n"
                  << std::flush;
        runner1 = std::make_unique<KernelRunner>(*this);
        runner2 = std::make_unique<KernelRunner>(*this);
        warmup();
        worker = std::thread([this] { run(); });
    }

    ~Impl()
    {
        {
            std::lock_guard l(m);
            shutdown = true;
        }
        cv.notify_all();
        if (worker.joinable())
            worker.join();
        queue.wait();
        runner1.reset();
        runner2.reset();
    }

    struct Allocator : protected CyclicQueue::Allocator {
        Allocator(CyclicQueue::Allocator a)
            : CyclicQueue::Allocator(std::move(a))
        {
        }
        size_t available() const { return CyclicQueue::Allocator::available(); }
        std::shared_ptr<CyclicQueue::Buffer> allocateElements(size_t elements)
        {
            if (auto allocated = alloc(1 + 2 * elements); allocated)
                return allocated;
            return {};
        }
    };

    Allocator allocator() { return parent.cyclicQueue->allocator(); }

    std::pair<Hashrate, ssize_t> hashrate_locked()
    {
        const ssize_t current = ssize_t(hashrate_watcher.hashrate().val);
        const ssize_t delta = current - prev_hashrate;
        prev_hashrate = current;
        return { Hashrate(size_t(current)), delta };
    }

    std::pair<Hashrate, ssize_t> hashrate()
    {
        std::lock_guard l(m);
        return hashrate_locked();
    }

    // Must be called with job_mutex held (shared or unique).
    std::optional<JobNonceRange> get_worker_range(size_t n)
    {
        if (!job.has_value()) {
            if (auto j = parent.generate_job(); j.has_value())
                job = JobNonceTracker { std::move(*j) };
            else
                return {};
        }
        if (auto jr = job->get_job(n); jr.has_value()) {
            if (job->exhausted())
                job.reset();
            return jr;
        }
        job.reset();
        return {};
    }

    void warmup()
    {
        auto* out = sycl::malloc_device<uint32_t>(1, queue);
        if (!out)
            throw std::runtime_error("SYCL warmup allocation failed");
        std::array<uint8_t, 80> header {};
        const auto mid = sha256t::midstate(header.data());
        sha256t::launch_kernel<true>(queue, mid, 0, 1, 1, 0, 0, out);
        queue.wait();
        sycl::free(out, queue);
    }

    void handle_finished_job(TripleSha::MinedValues mined)
    {
        HashrateDelta delta {};
        {
            std::lock_guard l(m);
            (void)hashrate_watcher.register_hashes(N);
            auto [current, d] = hashrate_locked();
            N = current.val / 20;
            if (N < 1000)
                N = 1000;
            delta = HashrateDelta { d };
        }
        parent.handle_finished_job(std::move(mined), delta);
        try_start();
    }

    void try_start()
    {
        if (!active.load(std::memory_order_acquire))
            return;
        std::lock_guard l(m);
        if (!active.load(std::memory_order_acquire))
            return;
        runner1->try_start();
        runner2->try_start();
        cv.notify_all();
    }

    void reset_start()
    {
        {
            std::unique_lock job_lock(job_mutex);
            job.reset();
        }
        active.store(true, std::memory_order_release);
        cv.notify_all();
    }

    void stop_mining()
    {
        active.store(false, std::memory_order_release);
        cv.notify_all();
        {
            std::unique_lock job_lock(job_mutex);
            job.reset();
        }
        std::lock_guard l(m);
        hashrate_watcher.reset();
        prev_hashrate = 0;
    }

    void run()
    {
        while (true) {
            {
                std::unique_lock l(m);
                cv.wait(l, [&] {
                    return shutdown || active.load() || runner1->has_job() || runner2->has_job();
                });
                if (shutdown)
                    return;
            }

            try {
                if (active.load(std::memory_order_acquire))
                    try_start();
                if (runner1->has_job())
                    runner1->finish();
                if (runner2->has_job())
                    runner2->finish();
            } catch (const std::exception& e) {
                std::cerr << "SYCL device " << owner.deviceIndex << " error: " << e.what() << '\n';
                active.store(false, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
    }

    struct KernelRunner {
        Impl& owner;
        std::mutex m;
        std::atomic<bool> in_flight { false };

        struct CurrentJob {
            JobNonceRange jr;
            std::shared_ptr<CyclicQueue::Buffer> values;
            std::shared_lock<std::shared_mutex> job_lock;
            uint32_t threshold;
        };
        std::optional<CurrentJob> current_job;

        sycl::event copy_event;
        uint32_t* device_results { nullptr };
        uint32_t* host_results { nullptr };
        size_t capacity { 0 };

        explicit KernelRunner(Impl& owner)
            : owner(owner)
        {
            reserve(1u << 16);
        }

        ~KernelRunner()
        {
            if (device_results)
                sycl::free(device_results, owner.queue);
            if (host_results)
                sycl::free(host_results, owner.queue);
        }

        bool has_job() const { return in_flight.load(std::memory_order_acquire); }

        void reserve(size_t results)
        {
            if (results <= capacity)
                return;
            owner.queue.wait();
            if (device_results)
                sycl::free(device_results, owner.queue);
            if (host_results)
                sycl::free(host_results, owner.queue);
            device_results = sycl::malloc_device<uint32_t>(1 + 2 * results, owner.queue);
            host_results = sycl::malloc_host<uint32_t>(1 + 2 * results, owner.queue);
            if (!device_results || !host_results)
                throw std::runtime_error("SYCL result buffer allocation failed");
            capacity = results;
        }

        void try_start()
        {
            if (in_flight.load(std::memory_order_acquire))
                return;
            std::unique_lock l(m);
            if (in_flight.load(std::memory_order_acquire))
                return;

            auto alloc = owner.allocator();
            const size_t max_pairs = alloc.available();
            if (max_pairs == 0)
                return;

            const double fraction = owner.parent.fraction_value();
            if (!(fraction > 0.0))
                return;

            constexpr double safety = 1.005;
            size_t n = owner.N;
            if (n == 0)
                return;
            const double nn = double(max_pairs) / safety / fraction;
            if (double(n) > nn)
                n = size_t(nn);
            if (n == 0)
                return;

            // Hold the job lock for the whole launch. set_work()/stop_mining()
            // take the exclusive lock and wait for in-flight launches.
            std::shared_lock job_lock(owner.job_mutex);
            if (!owner.active.load(std::memory_order_acquire))
                return;

            auto jr = owner.get_worker_range(n);
            if (!jr)
                return;

            size_t M = size_t(double(jr->N) * fraction * safety);
            if (M == 0)
                M = 1;
            if (M > jr->N)
                M = jr->N;
            if (M > owner.max_results)
                M = owner.max_results;

            auto allocated = alloc.allocateElements(M);
            if (!allocated)
                return;

            reserve(M);
            const uint32_t threshold = sha256t::band_upper(M, jr->N);

            // The first 64 header bytes are constant during a nonce sweep.
            std::array<uint8_t, 80> header {};
            const auto hdr = jr->j.header();
            std::memcpy(header.data(), hdr.data(), 76);
            const auto mid = sha256t::midstate(header.data());

            owner.queue.memset(device_results, 0, sizeof(uint32_t));
            sha256t::launch_kernel<true>(owner.queue, mid, jr->offset, jr->N, owner.work_group,
                threshold, uint32_t(M), device_results);
            copy_event = owner.queue.memcpy(host_results, device_results,
                (1 + 2 * M) * sizeof(uint32_t));

            current_job = CurrentJob {
                .jr = std::move(*jr),
                .values = std::move(allocated),
                .job_lock = std::move(job_lock),
                .threshold = threshold
            };
            in_flight.store(true, std::memory_order_release);
        }

        void finish()
        {
            if (!in_flight.load(std::memory_order_acquire))
                return;

            try {
                copy_event.wait();
            } catch (...) {
                std::lock_guard l(m);
                current_job.reset();
                in_flight.store(false, std::memory_order_release);
                throw;
            }

            std::optional<CurrentJob> job;
            {
                std::lock_guard l(m);
                if (!current_job) {
                    in_flight.store(false, std::memory_order_release);
                    return;
                }
                auto& b = *current_job->values;
                const size_t s1 = b.first.size();
                const size_t s2 = b.second.size();
                std::memcpy(b.first.data(), host_results, s1 * sizeof(uint32_t));
                if (s2)
                    std::memcpy(b.second.data(), host_results + s1, s2 * sizeof(uint32_t));
                job = std::move(current_job);
                current_job.reset();
                in_flight.store(false, std::memory_order_release);
            }

            if (job->job_lock.owns_lock())
                job->job_lock.unlock();

            auto mined = TripleSha::MinedValues(
                std::move(job->jr.j), job->threshold, std::move(job->values));
            if (owner.gpu_sleep_us)
                std::this_thread::sleep_for(std::chrono::microseconds(owner.gpu_sleep_us));
            owner.handle_finished_job(std::move(mined));
        }
    };
};

Sha256tSyclGPUHasher::Sha256tSyclGPUHasher(Sha256tSyclHasher& parent,
    const SyclDevice& device, double gpuSleepMs)
    : deviceIndex(device.index)
    , deviceName(device.name)
    , parent(parent)
    , impl(std::make_unique<Impl>(*this, parent, device, gpuSleepMs))
{
}

Sha256tSyclGPUHasher::~Sha256tSyclGPUHasher()
{
    stop_mining();
    impl.reset();
}

std::pair<Hashrate, ssize_t> Sha256tSyclGPUHasher::hashrate()
{
    return impl->hashrate();
}

void Sha256tSyclGPUHasher::try_start()
{
    impl->try_start();
}

void Sha256tSyclGPUHasher::stop_mining()
{
    impl->stop_mining();
}

void Sha256tSyclGPUHasher::reset_start()
{
    impl->reset_start();
}

Sha256tSyclHasher::Sha256tSyclHasher(std::vector<SyclDevice> devices, callback_t callback,
    size_t queuesizeGB, const GpuSleepConfig& gpuSleep)
    : on_mined(std::move(callback))
    , cyclicQueue(std::make_shared<CyclicQueue>(
          [this] { allocation_possible(); },
          std::max<size_t>(1, queuesizeGB) * 1000000000ull / 4ull))
{
    for (auto& d : devices)
        hashers.push_back(std::make_unique<Sha256tSyclGPUHasher>(
            *this, d, gpuSleep.for_device(d.index)));
}

Sha256tSyclHasher::~Sha256tSyclHasher()
{
    stop_mining();
    {
        std::lock_guard l(allocation_mutex);
        shutting_down.store(true);
    }
    hashers.clear();
    cyclicQueue.reset();
}

std::pair<uint64_t, std::vector<std::tuple<uint32_t, std::string, uint64_t>>> Sha256tSyclHasher::hashrates()
{
    std::vector<std::pair<Hashrate, ssize_t>> rates;
    rates.reserve(hashers.size());
    for (auto& h : hashers)
        rates.push_back(h->hashrate());

    std::lock_guard l(m);
    std::vector<std::tuple<uint32_t, std::string, uint64_t>> out;
    out.reserve(hashers.size());
    for (size_t i = 0; i < hashers.size(); ++i) {
        totalHashrate += rates[i].second;
        out.push_back({ hashers[i]->deviceIndex, hashers[i]->deviceName,
            uint64_t(rates[i].first.val) });
    }
    update_fraction_locked();
    const uint64_t total = totalHashrate > 0 ? uint64_t(totalHashrate) : 0;
    return { total, std::move(out) };
}

void Sha256tSyclHasher::stop_mining()
{
    for (auto& h : hashers)
        h->stop_mining();
    std::lock_guard l(m);
    totalHashrate = 0;
}

void Sha256tSyclHasher::update_verushashrate(Hashrate hr)
{
    if (hr.val == 0)
        return;
    std::lock_guard l(m);
    verushashrate = hr;
    update_fraction_locked();
}

void Sha256tSyclHasher::set_work(job::GeneratorArg a)
{
    {
        std::lock_guard l(m);
        std::visit([&](auto& arg) { jobGenerator.from_arg(std::move(arg)); }, a);
    }
    for (auto& h : hashers)
        h->reset_start();
}

void Sha256tSyclHasher::handle_finished_job(TripleSha::MinedValues mined, HashrateDelta hd)
{
    {
        std::lock_guard l(m);
        totalHashrate += hd.delta;
        update_fraction_locked();
    }
    on_mined(std::move(mined));
}

void Sha256tSyclHasher::allocation_possible()
{
    std::lock_guard l(allocation_mutex);
    if (shutting_down.load(std::memory_order_acquire))
        return;
    for (auto& h : hashers)
        h->try_start();
}

std::optional<Sha256tSyclHasher::Job> Sha256tSyclHasher::generate_job()
{
    std::lock_guard l(m);
    return jobGenerator.generate();
}

void Sha256tSyclHasher::update_fraction_locked()
{
    if (!verushashrate)
        return;
    // Until the GPU has a measured rate, keep the conservative fraction that
    // the hasher starts with. Dividing by zero here used to store inf and
    // stall every launch.
    if (totalHashrate <= 0)
        return;

    double value = double(verushashrate->val) / double(totalHashrate);
    if (value > 1.0) {
        using namespace std::chrono_literals;
        static std::optional<clock_type::time_point> last;
        const auto now = clock_type::now();
        if (!last || *last + 10s < now) {
            std::cerr << "CPU candidates outrun the GPUs; "
                         "raise the CPU thread count or lower the GPU load\n";
            last = now;
        }
        value = 1.0;
    }
    if (value <= 0.0)
        return;
    fraction.store(value);
}
