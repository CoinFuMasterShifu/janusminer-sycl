#include "cpu_rate.hpp"

#include "cyclic_queue.hpp"
#include "job.hpp"
#include "mined_values.hpp"
#include "stratum/job.hpp"
#include "verusopt/verus_clhash_opt.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

namespace {

// Synthetic job whose candidates all pass scaled_threshold, so processed ==
// total. The target is effectively infinite: no candidate can be a share.
std::shared_ptr<Verus::QueuedJob> make_job(size_t candidates)
{
    auto difficulty = std::make_shared<std::atomic<double>>(1e30);
    auto extranonce = std::make_shared<std::atomic<uint32_t>>(0);
    StratumJobDataBase base {
        ._difficulty = difficulty,
        ._extranonce = extranonce,
        .cleanIndex = 0,
        .connectionId = 0,
    };

    stratum::Mining_Notify notify;
    notify.jobId = "cpu-rate";
    notify.prevHash.fill(0x11);
    notify.merklePrefix.assign(32, 0x22);
    notify.nversion = { 0, 0, 0, 1 };
    notify.nbits = { 0x1d, 0x00, 0xff, 0xff };
    notify.ntime = { 0x5f, 0x5e, 0x10, 0x00 };
    notify.clean = true;

    stratum::Subscription subscription;
    subscription.extranonce1.assign(4, 0xaa);
    subscription.extranonce2size = 4;

    StratumGeneratorArgs args { base, notify, subscription };
    job::Generator generator(std::move(args));
    auto generated = generator.generate();
    if (!generated.has_value())
        return {};

    auto queue = std::make_shared<CyclicQueue>([] {}, 1 + 2 * candidates + 2);
    auto allocator = queue->allocator();
    auto buffer = allocator.alloc(1 + 2 * candidates);
    if (!buffer)
        return {};

    buffer->first[0] = uint32_t(candidates);
    for (size_t i = 0; i < candidates; ++i) {
        buffer->first[1 + 2 * i] = uint32_t(i);
        buffer->first[2 + 2 * i] = 0x80000000u;
    }

    TripleSha::MinedValues mined(std::move(*generated), 0xFFFFFFFFu, buffer);
    return std::make_shared<Verus::QueuedJob>(
        Verus::QueuedJob { .mined = std::move(mined) });
}

} // namespace

std::shared_ptr<Verus::QueuedJob> build_cpu_calibration_job(size_t candidates)
{
    if (candidates == 0)
        return {};
    return make_job(candidates);
}

CpuRateMeasurement measure_cpu_rate(size_t threads, size_t candidates_per_thread)
{
    CpuRateMeasurement out;
    threads = std::max<size_t>(1, threads);
    const size_t candidates = std::max<size_t>(1, candidates_per_thread);

    auto queued = make_job(candidates);
    if (!queued)
        return out;

    Verus::CandidateBatch batch {
        .shared = queued,
        .targetV2 = queued->mined.target(),
        .resultSpans = queued->mined.result_spans(),
        .offset = 0,
        .len = candidates,
    };
    Verus::WorkerJob job {
        .batches = { batch },
        .mineProportion = 1.0,
        .total = candidates,
        .cleanIndex = 0,
    };
    // Small warmup batch: pays the per-instance key setup and header hashing
    // outside the measured interval. Without it the probe under-reports the
    // sustained rate, especially with a cool key cache.
    Verus::CandidateBatch warmup_batch = batch;
    warmup_batch.len = std::min<size_t>(4096, candidates);
    Verus::WorkerJob warmup_job {
        .batches = { warmup_batch },
        .mineProportion = 1.0,
        .total = warmup_batch.len,
        .cleanIndex = 0,
    };

    out.total = uint64_t(threads) * candidates;
    std::atomic<uint64_t> processed { 0 };
    std::atomic<uint32_t> ready { 0 };
    std::atomic<bool> go { false };
    std::vector<std::thread> workers;
    workers.reserve(threads);

    for (size_t i = 0; i < threads; ++i) {
        workers.emplace_back([&] {
            Verus::JanusMinerOpt miner;
            (void)miner.mine(warmup_job);
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            auto result = miner.mine(job);
            processed.fetch_add(uint64_t(result.processed), std::memory_order_relaxed);
        });
    }

    while (ready.load(std::memory_order_acquire) != threads) {
    }
    const auto start = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);
    for (auto& worker : workers)
        worker.join();
    const auto end = std::chrono::steady_clock::now();

    out.ok = true;
    out.seconds = std::chrono::duration<double>(end - start).count();
    out.processed = processed.load(std::memory_order_relaxed);
    return out;
}
