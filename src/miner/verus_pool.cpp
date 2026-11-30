#include "verus_pool.hpp"
#include "block/header/difficulty.hpp"
#include "cpu_rate.hpp"
#include "device_pool.hpp"
#include "helpers.hpp"
#include "log/trace.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cmath>
using namespace std::chrono_literals;

// auto t2 { b.header.target_v2() };
// if (!bisecter) {
//     bisecter = ThresholdBisecter(t2);
//     auto ignoreBelow { bisecter->get_candidate() };
//     for (auto& w : verusWorkers) {
//         w->set_threshold(ignoreBelow, rateIndex);
//     }
// } else {
//     bisecter->set_target(t2);
// }

void VerusPool::push_janus_mined(Verus::Success&& b)
{
    parent.push_janus_mined(std::move(b));
}

void VerusPool::push_event(Event e)
{
    std::lock_guard l(st.m);
    events.push_back(std::move(e));
    st.wakeup = true;
    st.cv.notify_one();
}

VerusPool::VerusPool(MiningCoordinator& parent, SyncTools& st, size_t nWorkers,
    double bandMargin, bool rawFeedback)
    : parent(parent)
    , st(st)
    , allCount(nWorkers)
    , nWorkers(nWorkers)
    , bandMargin(std::isfinite(bandMargin) ? std::clamp(bandMargin, 1.0, 8.0) : 1.0)
    , rawFeedback(rawFeedback)
    , nextCalibration(std::chrono::steady_clock::now() + 10s)
{
    for (size_t i = 0; i < nWorkers; ++i) {
        workers.push_back(std::make_unique<Verus::Worker>(i, *this));
    }
}

std::optional<Verus::WorkerJob> VerusPool::take_calibration_job(size_t workerIndex)
{
    std::lock_guard l(calMutex);
    if (!calibration || workerIndex >= calibration->taken.size())
        return {};
    if (calibration->taken[workerIndex])
        return {};
    calibration->taken[workerIndex] = 1;

    const auto& mined = calibration->job->mined;
    const size_t offset = workerIndex * calibration->chunk;
    if (offset >= mined.size())
        return {};
    const size_t len = std::min(calibration->chunk, mined.size() - offset);
    return Verus::WorkerJob {
        .batches { Verus::CandidateBatch {
            .shared = calibration->job,
            .targetV2 = mined.target(),
            .resultSpans = mined.result_spans(),
            .offset = offset,
            .len = len,
        } },
        .mineProportion = 1.0,
        .total = len,
        .cleanIndex = 0,
        .calibration = true,
    };
}

void VerusPool::calibrate_if_due()
{
    using namespace std::chrono;
    const auto now = steady_clock::now();
    {
        std::lock_guard l(calMutex);
        if (calibration) {
            if (now - calibration->started < 5s)
                return;
            spdlog::warn("CPU rate calibration timed out");
            calibration.reset();
            nextCalibration = now + 5s;
        }
        if (now < nextCalibration)
            return;

        // One slice per worker, about 50 ms of hashing each. The workers keep
        // their normal power state because they are not paused.
        constexpr size_t chunk = 32768;
        auto job = build_cpu_calibration_job(nWorkers * chunk);
        if (!job) {
            nextCalibration = now + 5s;
            return;
        }
        auto state = std::make_shared<CalibrationState>();
        state->job = std::move(job);
        state->chunk = chunk;
        state->taken.assign(nWorkers, 0);
        state->reported.assign(nWorkers, 0);
        state->started = now;
        calibration = std::move(state);
    }
    for (auto& w : workers)
        w->wake_up();
}

void VerusPool::report_calibration(size_t workerIndex, const VerusTiming& timing)
{
    std::optional<Hashrate> measured;
    size_t processed = 0;
    {
        std::lock_guard l(calMutex);
        if (!calibration || workerIndex >= calibration->reported.size())
            return;
        if (calibration->reported[workerIndex])
            return;

        auto ps = timing.per_second();
        if (!ps) {
            calibration->reported[workerIndex] = 1;
            ++calibration->reportedCount;
        } else {
            calibration->reported[workerIndex] = 1;
            ++calibration->reportedCount;
            calibration->rateSum += double(ps->considered.val);
            calibration->processed += timing.processed;
        }

        if (calibration->reportedCount == nWorkers) {
            processed = calibration->processed;
            measured = Hashrate(size_t(calibration->rateSum));
            calibration.reset();
        }
    }

    if (!measured)
        return;
    nextCalibration = std::chrono::steady_clock::now() + 30s;

    if (!rawFeedback) {
        spdlog::info("[CPU/RATE] raw {}/s, margin {:.2f}, raw band not applied (cpu-feedback=valid)",
            measured->format().to_string(), bandMargin);
        return;
    }

    // A band sized exactly at the measured capacity leaves the workers idle
    // between GPU candidate bursts, which costs about half the CPU rate. On
    // a shared-power APU the Janusscore is also maximized at a CPU-heavy
    // operating point, so the band deliberately over-supplies and
    // mine_proportion trims the excess once the queue holds more than about
    // 100 ms of work. --band-margin sets the multiplier.
    const auto band = Hashrate(size_t(double(measured->val) * bandMargin));
    {
        std::unique_lock l(jobMutex);
        jobQueue.set_hashrate(band);
    }
    parent.set_hashrate(band);
    spdlog::info("[CPU/RATE] raw {}/s, margin {:.2f}, band {}/s from {} calibration hashes",
        measured->format().to_string(), bandMargin, band.format().to_string(), processed);
}

void VerusPool::clean(size_t index)
{
    // Keep the original janusminer behavior. The queue is deliberately not
    // cleared here: the backlog keeps every verus worker busy, which is what
    // makes the AllCount rate estimate stable and smooth. Dropping the queue
    // starves workers and makes the GPU band oscillate.
    cleanIndex.store(index);
}

std::pair<Hashrate, std::vector<Hashrate>> VerusPool::hashrates()
{
    size_t total { 0 };
    std::vector<Hashrate> res;
    for (auto& w : workers) {
        auto hr { w->hashrate() };
        total += hr;
        res.push_back(hr);
    }
    return { total, std::move(res) };
};

std::optional<Verus::WorkerJob> VerusPool::pop_job(size_t N)
{
    std::unique_lock l(jobMutex);
    auto job { jobQueue.pop(N) };
    if (!job) {
        if (jobQueue.is_fresh() == false)
            push_event(NoVerusInput {});
    }
    return job;
}

void VerusPool::push_job(Verus::QueuedJob job)
{
    {
        std::unique_lock l(jobMutex);
        jobQueue.push(std::move(job));
    }
    for (auto& w : workers) {
        w->wake_up();
    }
}

void VerusPool::stop_mining()
{
    for (auto& w : workers) {
        w->stop_mining();
    }
};

void VerusPool::handle_event(NoVerusInput&&) {
    // spdlog::warn("NoVerusInput {}", cleanIndex);
    // std::lock_guard l(verus_mutex);
    // if (e.rateIndex != rateIndex)
    //     return;
    // assert(bisecter);
    // bisecter.value().candidate_too_big();

    // set_ignore_below();
};

void VerusPool::handle_event(TraceVerus&& e)
{
    if (e.timing.calibration) {
        report_calibration(e.workerIndex, e.timing);
        return;
    }
    if (e.timing.duration < 20ms) // bad hashrate estimate on too short timings
        return;
    using namespace std::chrono;
    auto ms { duration_cast<milliseconds>(e.timing.duration).count() };
    auto ps { e.timing.per_second() };
    if (ps) {
        auto o = allCount.set_timing(e.workerIndex, ps.value());
        if (o) {
            auto& [fresh, totalPerSecond] = *o;
            trace_log().debug("[VERUS/TRACE] {}, {}/s", ms, totalPerSecond.total.format().to_string());
            verusHashrateEstimator.push_hashrate(totalPerSecond.considered.val);

            // General default: size the band from the actual CPU work, which
            // is the original janusminer behavior. Raw feedback is an explicit
            // shared-power APU tuning mode.
            if (!rawFeedback) {
                const auto fed = Hashrate(
                    size_t(double(totalPerSecond.considered.val) * bandMargin));
                std::unique_lock l(jobMutex);
                jobQueue.set_hashrate(fed);
                parent.set_hashrate(fed);
            }
        }
    }
}

void VerusPool::process()
{
    decltype(events) ev;
    {
        std::lock_guard l(st.m);
        ev = std::move(events);
    }
    for (auto& e : ev) {
        std::visit([&](auto&& e) {
            handle_event(std::move(e));
        },
            std::move(e));
    }
};
