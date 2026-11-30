#pragma once

// The sha256t selection kernel and its launch helper.
//
// This lives in a header so both the miner and the standalone gpu-bench target
// compile the exact same kernel. The template parameters select the message
// schedule and the launch shape, so the benchmark can A/B them without touching
// the miner. The miner uses the defaults, which are the committed shape.

#include "sycl/sha256t.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace sha256t {

// Upper bound of the miner's selection band:
//   [c, c + (2^32 - c) * M / N)
// M is the number of expected candidates, N the number of hashes in the range.
inline uint32_t band_upper(size_t M, size_t N)
{
    const uint64_t c = C_BAND_FLOOR;
    const uint64_t range = 0xffffffffull - c;
    if (N == 0 || M >= N)
        return 0xffffffffu;
    return uint32_t(c + (range * uint64_t(M)) / uint64_t(N));
}

// Launch shape knobs. The defaults are one hash per work item, direct global
// result writes and a tail guard, which is what a nonce range that is not a
// multiple of the grid needs.
struct OneHashPerItem {
    static constexpr int hashes_per_item = 1;
    static constexpr bool group_results = false;
    static constexpr bool exact_grid = false;
};

template <int Hashes>
struct HashesPerItem {
    static constexpr int hashes_per_item = Hashes;
    static constexpr bool group_results = false;
    static constexpr bool exact_grid = false;
};

template <bool GroupResults>
struct GroupedResults {
    static constexpr int hashes_per_item = 1;
    static constexpr bool group_results = GroupResults;
    static constexpr bool exact_grid = false;
};

struct ExactGrid {
    static constexpr int hashes_per_item = 1;
    static constexpr bool group_results = false;
    static constexpr bool exact_grid = true;
};

template <bool Use64, class Shape = OneHashPerItem>
void launch_kernel(sycl::queue& q, const Midstate& mid, uint32_t base,
    size_t n, size_t work_group, uint32_t threshold, uint32_t max_results,
    uint32_t* out)
{
    constexpr int hashes = Shape::hashes_per_item;
    const size_t items = (n + hashes - 1) / hashes;
    const size_t global = ((items + work_group - 1) / work_group) * work_group;

    // With an exact grid every launched item covers a valid nonce, so the
    // per-item tail guard can be skipped.
    const bool exact = Shape::exact_grid && (items % work_group == 0);

    if constexpr (Shape::group_results) {
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> count(1, h);
            sycl::local_accessor<uint32_t, 1> local(2 * work_group * hashes, h);
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
                [=](sycl::nd_item<1> item) {
                    if (item.get_local_id(0) == 0)
                        count[0] = 0;
                    item.barrier(sycl::access::fence_space::local_space);

                    const size_t gid = item.get_global_id(0);
                    for (int j = 0; j < hashes; ++j) {
                        const size_t idx = gid + size_t(j) * global;
                        if (idx >= n)
                            continue;
                        const uint32_t nonce = base + uint32_t(idx);
                        const uint32_t h0 = sha256t_h0<Use64>(mid, nonce);
                        if (h0 < C_BAND_FLOOR || h0 >= threshold)
                            continue;
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
                            lc(count[0]);
                        const uint32_t pos = lc.fetch_add(1);
                        if (pos < work_group * hashes) {
                            local[2 * pos] = nonce;
                            local[2 * pos + 1] = h0;
                        }
                    }
                    item.barrier(sycl::access::fence_space::local_space);

                    if (item.get_local_id(0) != 0)
                        return;
                    const uint32_t found = count[0];
                    if (found == 0)
                        return;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                        sycl::memory_scope::device,
                        sycl::access::address_space::global_space>
                        counter(*out);
                    const uint32_t pos = counter.fetch_add(found);
                    for (uint32_t k = 0; k < found; ++k) {
                        const uint32_t dst = pos + k;
                        if (dst >= max_results)
                            break;
                        out[1 + 2 * dst] = local[2 * k];
                        out[2 + 2 * dst] = local[2 * k + 1];
                    }
                });
        });
    } else {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(work_group)),
                [=](sycl::nd_item<1> item) {
                    const size_t gid = item.get_global_id(0);

                    for (int j = 0; j < hashes; ++j) {
                        const size_t idx = gid + size_t(j) * global;
                        if (!exact && idx >= n)
                            continue;
                        const uint32_t nonce = base + uint32_t(idx);
                        const uint32_t h0 = sha256t_h0<Use64>(mid, nonce);
                        if (h0 < C_BAND_FLOOR || h0 >= threshold)
                            continue;
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
                            counter(*out);
                        const uint32_t pos = counter.fetch_add(1);
                        if (pos < max_results) {
                            out[1 + 2 * pos] = nonce;
                            out[2 + 2 * pos] = h0;
                        }
                    }
                });
        });
    }
}

} // namespace sha256t
