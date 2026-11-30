#pragma once

// sha256t as used by Warthog's Janushash: SHA256(SHA256(SHA256(header80))).
//
// The 80-byte header layout is defined in
// core/defi/src/shared/src/block/header/view.hpp:
//
//   bytes  0..31  prevhash
//   bytes 32..35  target
//   bytes 36..67  merkleroot
//   bytes 68..71  version
//   bytes 72..75  timestamp
//   bytes 76..79  nonce
//
// The nonce is the last four bytes, so the first 64-byte compression is constant
// during a nonce sweep. Hoisting it into a host-side midstate makes one sha256t
// cost three compressions instead of four.
//
// Two round schedules are provided:
//
//   compress_64  full 64-word schedule, fully unrolled
//   compress_16  16-word circular window, fully unrolled
//
// The best schedule depends on the launch shape and the power budget. The
// 64-word schedule is the default because it tends to produce fewer dependency
// stalls in the generated code. The 16-word window uses fewer live words. Both
// are kept so they can be compared on the target device.
//
// Plain C++20, no SYCL types. The same code runs on the host and in the device
// kernel.

#include <bit>
#include <cstddef>
#include <cstdint>

namespace sha256t {

inline constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

inline constexpr uint32_t IV[8] = {
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
};

// The node rejects sha256t values below c = 0.005: the high 32 bits of the
// digest read as a fraction of 2^32. Same value as c_constant.hpp in
// janusminer (0x147ae14).
inline constexpr uint32_t C_BAND_FLOOR = 0x147ae14u;

inline uint32_t rotr(uint32_t x, int n)
{
    return std::rotr(x, n);
}

// (a & c) | (b & ~c), a single BFI/bitselect instruction on AMD.
inline uint32_t bitselect(uint32_t a, uint32_t b, uint32_t c)
{
    return (a & c) | (b & ~c);
}

inline uint32_t be32(const uint8_t* p)
{
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16)
        | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

inline void round(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    uint32_t& e, uint32_t& f, uint32_t& g, uint32_t& h,
    uint32_t w, uint32_t k)
{
    const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t ch = bitselect(f, g, e);
    const uint32_t t1 = h + s1 + ch + k + w;
    const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t maj = bitselect(b, a, a ^ c);
    const uint32_t t2 = s0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
}

// Full 64-word message schedule. More ILP than the circular window, at the
// cost of registers.
inline void compress_64(uint32_t h[8], const uint32_t in[16])
{
    uint32_t w[64];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        w[i] = in[i];
#pragma unroll
    for (int i = 16; i < 64; ++i) {
        const uint32_t x15 = w[i - 15];
        const uint32_t x2 = w[i - 2];
        const uint32_t s0 = rotr(x15, 7) ^ rotr(x15, 18) ^ (x15 >> 3);
        const uint32_t s1 = rotr(x2, 17) ^ rotr(x2, 19) ^ (x2 >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

#pragma unroll
    for (int i = 0; i < 64; ++i)
        round(a, b, c, d, e, f, g, hh, w[i], K[i]);

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

// 16-word circular schedule window. Saves 48 live words.
inline void compress_16(uint32_t h[8], const uint32_t in[16])
{
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        w[i] = in[i];

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];

#pragma unroll
    for (int i = 0; i < 16; ++i)
        round(a, b, c, d, e, f, g, hh, w[i], K[i]);

#pragma unroll
    for (int i = 16; i < 64; ++i) {
        const int idx = i & 15;
        const uint32_t x15 = w[(i - 15) & 15];
        const uint32_t x2 = w[(i - 2) & 15];
        const uint32_t s0 = rotr(x15, 7) ^ rotr(x15, 18) ^ (x15 >> 3);
        const uint32_t s1 = rotr(x2, 17) ^ rotr(x2, 19) ^ (x2 >> 10);
        w[idx] = w[idx] + s0 + w[(i - 7) & 15] + s1;
        round(a, b, c, d, e, f, g, hh, w[idx], K[i]);
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

// Chaining value after the first 64 header bytes, plus the three header words
// that sit in front of the nonce in the second block.
struct Midstate {
    uint32_t s[8];
    uint32_t w[3];
};

inline Midstate midstate(const uint8_t header[80])
{
    Midstate m;
    uint32_t w[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        w[i] = be32(header + 4 * i);
    for (int i = 0; i < 8; ++i)
        m.s[i] = IV[i];
    compress_64(m.s, w);
#pragma unroll
    for (int i = 0; i < 3; ++i)
        m.w[i] = be32(header + 64 + 4 * i);
    return m;
}

// Three remaining compressions. Template parameter selects the schedule.
template <bool Use64>
inline void sha256t_state(const Midstate& mid, uint32_t nonce, uint32_t out[8])
{
    uint32_t h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        h[i] = mid.s[i];

    // Block 2: header bytes 64..75, the nonce, then padding for 640 bits.
    uint32_t w[16] = {
        mid.w[0], mid.w[1], mid.w[2], nonce,
        0x80000000u, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 640u
    };
    if constexpr (Use64)
        compress_64(h, w);
    else
        compress_16(h, w);

    // Second SHA-256 over the 32-byte digest, plus padding for 256 bits.
    uint32_t m[16] = {
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7],
        0x80000000u, 0, 0, 0, 0, 0, 0, 256u
    };
#pragma unroll
    for (int i = 0; i < 8; ++i)
        h[i] = IV[i];
    if constexpr (Use64)
        compress_64(h, m);
    else
        compress_16(h, m);

    // Third SHA-256.
#pragma unroll
    for (int i = 0; i < 8; ++i)
        m[i] = h[i];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        h[i] = IV[i];
    if constexpr (Use64)
        compress_64(h, m);
    else
        compress_16(h, m);

#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[i] = h[i];
}

// Only the first digest word is needed for the selection band.
template <bool Use64>
inline uint32_t sha256t_h0(const Midstate& mid, uint32_t nonce)
{
    uint32_t h[8];
    sha256t_state<Use64>(mid, nonce, h);
    return h[0];
}

} // namespace sha256t
