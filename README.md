# janusminer-sycl

A Janushash miner for Warthog with the sha256t GPU half implemented in SYCL
through AdaptiveCpp instead of OpenCL. The CPU verus half, the node RPC client,
the stratum client, the candidate queue and the submission path are the same
functionality as [janusminer](https://github.com/CoinFuMasterShifu/janusminer).

The project is a standalone meson project. It is not wired into
`janusminer` and it does not modify it.

## Run a portable release

Download the archive for your OS and extract the whole directory. Each archive
contains the miner, the kernel benchmark, and the AdaptiveCpp runtime, LLVM
tools and device bitcode needed for first-run JIT compilation. The host needs
an x86-64 CPU with SSE4.2, AVX, AES-NI and PCLMULQDQ for Verus hashing, and
a compatible vendor driver for GPU mining. [GitHub Releases](https://github.com/CoinFuMasterShifu/janusminer-sycl/releases)

| Archive | Included SYCL backends |
| --- | --- |
| `janusminer-sycl-linux-x86_64.tar.gz` | NVIDIA CUDA 12, AMD HIP (ROCm 6.3), OpenCL and OpenMP CPU. CI tests on Debian 12. |
| `janusminer-sycl-windows-x86_64.zip` | NVIDIA CUDA 12 and OpenMP CPU. CI tests on Windows Server 2022. |

The Linux OpenCL backend needs a vendor OpenCL driver with SPIR-V ingestion
and compatible unified memory support. The Linux launchers locate libraries
relative to the extracted directory. Keep the directory together when moving it.

From inside the extracted directory, run the standalone SYCL runtime check and then
start the miner with your own pool details.

```sh
./sycl-jit-check
./janusminer-sycl -u USER --password PASS -h POOL_HOST -p POOL_PORT
```

```powershell
.\sycl-jit-check.exe
.\janusminer-sycl.exe -u USER --password PASS -h POOL_HOST -p POOL_PORT
```

The runtime check prints the device it used. AdaptiveCpp can use the CPU when no
compatible GPU is visible. To mine directly to a node, use `-a WALLETADDRESS`
in place of the pool credentials and supply the node host and port.

## Release builds

The **Portable miner** workflow builds archives on pull requests, pushes to
`master`, and manual runs. A pushed `v*` tag publishes both verified archives
and `SHA256SUMS` to a GitHub Release. The version printed by the miner comes
from `meson.build`. [Release workflow](.github/workflows/release.yml)

Linux uses the pinned AdaptiveCpp 25.10 / LLVM 19 conda-forge build. Windows
uses the most recent successful upstream AdaptiveCpp/LLVM 20 Windows build on
`develop`. CI verifies the SDK archive against GitHub's artifact digest. Each
miner archive includes its toolchain identity in `runtime-packages.txt` and
redistribution notices in `licenses/`.

To reproduce the Linux package with micromamba from the repository root, run

```sh
CONDA_OVERRIDE_CUDA=12.9 micromamba create -y -f packaging/linux-environment.yml
micromamba run -n janus-build meson setup build --buildtype=release -Dsycl_target=generic
micromamba run -n janus-build meson compile -C build janusminer-sycl gpu-bench sycl-jit-check
micromamba run -n janus-build python packaging/package.py build dist
```

The workflow includes the Windows SDK and vcpkg setup. GitHub Actions compiles
and packages the miner and its benchmark. The only application it runs from the
archive is `sycl-jit-check`, which increments one integer from 41 to 42 on the
OpenMP CPU backend. The check starts with an empty JIT cache and verifies that
AdaptiveCpp wrote a compiled kernel. On your own GPU, use
`python packaging/smoke.py ARCHIVE --backend cuda` to run the same arithmetic
check on NVIDIA. The Linux archive also accepts `hip` and `ocl`.

## What is different

The OpenCL hasher (`kernel.cl`, `cl_helper.hpp`, `opencl_hasher.*`) is replaced
by `src/miner/sycl/`:

- `sha256t.hpp` is plain C++20: K, IV, midstate, two fully unrolled round
  schedules, and `sha256t_h0<Use64>(midstate, nonce)`.
- `sycl_hasher.cpp` is compiled by `acpp`. It owns one `sycl::queue` per device,
  fills the same `CyclicQueue::Buffer` as the OpenCL version, and keeps two
  launches in flight per device.
- `sycl_hasher.hpp` is host-safe. It contains no SYCL types, so the rest of the
  miner is built with the normal host compiler.

The data path is intentionally the same as janusminer:

```
SYCL device worker (one thread and queue per device)
  -> sha256t kernel
  -> band [c, c + (2^32 - c) * M / N)
  -> device result buffer (nonce, first hash word)
  -> CyclicQueue::Buffer
  -> TripleSha::MinedValues
  -> Verus::JobQueue
  -> CPU verus workers (JanusMinerOpt)
  -> node /chain/append or stratum mining.submit
```

The cyclic buffer, `MinedValues`, the verus candidate batches, the watermark
throttle (`JobQueue::mine_proportion`), the janusscore display and the dev fee
behaviour are retained from janusminer. The replacement is the GPU layer, not
the mining policy.

### Source-level improvements over the OpenCL kernel

1. **Midstate hoisting.** The first 64 header bytes never change during a nonce
   sweep. They are hashed once on the host (one compression), and the kernel
   does only the remaining three compressions. The OpenCL kernel recomputed all
   four for every nonce.
2. **Two round schedules.** The 16-word circular window keeps fewer live
   words; the 64-word schedule exposes more independent work. Both are
   implemented, and `gpu-bench` can compare them on the target device. The
   miner defaults to the 64-word schedule because it tends to produce fewer
   dependency stalls in the generated code.
3. **No OpenCL buffer plumbing.** The header and midstate are kernel arguments,
   not a device buffer. Only the result buffer is a USM allocation.
4. **Multiple devices.** One `Sha256tSyclGPUHasher` per device, each with its own
   queue, nonce tracker and two in-flight launches. `--gpus 0,2` selects SYCL
   device indices, exactly as `--gpus` selected OpenCL device indices before.
5. **Original verus feedback retained.** The `AllCount` / `TraceVerus` rate
   estimator, the `per_second` thresholds and the `JobQueue` backlog are kept
   exactly as in janusminer. That combination is what keeps the CPU rate
   estimate smooth. Clearing the queue on a clean job, or replacing the
   estimator with a per-worker wall-clock rate, made the GPU threshold
   oscillate and was removed.
6. **No zero batch.** The adaptive verus batch size is clamped to at least one
   candidate. A batch in which every candidate was filtered could otherwise
   set it to zero.
7. **Clean jobs do not clear the queue.** This matches janusminer. The backlog
   keeps every worker feeding the all-workers rate estimate. The trade-off is
   that stale candidates are processed exactly as in the original miner; a
   real pool rejects their submissions, so both miners include some invalid
   work in the displayed Janusscore.

## Build

Prerequisites:

- Linux, gcc 11 or newer, meson, ninja
- AdaptiveCpp with the `generic` target and a working backend for the GPU
- the `acpp` driver on `PATH`
- spdlog and its fmt dependency are downloaded by Meson wrapdb on the first
  setup. The build needs network access then, or a populated
  `subprojects/packagecache`.

```bash
meson setup build --buildtype=release
meson compile -C build
```

The top-level `meson.build` locates `acpp` and reads its installation root for
the runtime library path. Only `src/miner/sycl/sycl_hasher.cpp` is compiled by
AdaptiveCpp. Everything else uses the host compiler.

To target a specific device instead of the portable generic target:

```bash
meson setup build -Dsycl_target=hip:gfx<arch>
# or
meson setup build -Dsycl_target=cuda:sm_<arch>
```

Run the miner:

```bash
./build/src/miner/janusminer-sycl -a WALLETADDRESS -h NODE_HOST -p NODE_PORT
./build/src/miner/janusminer-sycl -u USER --password PASS -h POOL_HOST -p POOL_PORT
```

Useful options:

| option | meaning |
|---|---|
| `--gpus 0,2` | SYCL device indices to use, default all |
| `--gpus 0:5,2` | device indices with an optional GPU duty sleep in ms, see Tuning |
| `--cpu-feedback valid\|raw` | band feedback, default valid; raw for shared-power APU tuning |
| `--band-margin N` | band multiplier, default 1.0 |
| `-t N` | CPU verus threads, 0 uses hardware concurrency |
| `-q N` | cyclic candidate queue size in GB, default 4 |
| `-a ADDRESS` | mine directly to a node |
| `-u USER` | enable stratum |
| `--help` | full option list |

The device list is printed at startup:

```
SYCL devices detected:
[0]: <device name> (<vendor>, driver <version>)
```

## CPU-only benchmark

The CPU verus path has a standalone benchmark. It builds one synthetic hard
Stratum job and runs `JanusMinerOpt` over a cyclic candidate buffer with N
threads. It links the same `verusopt` library and flags as the miner.

```bash
./build/src/miner/cpu-bench 1
./build/src/miner/cpu-bench 8
```

Use the thread count you plan to mine with. The benchmark runs with the GPU
idle, so its rate is a ceiling. Under GPU mining, shared power and thermal
limits can reduce the CPU rate; the live `[CPU/RATE]` line is the in-mining
number.

On a test pool with a very easy target, `JanusMinerOpt` returns at the first
share and the displayed rate covers only the candidates up to that share. Use a
hard target for CPU measurements.

## CPU rate calibration

There are two CPU rates:

- **raw capacity**: verus hashes per second the CPU can sustain at the current
  power state;
- **pool-valid rate**: candidates that survived the target and
  `scaled_threshold`. This is what the CPU display and the share path use.

The general default is the original janusminer behavior: `--cpu-feedback valid`
sizes the GPU band from the pool-valid rate. The CPU is never fed more
candidates than it actually hashes, so the loop self-regulates on both discrete
GPUs and shared-power APUs.

The pool-valid rate can look misleadingly low on a test pool with a very high
share rate. When a share is found, `JanusMinerOpt` returns early and the rest of
the popped batch is discarded, so the measured rate drops. On a real pool
shares are rare and the valid rate is a good signal.

The miner also measures raw capacity with a calibration job. Every 30 seconds it
builds a synthetic job whose candidates all pass `scaled_threshold`, gives each
worker a 32768-candidate slice outside the real queue, and sums the reported
`processed / duration`. The workers are not paused, so the measurement runs in
the normal mining power state. The result is logged in the `[CPU/RATE]` line.

With `--cpu-feedback raw`, the band is sized from that raw capacity times
`--band-margin` instead. This mode is for shared-power APUs, where the faster
GPU can take package power and the valid rate settles low, and for diagnostics.
It is not the general default.

```
valid feedback (default): band = valid_cpu_rate * band_margin
raw feedback:             band = raw_capacity   * band_margin
```

The default margin is 1.0 and the accepted range is 1.0 to 8.0. In valid mode a
margin above 1.0 over-supplies the CPU and can help with burst buffering. In raw
mode, 1.0 is exact capacity; 2 to 3 is the shared-power APU tuning range.

## Tuning

### Band margin

Two effects make a margin larger than 1.0 useful.

**Burst buffering.** The GPU delivers candidates in result buffers, not as a
smooth stream. At a margin of 1.0, one buffer contains about one launch
interval of CPU work, so jitter can empty the queue. The per-worker batch size
adapts toward a fixed target, so the queue should hold at least one batch
round. A margin above 1.0 provides that backlog.

**Power split.** On a shared-power APU the CPU capacity depends on how hard the
CPU is working. At a small margin the CPU is underloaded, the GPU takes the
package power and runs faster, and the CPU runs slower. The calibration then
measures that lower capacity, and the band stays small. The 3x margin makes the
CPU the bottleneck, shifts power to the CPU, and raises its capacity. Janushash
weights CPU work heavily, so the score rises even though the GPU rate falls.

A margin above 1.0 builds a backlog so the workers have candidates while the
GPU is between result buffers. The cost is CPU scan work for candidates that
are filtered out. The right value depends on the launch shape, the CPU batch
size and the power budget of the device. Start at 1.0 and raise it only while
the Janusscore improves.

Above a certain point the internal `max_results` cap of 1M candidate pairs per
launch clips the band, so a larger requested margin does not produce a larger
effective band. The cap also bounds the result buffer, the device-to-host copy
and the CPU scan rate. Check the memory bandwidth and the copy cost on the
target device.

A test pool with a very high share rate is not representative: each share
truncates a batch, so the pool-valid rate looks low. Use a pool with a normal
share rate when tuning. Valid feedback is the general default; raw feedback is
an option for shared-power APUs.

Tuning procedure:

1. Start with the general defaults: `--cpu-feedback valid --band-margin 1.0`
   and no GPU sleep. This works on discrete GPUs and is the baseline on APUs.
2. On a discrete GPU, leave the GPU sleep at 0. If the CPU is well below the
   raw calibration, try `--band-margin 1.1` to `1.3` in valid mode for burst
   buffering.
3. On a shared-power APU, if the GPU runs fast and the CPU rate is low, try
   `--cpu-feedback raw --band-margin 2` to `3`, and/or a per-GPU sleep such as
   `--gpus=0:5`.
4. Watch the `[CPU/RATE]` line. In raw mode it prints the raw measurement, the
   margin and the resulting band. In valid mode it prints the raw measurement
   and says that the band is not applied.
5. Compare runs one step at a time and interleave them, because the integrated
   GPU drifts with temperature.

### GPU duty-cycle sleep

`--gpus` accepts an optional sleep in milliseconds after each device index:

```bash
--gpus=0            # device 0, no sleep
--gpus=0:5          # device 0, 5 ms after each finished launch
--gpus=0:5,1:0      # two devices with different duty cycles
--gpus=0:5ms,1:0ms  # the ms suffix is optional
```

The hasher thread waits after each finished GPU launch. This lowers the GPU
duty cycle and moves package power to the CPU. On a shared-power APU such as a
BC-250, that can raise the Janusscore even though the raw GPU rate falls,
because Janushash weights CPU work heavily.

Try `--gpus=0:5` on a BC-250-class shared-power system as a starting point.
Watch `Total hashrate (GPU)`, `Total hashrate (CPU)` and `Janusscore`; keep the
value only if the score rises. Too much sleep drops the GPU below its efficient
point and lowers the score. On a discrete GPU with independent power, leave it
at 0.

The sleep is static for the whole run, not adaptive. Retune it when the thermal
state or the workload changes. It is a duty-cycle throttle, not an autotuner.

### Threads, devices and queue

- `-t N`: use the number of physical cores, not logical threads. Oversubscribing
  hurts both the CPU and the GPU.
- `--gpus`: select devices by index. The list is printed at startup. Attach a
  per-device duty sleep with `index:ms`.
- `-q N`: cyclic candidate queue size in GB, default 4. Increase it only if the
  queue allocation fails. The candidate band is normally much smaller.

## CPU-side candidate filtering

The GPU band is deliberately a superset of the work the CPU can do. The worker
filters each candidate before any verus hash:

```cpp
res.total += 1;
if (hashStart > threshold)
    continue;              // dropped here, no verus hash
res.processed += 1;
... verusclhash ...
```

- `res.total` counts candidates scanned.
- `res.processed` counts candidates that receive a verus hash.
- `threshold` is `scaled_threshold(mine_proportion)`.
- `mine_proportion` comes from the queue watermark:
  `min(1, band_rate / (10 * watermark))`. If the queue holds more than about
  100 ms of band work, it falls below 1.

The filter is a threshold on `h0`, so the CPU keeps the lowest values, not a
random subset. At steady state the CPU consumes its whole selected sub-band, so
`d * band` is the CPU hashed rate `v`. The hashed band is therefore:

```
hashed band = d * band = v / s
```

For raw feedback, `band = raw_capacity * margin`, so `d * margin = 1`. For
valid feedback, `band = valid_cpu_rate * margin`. In both cases the hashed band
is `v/s`, which is exactly the band the Janusscore formula assumes:

```
J = (10/3) * s * ((c + v/s)^0.3 - c^0.3)
```

The upper part of a wide GPU band is filtered out before the verus hash and can
never become a share. The candidates that are hashed are still the ones close
to the minimum `c`, so the margin does not degrade sha256t quality. It only
costs GPU result writes and CPU scan time.

## First run and the JIT cache

With `--acpp-targets=generic` AdaptiveCpp JIT-compiles the kernel on the first
launch. The first process run prints

```
kernel_cache: This application run has resulted in new binaries being JIT-compiled.
```

The first run can take several seconds or longer, depending on the device and
compiler. The second run reuses the on-disk cache and starts immediately. The warning is
expected on a fresh cache and is not an error.

## Benchmarking

The project includes two benchmarks. They report numbers for the target
hardware; no results are baked into the source or the documentation.

`gpu-bench` runs the miner's exact selection kernel on a synthetic header. It
warms the GPU for a configurable time and reports the best and median of N
launches. It supports schedule, workgroup, hashes per work item, result
aggregation, exact-grid and hit-density options.

```bash
./build/src/miner/gpu-bench --schedule 64 --workgroup 64 --warmup 3 --runs 15
./build/src/miner/gpu-bench --schedule 16 --hashes 2 --grouped --exact
```

`cpu-bench` measures the raw verus path with N threads, as described above.

For the full miner, run against a pool and compare `Total hashrate (GPU)`,
`Total hashrate (CPU)` and `Janusscore`. Interleave A/B runs and let the device
cool between long campaigns, because integrated GPUs and shared-power APUs can
drift with temperature. A single run is not enough to rank two configurations.

The default kernel uses one hash per work item, the 64-word schedule and
workgroup 64. Other shapes are available through the `gpu-bench` options and the
compile-time templates in `sha256t_kernel.hpp`. Benchmark them on the target
device and under the CPU load you plan to use; the power balance can change the
ranking.

Correctness:

- the device `sha256t_h0` agrees with the host for the headers used by
  `miner/sha256t-demo`;
- both schedules agree with the host;
- the full miner connects to a stratum pool, receives `mining.notify`, produces
  candidates, runs the CPU verus check, and submits accepted candidates.

## Files

```
meson.build                     project, acpp discovery, target option
meson_options.txt               sycl_target
thirdparty/                     asio, nlohmann json, cpp-httplib, trezor-crypto
subprojects/spdlog.wrap         spdlog fetched by Meson wrapdb
src/shared/                     block, header, address, verushash, hex
src/miner/
  main.cpp                      CLI and mode selection
  device_pool.*                 MiningCoordinator: node/stratum, verus pool, submission
  mining_config.hpp             per-device GPU duty sleep
  sycl/
    sha256t.hpp                 midstate and the two round schedules
    sha256t_kernel.hpp          selection kernel and launch shapes
    sycl_hasher.hpp             host-safe hasher interface
    sycl_hasher.cpp             SYCL queues, cyclic buffer, band
  gpu_bench.cpp                 isolated GPU kernel benchmark
  cpu_rate.*                    raw verus capacity measurement and calibration job
  cyclic_queue.hpp              the proven cyclic candidate buffer
  mined_values.hpp              job + threshold + buffer view
  cpu/                          verus worker, job queue, timing
  verusopt/                     JanusMinerOpt verus hash
  stratum/                      stratum protocol
  api_call.*                    node RPC client
  start_sycl_miner.cpp          device enumeration and selection
```

## License and credits

The miner logic, the verus CPU implementation, the stratum client and the
cyclic buffer come from janusminer by CoinFuMasterShifu, Pumbaa, Timon and
Rafiki, MIT licensed. The SYCL sha256t layer is a new implementation. See
`LICENSE`.
