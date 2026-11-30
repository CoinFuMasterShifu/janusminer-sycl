spdlog_dep = dependency('spdlog')

# The verus CPU hash is tuned for x86-64 with SSE/AVX/AES/PCLMUL.
verusoptlib = static_library('verusopt',
  ['verusopt/verus_clhash_opt.cpp'],
  cpp_args : [
    '-mpclmul', '-msse4', '-msse4.1', '-msse4.2', '-mssse3', '-mavx', '-maes', '-O3',
  ],
  include_directories : [
    include_wh, include_json, include_httplib, include_trezorcrypto,
  ],
  dependencies: [spdlog_dep],
)

# CPU-only verus benchmark. It links the same verusopt library and the same
# flags as the miner, so it shows the raw CPU hash rate of this build without
# the GPU feedback loop.
cpu_bench = executable('cpu-bench',
  [
    'cpu_bench.cpp',
    'cpu_rate.cpp',
    'mine_job.cpp',
    'stratum/job.cpp',
    src_trezorcrypto,
    src_wh,
  ],
  c_args : ['-march=native', '-msse4.1'],
  cpp_args : ['-msse4.1'],
  include_directories : [
    include_trezorcrypto,  include_wh, include_json,
  ],
  link_with : [verusoptlib],
  dependencies: [spdlog_dep],
  install : false,
)

# ---------------------------------------------------------------------------
# SYCL translation unit
# ---------------------------------------------------------------------------
# Only this file is compiled with AdaptiveCpp. Everything else uses the host
# compiler, and spdlog comes from Meson wrapdb. The resulting object is linked
# into the miner like any other object.
sycl_root = meson.project_source_root()
sycl_include_args = [
  '-I' + (sycl_root / 'src/shared/src'),
  '-I' + (sycl_root / 'src/miner'),
  '-I' + (sycl_root / 'src/miner/sycl'),
  '-I' + (sycl_root / 'thirdparty/json/include'),
]

sycl_obj = custom_target('sycl-hasher',
  input : 'sycl/sycl_hasher.cpp',
  output : 'sycl_hasher.o',
  command : [
    acpp,
    '--acpp-targets=' + acpp_target,
    '-O3',
    '-DNDEBUG',
    '-std=c++20',
    '-fPIC',
    '-Wno-deprecated-literal-operator',
    '-MMD', '-MF', '@DEPFILE@',
  ] + sycl_include_args + [
    '-c', '@INPUT@', '-o', '@OUTPUT@',
  ],
  depfile : 'sycl_hasher.d',
)

# The isolated GPU benchmark uses the same kernel header as the miner, so its
# numbers apply directly to the launch shape the miner uses.
gpu_bench_obj = custom_target('gpu-bench-obj',
  input : 'gpu_bench.cpp',
  output : 'gpu_bench.o',
  command : [
    acpp,
    '--acpp-targets=' + acpp_target,
    '-O3',
    '-DNDEBUG',
    '-std=c++20',
    '-fPIC',
    '-Wno-deprecated-literal-operator',
    '-MMD', '-MF', '@DEPFILE@',
  ] + sycl_include_args + [
    '-c', '@INPUT@', '-o', '@OUTPUT@',
  ],
  depfile : 'gpu_bench.d',
)

acpp_link_args = [
  '-L' + acpp_libdir,
  '-lacpp-rt',
  '-lacpp-common',
]

gpu_bench = executable('gpu-bench',
  objects : [gpu_bench_obj],
  link_language : 'cpp',
  link_args : ['-ldl'] + acpp_link_args,
  build_rpath : acpp_libdir,
  install : false,
)

cpp_args = ['-msse4.1']

if get_option('sycl_target').startswith('hip') or get_option('sycl_target').startswith('cuda')
  # The native hip/cuda targets are AOT; the generic target JITs at runtime.
  message('Building the sha256t kernel ahead of time for ' + acpp_target)
endif

exe = executable('janusminer-sycl', vcs_dep,
  [
    './api_call.cpp',
    './cmdline/cmdline.cpp',
    './device_pool.cpp',
    './cpu/verus_worker.cpp',
    './cpu/verus_job.cpp',
    './cpu_rate.cpp',
    './verus_pool.cpp',
    './log/trace.cpp',
    './logs.cpp',
    './stratum/messages.cpp',
    './stratum/connection.cpp',
    './stratum/connection_server.cpp',
    './stratum/job.cpp',
    './mine_job.cpp',
    './main.cpp',
    './start_sycl_miner.cpp',
    src_trezorcrypto,
    src_wh,
  ],
  objects : [sycl_obj],
  c_args : ['-march=native', '-msse4.1'],
  cpp_args : cpp_args,
  include_directories : [
    include_trezorcrypto, include_asio, include_wh,
    include_json, include_httplib,
  ],
  link_with : [verusoptlib, lib_asio],
  link_args : ['-ldl'] + acpp_link_args,
  dependencies: [spdlog_dep],
  build_rpath : acpp_libdir,
  install_rpath : acpp_libdir,
  install : true,
)

# Does not touch the GPU. It only checks that the binary starts and that the
# generated command line and version information are wired up.
test('version', exe, args : ['--version'])
