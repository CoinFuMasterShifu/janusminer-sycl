spdlog_dep = dependency('spdlog')

# The verus CPU hash is tuned for x86-64 with SSE/AVX/AES/PCLMUL.
verus_optimization = cpp_compiler.get_id() == 'clang-cl' ? '/clang:-O3' : '-O3'
verusoptlib = static_library('verusopt',
  ['verusopt/verus_clhash_opt.cpp'],
  cpp_args : [
    '-mpclmul', '-msse4.1', '-msse4.2', '-mssse3', '-mavx', '-maes', verus_optimization,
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

sycl_flags = [acpp, '--acpp-targets=' + acpp_target, '-O3', '-DNDEBUG', '-std=c++20',
  '-Wno-deprecated-literal-operator', '-MMD', '-MF', '@DEPFILE@']
if windows
  sycl_flags += ['-fms-runtime-lib=dll', '-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN']
else
  sycl_flags += ['-fPIC']
endif

sycl_obj = custom_target('sycl-hasher',
  input : 'sycl/sycl_hasher.cpp',
  output : 'sycl_hasher.o',
  command : sycl_flags + sycl_include_args + [
    '-c', '@INPUT@', '-o', '@OUTPUT@',
  ],
  depfile : 'sycl_hasher.d',
)

# The isolated GPU benchmark uses the same kernel header as the miner, so its
# numbers apply directly to the launch shape the miner uses.
gpu_bench_obj = custom_target('gpu-bench-obj',
  input : 'gpu_bench.cpp',
  output : 'gpu_bench.o',
  command : sycl_flags + sycl_include_args + [
    '-c', '@INPUT@', '-o', '@OUTPUT@',
  ],
  depfile : 'gpu_bench.d',
)

acpp_deps = [
  cpp_compiler.find_library('acpp-rt', dirs : acpp_libdir),
  cpp_compiler.find_library('acpp-common', dirs : acpp_libdir),
]
platform_deps = []
if windows
  platform_deps += [
    dependency('getopt', method : 'cmake', modules : ['getopt::getopt_shared']),
    cpp_compiler.find_library('ws2_32'),
    cpp_compiler.find_library('mswsock'),
  ]
else
  acpp_deps += cpp_compiler.find_library('dl')
endif

gpu_bench = executable('gpu-bench',
  objects : [gpu_bench_obj],
  link_language : 'cpp',
  dependencies : acpp_deps,
  build_rpath : acpp_libdir,
  install : false,
)

# The release check links only AdaptiveCpp and runs one integer increment.
jit_check_obj = custom_target('sycl-jit-check-obj',
  input : 'sycl_jit_check.cpp',
  output : 'sycl_jit_check.o',
  command : sycl_flags + ['-c', '@INPUT@', '-o', '@OUTPUT@'],
  depfile : 'sycl_jit_check.d',
)
executable('sycl-jit-check',
  objects : [jit_check_obj],
  link_language : 'cpp',
  dependencies : acpp_deps,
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
  cpp_args : cpp_args,
  include_directories : [
    include_trezorcrypto, include_asio, include_wh,
    include_json, include_httplib,
  ],
  link_with : [verusoptlib, lib_asio],
  dependencies: [spdlog_dep] + acpp_deps + platform_deps,
  build_rpath : acpp_libdir,
  install_rpath : acpp_libdir,
  install : true,
)

# Does not touch the GPU. It only checks that the binary starts and that the
# generated command line and version information are wired up.
test('version', exe, args : ['--version'])
