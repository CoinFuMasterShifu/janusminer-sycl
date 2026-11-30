project('janusminer-sycl', ['c', 'cpp'],
  version : '0.1.0',
  meson_version : '>=1.1',
  default_options : [
    'warning_level=3',
    'cpp_std=c++20',
    'buildtype=release',
  ])

# AdaptiveCpp is used only for the sha256t kernel translation unit. The rest of
# the miner is built with the host compiler. spdlog comes from Meson wrapdb and
# the verus CPU optimisations stay on the host toolchain.
cpp_compiler = meson.get_compiler('cpp')
if cpp_compiler.has_argument('-Wno-deprecated-literal-operator')
  add_project_arguments('-Wno-deprecated-literal-operator', language : 'cpp')
endif

acpp = find_program('acpp', required : true)
windows = host_machine.system() == 'windows'
if windows
  add_project_arguments('-DNOMINMAX', '-DWIN32_LEAN_AND_MEAN', language : 'cpp')
endif

acpp_info = run_command(acpp, '--acpp-version', check : true).stdout()
acpp_root = '/opt/adaptivecpp'
if acpp_info.contains('Installation root:')
  acpp_root = acpp_info.split('Installation root:')[1].split('\n')[0].strip()
endif
acpp_libdir = acpp_root + '/lib'

acpp_target = get_option('sycl_target')

message('AdaptiveCpp: ' + acpp.full_path())
message('AdaptiveCpp root: ' + acpp_root)
message('AdaptiveCpp target: ' + acpp_target)

subdir('thirdparty')
subdir('src/shared')
subdir('src/miner')
