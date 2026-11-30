"""Stage the native Windows AdaptiveCpp/LLVM distribution and its CUDA backend."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pefile


# These imports are provided by Windows or the installed NVIDIA driver.
HOST_DLLS = {
    "advapi32.dll", "kernel32.dll", "ntdll.dll", "nvcuda.dll", "ole32.dll",
    "oleaut32.dll", "psapi.dll", "shell32.dll", "ws2_32.dll",
}


def deploy_cuda(root, sdk):
    plugins = root / "hipSYCL"
    shutil.copy2(sdk / "bin/hipSYCL/rt-backend-cuda.dll", plugins)
    shutil.copy2(sdk / "lib/hipSYCL/bitcode/libkernel-sscp-ptx-full.bc", plugins / "bitcode")
    # The upstream manifest names CUDA import libraries and paths on its build
    # runner. Extract the actual redistributables from the matching CUDA 12.6.1.
    components = [
        ("cuda_cudart", "d5873e4c508e05797cefe6d324b131e9ea3e44f41062e15cd7405d3806561a48",
         "bin/cudart64_12.dll", root),
        ("cuda_nvcc", "03ef603c9d69a03861e7f021d46ef2932581d3ed8fee75e9b1a4788f22a1aea2",
         "nvvm/libdevice/libdevice.10.bc", plugins / "ext/bitcode/ptx"),
    ]
    for component, checksum, member, dest in components:
        name = f"{component}-windows-x86_64-12.6.68-archive"
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{component}/windows-x86_64/{name}.zip"
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "cuda.zip"
            urllib.request.urlretrieve(url, archive)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                    raise ValueError(f"Checksum mismatch for {url}")
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as files:
                (dest / Path(member).name).write_bytes(files.read(f"{name}/{member}"))
                (root / "licenses" / f"{component}.txt").write_bytes(files.read(f"{name}/LICENSE"))


def dll_imports(binary):
    with pefile.PE(str(binary), fast_load=True) as pe:
        tables = ("IMAGE_DIRECTORY_ENTRY_IMPORT", "IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT")
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY[t] for t in tables])
        for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
            for entry in getattr(pe, attr, []):
                yield entry.dll.decode("ascii").lower()


def complete_dlls(root, sdk, deps):
    redist = Path(os.environ["VCToolsRedistDir"]) / "x64"
    sources = [root, sdk / "bin", deps / "bin", *redist.glob("Microsoft.VC*.CRT")]
    # Windows resolves DLLs relative to the process executable. Plugins run in
    # the miner, while the JIT starts opt, llc and lld-link as child processes.
    pending = [(p, root) for p in root.rglob("*.dll")]
    pending += [(p, p.parent) for p in root.rglob("*.exe")]
    seen = set()
    while pending:
        binary, appdir = pending.pop()
        if (binary, appdir) in seen:
            continue
        seen.add((binary, appdir))
        for name in dll_imports(binary):
            if name.startswith(("api-ms-", "ext-ms-")) or name in HOST_DLLS:
                continue
            target = appdir / name
            if not target.exists():
                source = next((d / name for d in sources if (d / name).is_file()), None)
                if source is None:
                    raise FileNotFoundError(f"{binary.name} requires {name}")
                shutil.copy2(source, target)
            pending.append((target, appdir))


def stage(root, build):
    sdk = Path(os.environ["ACPP_ROOT"])
    deps = Path(os.environ["JANUS_VCPKG_PREFIX"])
    subprocess.run([sys.executable, sdk / "bin/acpp", f"--acpp-deploy=core:{root}"], check=True)
    deploy_cuda(root, sdk)
    for name in ("janusminer-sycl.exe", "gpu-bench.exe", "sycl-jit-check.exe"):
        shutil.copy2(build / name, root)
    complete_dlls(root, sdk, deps)
    for name in ("getopt-win32", "spdlog", "fmt"):
        shutil.copy2(deps / "share" / name / "copyright", root / "licenses" / f"{name}.txt")
    commit = os.environ["ACPP_COMMIT"]
    for name, url in [
        ("AdaptiveCpp", f"https://raw.githubusercontent.com/AdaptiveCpp/AdaptiveCpp/{commit}/LICENSE"),
        ("LLVM", "https://raw.githubusercontent.com/llvm/llvm-project/llvmorg-20.1.8/llvm/LICENSE.TXT"),
    ]:
        urllib.request.urlretrieve(url, root / "licenses" / f"{name}.txt")
    config = json.loads((sdk / "etc/AdaptiveCpp/acpp-core.json").read_text())
    baseline = json.loads(Path(__file__).with_name("windows").joinpath("vcpkg.json").read_text())
    (root / "runtime-packages.txt").write_text(
        f"AdaptiveCpp {commit}\nLLVM {config['plugin-llvm-version-major']}\n"
        f"CUDA 12.6.1\nvcpkg {baseline['builtin-baseline']}\n"
    )
