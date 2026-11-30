"""Stage the generic AdaptiveCpp deployment and its transitive ELF dependencies."""

import json
import os
import shutil
import subprocess
from pathlib import Path


# glibc comes from the host, and these GPU libraries must match its driver.
HOST_LIBS = {
    "ld-linux-x86-64.so.2", "libc.so.6", "libdl.so.2", "libm.so.6",
    "libpthread.so.0", "libresolv.so.2", "librt.so.1", "libutil.so.1",
    "libcuda.so.1", "libdrm.so.2", "libdrm_amdgpu.so.1",
}


def elf_files(root):
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                if stream.read(4) == b"\x7fELF":
                    yield path


def complete_libraries(root, prefix):
    lib = root / "lib"
    translators = lib / "hipSYCL/llvm-to-backend"
    pending = list(elf_files(root))
    while pending:
        binary = pending.pop()
        needed = subprocess.check_output(
            ["patchelf", "--print-needed", binary], text=True
        ).splitlines()
        for name in needed:
            if name in HOST_LIBS or (lib / name).exists() or (translators / name).exists():
                continue
            source = (prefix / "lib" / name).resolve(strict=True)
            target = lib / source.name
            if not target.exists():
                shutil.copy2(source, target)
                pending.append(target)
            if target.name != name:
                (lib / name).symlink_to(target.name)
        # Use the release launcher's search path for plugins and child tools too.
        subprocess.run(["patchelf", "--remove-rpath", binary], check=True)


def copy_package_notices(root, prefix):
    filenames = {p.name for p in (root / "lib").rglob("*") if p.is_file()}
    packages = []
    for record in sorted((prefix / "conda-meta").glob("*.json")):
        meta = json.loads(record.read_text())
        if not any(Path(f).name in filenames for f in meta["files"]):
            continue
        packages.append(f'{meta["name"]} {meta["version"]} {meta["build"]}  {meta["url"]}')
        notices = Path(meta["link"]["source"]) / "info/licenses"
        if notices.is_dir():
            shutil.copytree(notices, root / "licenses" / meta["name"])
    (root / "runtime-packages.txt").write_text("\n".join(packages) + "\n")


def stage(root, build):
    prefix = Path(os.environ["CONDA_PREFIX"])
    lib = root / "lib"
    subprocess.run(["acpp", f"--acpp-deploy=all:{lib}"], check=True)
    # The deployment manifest includes a build-only static archive. HIP loads
    # its runtime compiler and builtins by name, outside the ELF import table.
    (lib / "libhsakmt.a").unlink(missing_ok=True)
    for name in ("libhiprtc.so", "libhiprtc-builtins.so"):
        source = (prefix / "lib" / name).resolve(strict=True)
        shutil.copy2(source, lib / source.name)
        for alias in (name, name + ".6"):
            if not (lib / alias).exists():
                (lib / alias).symlink_to(source.name)

    (root / "bin").mkdir()
    for name in ("janusminer-sycl", "gpu-bench", "sycl-jit-check"):
        shutil.copy2(build / name, root / "bin" / name)
        launcher = root / name
        launcher.write_bytes(Path(__file__).with_name("run-linux.sh").read_bytes().replace(b"\r\n", b"\n"))
        launcher.chmod(0o755)
    complete_libraries(root, prefix)
    copy_package_notices(root, prefix)
