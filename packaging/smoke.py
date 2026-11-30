"""Check the release runtime with a standalone, one-integer SYCL program."""

import argparse
import os
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path


def check_linux_imports(root, env):
    from linux import elf_files, HOST_LIBS

    lib = root / "lib"
    search = f"{lib}:{lib}/hipSYCL/llvm-to-backend"
    for binary in elf_files(root):
        output = subprocess.check_output(["ldd", binary], text=True,
                                         env={**env, "LD_LIBRARY_PATH": search})
        for line in output.splitlines():
            name, arrow, location = line.strip().partition(" => ")
            if arrow and name not in HOST_LIBS and not location.startswith(str(lib) + "/"):
                raise RuntimeError(f"{binary.name}: {line.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--backend", default="omp", choices=["omp", "cuda", "hip", "ocl"])
    args = parser.parse_args()
    windows = os.name == "nt"
    with tempfile.TemporaryDirectory(prefix="Janus release ") as tmp:
        work = Path(tmp)
        if windows:
            with zipfile.ZipFile(args.archive) as archive:
                archive.extractall(work)
            root = work / "janusminer-sycl-windows-x86_64"
            system = os.environ["SystemRoot"]
            env = {"SystemRoot": system, "WINDIR": system, "PATH": str(Path(system) / "System32"),
                   "TEMP": tmp, "TMP": tmp, "LOCALAPPDATA": tmp, "USERPROFILE": tmp}
        else:
            with tarfile.open(args.archive) as archive:
                archive.extractall(work, filter="data")
            root = work / "janusminer-sycl-linux-x86_64"
            env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "XDG_DATA_HOME": tmp}
            check_linux_imports(root, env)
        # Both XDG_DATA_HOME and LOCALAPPDATA point at this fresh directory.
        cache = work / "acpp"
        env["ACPP_VISIBILITY_MASK"] = args.backend
        suffix = ".exe" if windows else ""
        # This is the only application the hosted release check launches.
        subprocess.run([root / ("sycl-jit-check" + suffix)],
                       env=env, cwd=work, check=True, timeout=180)
        if not any(p.stat().st_size for p in cache.rglob("*.jit")):
            raise RuntimeError("The kernel completed without producing a cold JIT cache entry")


if __name__ == "__main__":
    main()
