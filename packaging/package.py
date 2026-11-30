"""Create a relocatable release from a completed generic Meson build."""

import argparse
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

if os.name == "nt":
    from windows import stage
else:
    from linux import stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, help="Meson build directory")
    parser.add_argument("output_dir", type=Path, help="destination for the release archive")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    windows = os.name == "nt"
    name = "janusminer-sycl-" + ("windows-x86_64" if windows else "linux-x86_64")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=args.output_dir) as out:
        root = Path(tmp) / name
        archive_base = Path(out) / name
        notices = root / "licenses"
        notices.mkdir(parents=True)
        shutil.copy2(repo / "README.md", root)
        shutil.copy2(repo / "LICENSE", root)
        for part, license_file in [
            ("trezor-crypto", "thirdparty/trezor-crypto/LICENSE"),
            ("cpp-httplib", "thirdparty/cpp-httplib/LICENSE"),
            ("json", "thirdparty/json/LICENSE.MIT"),
            ("VerusCoin", "src/shared/src/crypto/verushash/LICENSE_VERUSCOIN"),
            ("Asio", "packaging/Asio-LICENSE.txt"),
        ]:
            shutil.copy2(repo / license_file, notices / f"{part}.txt")
        stage(root, args.build_dir.resolve() / "src/miner")
        if windows:
            archive = Path(shutil.make_archive(str(archive_base), "zip", tmp, name))
        else:
            archive = archive_base.with_suffix(".tar.gz")
            with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
                tar.add(root, arcname=name)
        destination = args.output_dir / archive.name
        archive.replace(destination)
        print(destination)


if __name__ == "__main__":
    main()
