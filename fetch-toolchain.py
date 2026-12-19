#!/usr/bin/env python3
"""Download the locked DS1214 build dependencies without installing them system-wide."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def urls(item):
    path = item["path"]
    if item["group"] == "packages":
        name = path.rsplit("-", 3)[0]
        yield f"https://archive.archlinux.org/packages/{name[0]}/{name}/{path}"
        for repo in ("extra", "core"):
            yield f"https://geo.mirror.pkgbuild.com/{repo}/os/x86_64/{path}"
    elif item["group"] == "cuda-packages":
        for host in ("developer.download.nvidia.com", "developer.download.nvidia.cn"):
            yield f"https://{host}/compute/cuda/redist/{path}"
    else:
        yield f"https://deb.debian.org/debian/{path}"
        yield f"https://mirrors.tuna.tsinghua.edu.cn/debian/{path}"
        binary, version, _ = Path(path).name.split("_")
        yield from snapshots(binary, version)


def snapshots(binary, version):
    # Superseded Debian revisions rotate off the live mirror.
    from urllib.parse import quote
    base = "https://snapshot.debian.org"
    uri = f"{base}/mr/binary/{quote(binary, safe='')}/{quote(version, safe='')}/binfiles"
    try:
        raw = subprocess.check_output(["curl", "-q", "-fsSL", "--proto", "=https",
                                       "--max-time", "30", uri])
        for row in json.loads(raw)["result"]:
            if row["architecture"] == "amd64":
                yield f"{base}/file/{row['hash']}"
    except (subprocess.CalledProcessError, KeyError, ValueError):
        return


def matches(p, item):
    if not p.is_file() or p.stat().st_size != item["bytes"]:
        return False
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == item["sha256"]


def fetch(item, root):
    target = root / item["group"] / Path(item["path"]).name
    if target.exists():
        if matches(target, item):
            return
        raise SystemExit(f"Existing file differs from lock. Move it aside before retrying: {target}")
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp) / "download"
        for url in urls(item):
            result = subprocess.run(["curl", "-q", "-fLSs", "--proto", "=https",
                                     "--connect-timeout", "15", "--retry", "2",
                                     "--speed-time", "90", "--speed-limit", "1024",
                                     "--max-filesize", str(item["bytes"]), "-o", tmp, url])
            if result.returncode == 0 and matches(tmp, item):
                tmp.replace(target)
                return
    raise SystemExit(f"Could not fetch a verified copy. Supply the locked file at {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE/"toolchain-cache")
    parser.add_argument("--list", action="store_true", help="show package names and primary URLs only")
    args = parser.parse_args()
    for item in json.loads((HERE/"toolchain-lock.json").read_bytes()):
        if args.list:
            print(next(urls(item)))
        else:
            print(item["path"], flush=True)
            fetch(item, args.cache)


if __name__ == "__main__":
    main()
