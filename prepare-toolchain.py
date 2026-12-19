#!/usr/bin/env python3
"""从固定的本地包缓存准备 WSL Arch 构建工具。只写一个全新目录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ARCH = Path("/var/cache/pacman/pkg")
TARGETS = {"packages": "toolroot", "gcc14-packages": "gcc14-debian",
           "glibc236-packages": "glibc236-sysroot", "cuda-packages": "cuda-12.9.1"}


def inputs(cache):
    lock = json.loads((HERE/"toolchain-lock.json").read_bytes())
    result = []
    for entry in lock:
        group = entry["group"]
        name = Path(entry["path"]).name
        locations = [cache/group/name, cache/name]
        if group == "packages":
            locations.append(ARCH/name)
        src = next((p for p in locations if p.is_file()), None)
        if src is None:
            raise SystemExit(f"请将 {entry['path']} 放入 {cache/group}，保留原文件名")
        if src.stat().st_size != entry["bytes"]:
            raise SystemExit(f"长度不符 {src}")
        with src.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise SystemExit(f"摘要不符 {src}")
        result.append((TARGETS[group], src))
    return result


def extract_deb(src, dest):
    # 锁定的 Debian 包使用 xz 压缩。保留包内相对目录结构供编译器查找。
    with subprocess.Popen(["ar", "p", src, "data.tar.xz"], stdout=subprocess.PIPE) as ar:
        try:
            subprocess.run(["tar", "-xJf", "-", "--no-same-owner", "-C", dest],
                           stdin=ar.stdout, check=True)
        finally:
            ar.stdout.close()
        if ar.wait():
            raise SystemExit(f"读取 Debian 包失败 {src}")


def prepare(work, files):
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in TARGETS.values():
        (work/name).mkdir()
    for target, src in files:
        dest = work/target
        if target == "toolroot":
            subprocess.run(["bsdtar", "-xf", src, "-C", dest, "--no-same-owner", "usr"], check=True)
        elif target == "cuda-12.9.1":
            subprocess.run(["tar", "-xJf", src, "--strip-components=1", "--no-same-owner", "-C", dest], check=True)
        else:
            extract_deb(src, dest)

    loader = work/"glibc236-sysroot/lib64/ld-linux-x86-64.so.2"
    absolute = "/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    if loader.is_symlink() and os.readlink(loader) == absolute:
        local = loader.with_name("ld.local")
        local.symlink_to(".." + absolute)
        local.replace(loader)
    if not loader.is_file() or not loader.resolve().is_relative_to(work/"glibc236-sysroot"):
        raise SystemExit("隔离目录中的动态加载器路径异常")
    wrapper = work/"gcc14-host"
    wrapper.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'work=$(cd "$(dirname "$0")" && pwd)\n'
        'root="$work/glibc236-sysroot"\n'
        'exec "$work/gcc14-debian/usr/bin/x86_64-linux-gnu-g++-14" --sysroot="$root" '
        '-B"$root/usr/lib/x86_64-linux-gnu/" "$@"\n')
    wrapper.chmod(0o700)
    versions = {}
    tools = ("toolroot/usr/bin/cmake","toolroot/usr/bin/ninja","gcc14-host","cuda-12.9.1/bin/nvcc")
    for program in tools:
        env = dict(os.environ, LD_LIBRARY_PATH=str(work/"toolroot/usr/lib"))
        versions[program] = subprocess.check_output([work/program, "--version"], env=env, text=True).strip()
        print(program, versions[program].splitlines()[-1 if program.endswith("nvcc") else 0])
    (work/"tool-versions.json").write_text(json.dumps(versions, indent=2)+"\n")
    print("export DS1214_LAB=" + shlex.quote(str(work)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundled = HERE/"toolchain-cache"
    parser.add_argument("--cache", type=Path, default=bundled,
                        help="原始安装包目录，默认优先使用交付包内的本地缓存")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dest", type=Path, help="待创建的工具链根目录")
    mode.add_argument("--check", action="store_true", help="只核验安装包")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ["LC_ALL"] = "C"
    if args.dest:
        work = args.dest.expanduser().resolve()
        if work.exists():
            parser.error("目标已经存在，请指定新目录")
        for tool in ("bsdtar", "tar", "ar", "xz", "bash", "g++"):
            if not shutil.which(tool):
                parser.error(f"缺少 {tool}")
    files = inputs(args.cache.expanduser().resolve())
    print(f"已核验 {len(files)} 个安装包", flush=True)
    if args.dest:
        prepare(work, files)


if __name__ == "__main__":
    main()
