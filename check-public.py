#!/usr/bin/env python3
"""Check public files without loading a model or requiring a GPU."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(index, base):
    seen = set()
    for line in (ROOT/index).read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT/base/name).resolve(strict=True)
        if not path.is_relative_to(ROOT/base) or path in seen:
            raise ValueError(f"Invalid manifest entry: {name}")
        seen.add(path)
        with path.open("rb") as file:
            if path.suffix == ".cmd":
                # Git archives contain LF. Windows checkouts use CRLF for batch files.
                actual = hashlib.sha256(file.read().replace(b"\r\n", b"\n")).hexdigest()
            else:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
        if expected != actual:
            raise ValueError(f"Hash mismatch: {name}")
    print(f"OK  {index}: {len(seen)}")
    return len(seen)


if __name__ == "__main__":
    check("files.sha256", "")
    check("source-package.sha256", "")
    if check("source.sha256", "ds1214") != json.loads((ROOT/"upstream.json").read_bytes())["files"]:
        raise ValueError("Engine source count differs from manifest")
    check("bench/files.sha256", "bench")
    check("evidence/files.sha256", "evidence")
