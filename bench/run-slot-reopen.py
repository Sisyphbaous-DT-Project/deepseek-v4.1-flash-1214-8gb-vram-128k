"""全新进程恢复同一份前缀，复核序列化数据与相同追加请求。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil

base = Path(__file__).resolve().parent
client = runpy.run_path(str(base / "run-multiturn-reuse.py"))
parser = argparse.ArgumentParser()
parser.add_argument("port",type=int)
parser.add_argument("out",type=Path)
parser.add_argument("--timeout",type=int)
parser.add_argument("--n-predict",type=int)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
# 发布包的脚本和结果目录可以分离。只从本次结果目录的同级实验读取。
runs = args.out.resolve().parents[1]
ref = (runs / os.environ["P04_REFERENCE"]).resolve(strict=True)
assert ref.parent == runs and ref.name.startswith("p04-multiturn-")
reference = json.loads((ref / "multiturn/window.json").read_bytes())
request = json.loads((ref / "multiturn/warm/request.json").read_bytes())
slot = args.out.parent / "slots"
source = ref / "slots/prefix.bin"
dest = slot / "prefix.bin"
again = slot / "roundtrip.bin"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


assert digest(source) == reference["slot_sha256"] and not again.exists()
with source.open("rb") as f, dest.open("xb") as g:
    shutil.copyfileobj(f,g)
assert digest(dest) == reference["slot_sha256"]
restore = client["post_json"](args.port, "/slots/0?action=restore", {"filename":dest.name},args.timeout)
assert restore["id_slot"] == 0 and restore["n_restored"] == reference["rows"] and restore["n_read"] == dest.stat().st_size
saved = client["post_json"](args.port,"/slots/0?action=save",{"filename":again.name},args.timeout)
assert saved["n_saved"] == reference["rows"] and saved["n_written"] == again.stat().st_size
meta = dict(rows=reference["rows"],ref=ref.name,actions=dict(restore=restore,save=saved),
            slot_sha256=digest(dest),roundtrip_sha256=digest(again),cases={})
meta["bytes_equal"] = meta["slot_sha256"] == meta["roundtrip_sha256"]
print("roundtrip",meta["bytes_equal"],restore,saved,flush=True)
record = args.out / "window.json"
record.write_text(json.dumps(meta,indent=2)+"\n")
row = client["completion"](args.port,args.out/"reopen",request["prompt"],True,request["n_predict"],args.timeout)
assert json.loads((args.out/"reopen/request.json").read_bytes()) == request
assert row["cache_n"] == reference["rows"]
meta["cases"]["reopen"] = row
record.write_text(json.dumps(meta,indent=2)+"\n")
print("reopen",row["tokens"],row["first_token_s"],flush=True)
if meta["bytes_equal"]:
    for p in [again,dest]:
        assert p.resolve().parent == slot.resolve() and digest(p) == reference["slot_sha256"]
        p.unlink()
