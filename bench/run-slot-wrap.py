"""既有合成前缀跨越 SWA 环尾，比较连续会话和复载后的同一追加输入。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil

base = Path(__file__).resolve().parent
api = runpy.run_path(str(base / "run-multiturn-reuse.py"))
p = argparse.ArgumentParser()
p.add_argument("port",type=int)
p.add_argument("out",type=Path)
p.add_argument("--timeout",type=int)
p.add_argument("--n-predict",type=int)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
ref = (base / os.environ["P04_REFERENCE"]).resolve(strict=True)
assert ref.parent == base and ref.name.startswith("p04-multiturn-")
reference = json.loads((ref / "multiturn/window.json").read_bytes())
prompt = json.loads((ref/"multiturn/root/request.json").read_bytes())["prompt"]
warm = json.loads((ref/"multiturn/warm/request.json").read_bytes())["prompt"]
assert len(prompt) == reference["rows"] == 2048 and warm[:len(prompt)] == prompt
files = args.out.parent / "slots"
data = dict(ref=ref.name, cases={}, actions={}, digests={}, pairs={})


def checkpoint():
    (args.out/"window.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def act(name,verb,filename,count):
    result=api["post_json"](args.port,"/slots/0?action="+verb,{"filename":filename},args.timeout)
    data["actions"][name]=result
    checkpoint()
    assert result["id_slot"] == 0
    if verb=="erase":
        assert result["n_erased"] >= count
    elif verb=="save":
        assert result["n_saved"] == count and result["n_written"] == (files/filename).stat().st_size
        data["digests"][filename]=digest(files/filename)
    else:
        assert result["n_restored"] == count and result["n_read"] == (files/filename).stat().st_size


def complete(name,ids,expected_cache,n):
    row=api["completion"](args.port,args.out/name,ids,True,n,args.timeout)
    data["cases"][name]=row
    print(name,len(ids),row["cache_n"],row["tokens"],flush=True)
    checkpoint()
    assert row["cache_n"] == expected_cache and row["prompt_n"] == len(ids)-expected_cache


source = ref / "slots/prefix.bin"
assert digest(source) == reference["slot_sha256"]
with source.open("rb") as f,(files/"origin.bin").open("xb") as g:
    shutil.copyfileobj(f,g)
assert digest(files/"origin.bin") == reference["slot_sha256"]
data["digests"]["origin.bin"]=reference["slot_sha256"]
# 2304 个物理槽。第一组 128 行横跨环首尾，第二组已完全移到低地址。
for length in [2367,2560]:
    name=str(length)
    if data["cases"]:
        act(name+"_clear","erase","origin.bin",len(prompt))
    act(name+"_base","restore","origin.bin",len(prompt))
    longer=prompt+prompt[128:128+length-len(prompt)]
    assert len(longer)==length
    complete(name+"_append",longer,len(prompt),1)
    file="wrap-"+name+".bin"
    act(name+"_save","save",file,length)
    more=longer+warm[len(prompt):]
    complete(name+"_warm",more,length,args.n_predict)
    act(name+"_erase","erase",file,length)
    act(name+"_restore","restore",file,length)
    complete(name+"_restored",more,length,args.n_predict)
    data["pairs"][name]=[name+"_warm",name+"_restored"]
    checkpoint()
for file,expected in data["digests"].items():
    path=files/file
    assert path.resolve().parent == files.resolve() and digest(path) == expected
    path.unlink()
