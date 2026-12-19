"""从源文件、原始事件和保存恢复记录复查独立长文问题。精确抄行与数字单列。"""
from pathlib import Path
from hashlib import file_digest, sha256
import argparse
import json
import re
import runpy

here=Path(__file__).resolve().parent
summary=runpy.run_path(str(here/"summarize-spec-run.py"))["summarize"]
prompts=runpy.run_path(str(here/"run-lookup-branches.py"))


def inspect(d):
    folder=d/"multiturn"
    source=(folder/"document.txt").read_text()
    doc=json.loads((folder/"branches.json").read_bytes())
    target=re.search(r"依次查出记录([\d、]+)的盘点数。",source)
    items=list(map(int,target[1].split("、")))
    assert items==doc["indices"] and len(set(items))==4
    table=list(re.finditer(r"(?m)^记录(\d+)，[^。\n]+，盘点数(\d+)。$",source))
    assert list(range(len(table)))==[int(m[1]) for m in table]
    truth={i:table[i][2] for i in items}
    order=["joint"]+[label for label,_ in prompts["questions"](items)]
    assert list(doc["cases"])==["prefix","memory"]+order
    assert not (d/"watchdog.log").read_text().strip() and not (d/"gpu-sampler.log").read_text().strip()
    assert int((d/"resources.tsv").read_text().splitlines()[-1].split()[0])>=int(float((d/"client-end.time").read_text()))
    assert len(doc["actions"])==1+2*len(order)
    size=doc["prefix"]
    root=doc["actions"][0]
    assert root["case"]=="prefix" and root["name"]=="save" and root["result"]["n_saved"]==size
    slot=d/"slots"/"prefix.bin"
    with slot.open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==doc["slot_sha256"]
    assert slot.stat().st_size==root["result"]["n_written"]
    for i,label in enumerate(order):
        erase,restore=doc["actions"][1+2*i:3+2*i]
        assert erase["case"]==restore["case"]==label and erase["name"]=="erase" and restore["name"]=="restore"
        assert erase["result"]["n_erased"]>=size and restore["result"]["n_restored"]==size
        assert restore["result"]["n_read"]==slot.stat().st_size
    samples={}
    base=None
    for key,row in doc["cases"].items():
        path=folder/key
        req=json.loads((path/"request.json").read_bytes())
        events=[json.loads(l[5:]) for l in (path/"response.sse").read_bytes().splitlines()
                if l.startswith(b"data:") and l[5:].strip() not in (b"",b"[DONE]")]
        end=events.pop()
        assert end==json.loads((path/"completion.json").read_bytes()) and end["stop"]
        assert end["id_slot"]==0 and not end.get("truncated",False)
        assert all(not e.get("stop") for e in events)
        ids=[i for e in events for i in e.get("tokens",[])]
        text="".join(e.get("content","") for e in events)
        t=end["timings"]
        assert t==row["timings"] and ids==row["tokens"] and text==row["text"]
        assert len(ids)==t["predicted_n"] and 0<len(ids)<=req["n_predict"]
        assert req["temperature"]==0 and req["seed"]==1234 and req["cache_prompt"]==(key!="prefix")
        assert len(req["prompt"])==t["cache_n"]+t["prompt_n"]
        if base is None:
            base=req["prompt"]
            assert key=="prefix" and len(base)==size and t["cache_n"]==0 and req["n_predict"]==1
        else:
            assert req["prompt"][:size]==base and t["cache_n"]==size
            assert req["prompt"][:2]==[0,128803] and req["prompt"][-2:]==[128804,128822]
        clean=text.strip()
        state=dict(first=row["first"],wall=row["wall"],text=text,stop=end["stop_type"],
                   prompt=t["prompt_n"],reused=t["cache_n"],predicted=t["predicted_n"],ids=ids,
                   pp=t["prompt_per_second"],tg=t["predicted_per_second"],
                   input_digest=sha256(json.dumps(req["prompt"]).encode()).hexdigest())
        if key in ("memory","joint"):
            assert len(req["prompt"])==doc["n"]
            state["shape"]=bool(re.fullmatch(r"\d{4}(?:\|\d{4}){3}",clean))
            state["hits"]=[v==truth[i] for i,v in zip(items,clean.split("|"))] if state["shape"] else [False]*4
            state["strict"]=all(state["hits"])
        elif key!="prefix":
            mode,k=key.split("-")
            idx=int(k)
            if mode=="number":
                state["strict"]=state["value_correct"]=clean==truth[idx]
            else:
                state["strict"]=clean==table[idx][0]
                match=re.search(r"盘点数(\d+)",clean)
                state["value_correct"]=bool(match and match[1]==truth[idx])
        samples[key]=state
    assert samples["joint"]["input_digest"]==samples["memory"]["input_digest"]
    assert all(sum(x["input_digest"]==row["input_digest"] for x in samples.values())==1
               for key,row in samples.items() if key not in ("joint","memory"))
    resources=summary(d)
    assert resources["decode_total_read_bytes"]==resources["decode_read_bytes"]+resources["prefetch_reader_bytes"]
    report=dict(name=d.name,document_sha256=sha256(source.encode()).hexdigest(),expected=truth,context=doc["n"],prefix=size,
                slot_bytes=slot.stat().st_size,saved_hash=doc["slot_sha256"],actions=doc["actions"],samples=samples,
                identically_restored=samples["memory"]["ids"]==samples["joint"]["ids"],resources=resources,
                startup=float((d/"ready.time").read_text())-float((d/"launch.time").read_text()),
                total=float((d/"client-end.time").read_text())-float((d/"launch.time").read_text()),
                joint=sum(samples["joint"]["hits"]),numbers=sum(samples[f"number-{i}"]["strict"] for i in items),
                quote=sum(samples[f"quote-{i}"]["strict"] for i in items),
                quoted_values=sum(samples[f"quote-{i}"]["value_correct"] for i in items))
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    data=[inspect(d) for d in args.runs]
    with args.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for r in data:
        print(r["name"][-6:],r["context"],r["prefix"],r["identically_restored"],
              r["joint"],r["numbers"],r["quote"],r["quoted_values"])
