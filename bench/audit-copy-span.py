"""在原输入中独立定位完整输出的连续 token 和文本区间，保留未通过记录。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy

base=Path(__file__).resolve().parent
audit=runpy.run_path(str(base/"audit-1214.py"))


def compare(path, documents):
    info=audit["check"](path)
    assert info["task"]=="copy-exact"
    req=json.loads((path/"request.json").read_bytes())
    prompt=req["prompt"]
    source=(path/"prompt-source.txt").read_text()
    score=json.loads((path/"spec-score.json").read_bytes())
    tokens=score["token_ids"]
    text=score["text"]
    events=[json.loads(line[5:]) for line in (path/"response.sse").read_bytes().splitlines()
            if line.startswith(b"data:") and line[5:].strip() not in (b"",b"[DONE]")]
    assert text=="".join(e.get("content","") for e in events if not e.get("stop"))
    assert tokens and text and len(tokens)==info["predicted_n"]
    assert info["output_digest"]==audit["digest"](tokens)
    inputs=[i for i in range(len(prompt)-len(tokens)+1) if prompt[i]==tokens[0] and prompt[i:i+len(tokens)]==tokens]
    at=source.find(text)
    sid=info["output_digest"]
    record=dict(ids=tokens,text=text)
    assert documents.setdefault(sid,record)==record
    return dict(run=path.name,input_digest=info["input_digest"],output_digest=sid,
                prompt_n=len(prompt),predicted_n=len(tokens),token_offsets=inputs,
                character_offset=at,characters=len(text),prefix=source[-64:],stop=score["stop_type"],
                correct=info["content_correct"],total=info["total"],
                exact=bool(inputs) and at>=0 and info["content_correct"]==info["total"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs",type=Path,nargs="+")
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    assert len(a.runs)==len({p.resolve() for p in a.runs})
    documents={}
    rows=[compare(p,documents) for p in a.runs]
    data=dict(outputs=documents,observations=rows)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print("token、文本和顺序均匹配",sum(r["exact"] for r in rows),"/",len(rows))
    print(Counter((r["prompt_n"],r["predicted_n"],tuple(r["token_offsets"]),r["characters"]) for r in rows))
    if not all(r["exact"] for r in rows):
        raise SystemExit(3)
