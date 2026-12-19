"""核对实际选中位置是否覆盖原文。计数表示可见性，不把它解释为注意力权重。"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import json
import re
import runpy

read = runpy.run_path(str(Path(__file__).with_name("audit-read-answer.py")))["inspect"]


def offsets(vocab,ids,expected):
    buf = bytearray()
    ends = [0]
    for token in ids:
        piece = vocab[str(token)]
        buf += piece.encode() if isinstance(piece,str) else bytes(piece)
        ends.append(len(buf))
    assert buf == expected
    def span(match, group=0):
        a,b = match.span(group)
        lo,hi = bisect_right(ends,a)-1,bisect_left(ends,b)
        assert lo < hi and ends[lo] <= a < b <= ends[hi]
        return (lo,hi)
    return span


def inspect(d):
    proof = read(d)
    prompt = (d/"prompt-source.txt").read_bytes()
    vocab = json.loads((d/"read-vocab.json").read_bytes())
    ids = json.loads((d/"request.json").read_bytes())["prompt"]
    n = proof["prompt_n"]
    assert len(ids) == n
    span = offsets(vocab,ids,prompt)
    lines = list(re.finditer(r"(?m)^记录(\d+)，[^。\n]+，盘点数(\d+)。".encode(),prompt))
    assert len(lines) == proof["rows"]
    question = list(re.finditer(r"\d+".encode(),prompt[prompt.rindex("依次查出记录".encode()):]))
    indices = proof["indices"]
    assert [int(m[0]) for m in question] == indices
    question_spans = []
    cursor = prompt.rindex("依次查出记录".encode())
    for match in question:
        term = re.compile(re.escape(match[0])).search(prompt,cursor)
        question_spans.append(span(term))
        cursor = term.end()
    items = []
    for i,num in enumerate(indices):
        line = lines[num]
        assert int(line[1]) == num
        items.append(dict(index=num,line=span(line),number=span(line,1),value=span(line,2),
                          question=question_spans[i]))
    result = dict(run=d.name, prompt_n=n, expected=proof["expected"], output=proof["output"],
                  source_sha256=proof["source_sha256"], items=items,
                  request_sha256=sha256((d/"request.json").read_bytes()).hexdigest(),
                  first_logits=proof["logits"][0]["sha256"], first_miss=proof["first_miss"])
    if proof["shape"]:
        output = proof["output"].encode()
        output_ids = proof["ids"]
        if output_ids[-1] == 1:
            output_ids = output_ids[:-1]
        positions = offsets(vocab,output_ids,output)
        for item, match in zip(items,re.finditer(rb"\d+",output)):
            a,b = positions(match)
            item["reply_queries"] = (n-1+a,n-1+b)
            item["emitted"] = match[0].decode()
    by_q = defaultdict(dict)
    ratios = {}
    pattern = r"\[ssd_selection\] source=pick-(\d+)-(\d+)-(\d+) pos=(\d+) ids=([0-9,\-]+)"
    log = (d/"server.log").read_text(errors="replace").split("| new prompt,")[-1]
    for m in re.finditer(pattern,log):
        layer,ratio,shift,q = map(int,m.groups()[:4])
        assert ratios.setdefault(layer,ratio) == ratio and ratio in (1,2)
        assert layer not in by_q[q]
        picked = tuple(int(x)-shift for x in m[5].split(","))
        assert len(picked)==len(set(picked))==512 and min(picked)>=0 and max(picked)<(q+1)//ratio, (q,layer)
        by_q[q][layer] = set(picked)
    assert len(by_q)*8 == log.count("[ssd_selection]") and set(ratios)=={2,8,14,20,24,28,32,36}
    start = int(re.search(r"INFERSSD_TRACE_SELECTION_FROM=(\d+)", (d/"command.sh").read_text())[1])
    assert start <= items[0]["question"][0] and n-start <= 64
    assert sorted(by_q)==list(range(start,n+len(proof["ids"])-1)),(min(by_q),max(by_q),len(by_q))
    assert all(layers.keys()==ratios.keys() for layers in by_q.values())
    result.update(ratios=ratios,queries=len(by_q),selected=len(by_q)*8*512)
    def visibility(q, interval):
        lo,hi = interval
        seen = {}
        for layer,keys in sorted(by_q[q].items()):
            ratio = ratios[layer]
            count = sum(t//ratio in keys for t in range(lo,hi))
            if count:
                seen[layer] = count
        return dict(q=q, raw=sum(q-127<=t<=q for t in range(lo,hi)), compressed=seen)
    for j,item in enumerate(items):
        q0,q1 = item["question"]
        reply = item.get("reply_queries",(n-1,n))
        item["at_question"] = [visibility(q,item["number"]) for q in range(q0,q1)]
        item["at_reply"] = [visibility(q,item["value"]) for q in range(*reply)]
        item["line_at_reply"] = [visibility(q,item["line"]) for q in range(*reply)]
        item["value_seen_in_prompt_queries"] = sum(bool(visibility(q,item["value"])["compressed"])
                                                    for q in range(start,n))
        if proof["shape"] and not proof["per_item"][j]:
            item["other_matches"] = {i:[visibility(q,span(lines[i],2)) for q in range(*reply)]
                                     for i in proof["matching_rows"][j]}
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    rows = [inspect(p) for p in args.runs]
    with args.out.open("x") as f:
        json.dump(rows,f,indent=2,ensure_ascii=False)
        f.write("\n")
    for r in rows:
        print(r["run"][-6:],r["output"],r["selected"])
        for item in r["items"]:
            print(item["index"],item["value"],[(x["raw"],list(x["compressed"])) for x in item["at_reply"]])
