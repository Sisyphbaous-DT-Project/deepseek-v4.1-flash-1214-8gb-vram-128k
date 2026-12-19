"""从中文原文、流和每步模型输出，核对查数题及首次偏离的正确候选。"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from struct import unpack


def inspect(d):
    def load(name):
        return json.loads((d/name).read_bytes())

    source = (d/"prompt-source.txt").read_text()
    data, score = load("answers.json"), load("spec-score.json")
    lines = [(int(x), int(y)) for x,y in re.findall(r'(?m)^记录(\d+)，[^。\n]+，盘点数(\d+)。$', source)]
    assert [i for i,_ in lines] == list(range(data["rows"]))
    ask = re.search(r'依次查出记录([\d、]+)的盘点数。', source)
    items = list(map(int, ask[1].split("、")))
    assert len(set(items)) == 4 and items == data["indices"]
    numbers = [str(lines[i][1]) for i in items]
    assert numbers == list(map(str,data["values"])) == score["expected"]
    gold = "|".join(numbers)
    events = [json.loads(l[5:]) for l in (d/"response.sse").read_text().splitlines()
              if l.startswith("data:") and l[5:].strip() not in ("","[DONE]")]
    text = "".join(e.get("content","") for e in events if not e.get("stop"))
    tokens = [i for e in events if not e.get("stop") for i in e.get("tokens", [])]
    assert tokens == score["token_ids"] and text == score["text"]
    fields = text.strip().split("|")
    shape = bool(re.fullmatch(r"\d{4}(?:\|\d{4}){3}",text.strip()))
    result = dict(run=d.name, rows=len(lines), indices=items, source_sha256=sha256(source.encode()).hexdigest(),
                  prompt_n=score["actual_size"], expected=gold, output=text, shape=shape,
                  exact=text.strip()==gold, ids=tokens)
    if shape:
        result["per_item"] = [a==b for a,b in zip(numbers,fields)]
        assert sum(result["per_item"]) == score["content_correct"]
        result["matching_rows"] = [[i for i,v in lines if str(v)==a] for a in fields]
    assert result["exact"] == score["correct"]
    if not (d/"logits.f32").exists():
        assert not (d/"answer-tokens.json").exists()
        return result

    ref = load("answer-tokens.json")
    assert ref["reference"] == gold
    labels = ref["ids"]
    assert labels
    log = []
    first = None
    with (d/"logits.f32").open("rb") as f:
        while header := f.read(12):
            i = len(log)
            slot,pos,n = unpack("<iii",header)
            assert (slot,pos,n)==(0,i,129280), (slot,pos,n,i)
            raw = f.read(n*4)
            values = memoryview(raw).cast("f")
            assert len(values) == n and all(map(math.isfinite,values))
            top = max(range(n),key=values.__getitem__)
            if i < len(tokens):
                assert tokens[i] == top, (d,i,tokens[i],top)
            row = dict(i=i, top=top, sha256=sha256(raw).hexdigest())
            # 一旦生成前缀不同，后面各步的分布就不能当作正确前缀下的条件分布。
            if first is None and i < len(labels):
                label = labels[i]
                row.update(gold=label, rank=1+sum(x>values[label] for x in values),
                           gap=values[top]-values[label])
                if label != top:
                    first = row
            log.append(row)
    assert len(tokens) <= len(log) <= len(tokens)+1 and log
    result.update(gold_ids=labels, first_miss=first, logits=log)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [inspect(run) for run in args.runs]
    with args.out.open("x") as f:
        json.dump(rows,f,ensure_ascii=False,indent=2)
        f.write("\n")
    for r in rows:
        print(r["run"][-6:],r["expected"],r["output"],r.get("per_item"),r.get("first_miss"))
