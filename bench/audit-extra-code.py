"""按题意从独立参考实现生成附加样本，重新执行已归档代码。"""
from pathlib import Path
import argparse
import hashlib
import json
from itertools import groupby, product
import random
import re
from grade_function import evaluate


def suite(task):
    rng=random.Random(121412)
    if task=="code-windows":
        inputs=[list(s) for n in range(6) for s in product((None,-1,0,1,5),repeat=n)]
        for _ in range(128):
            inputs.append([rng.choice((None,0,-1,4,7,11,2**70)) for _ in range(rng.randrange(10,119))])
        for xs in inputs:
            expected=[]
            for positive,group in groupby(enumerate(xs),key=lambda x:x[1] is not None and x[1]>0):
                rows=list(group)
                if positive and len(rows)>=2:
                    expected.append([rows[0][0],rows[-1][0]+1,max(v for _,v in rows)])
            yield [xs,expected]
        return
    inputs=[list(seq) for n in range(8) for seq in product((-2,0,3),repeat=n)]
    for _ in range(128):
        xs=[rng.choice((-2**65, -7, -1, 0, 12, 2**65, rng.randrange(-1000,1000))) for i in range(rng.randrange(8,129))]
        xs.extend([xs[-1]] * rng.randrange(1,12))
        inputs.append(xs)
    for xs in inputs:
        if task=="code-unique":
            values=sorted(set(xs))
            expected=values[-2] if len(values)>=2 else None
        elif task=="code-fix":
            expected=max((len(list(g)) for _,g in groupby(xs)),default=0)
        else:
            raise ValueError(task)
        yield [xs,expected]


def check(path):
    record=json.loads((path/"spec-score.json").read_bytes())
    name={"code-unique":"second_largest","code-fix":"longest_run","code-windows":"alarm_windows"}[record["task"]]
    block=re.fullmatch(r"\s*\x60{3}(?:python|py)\s*(.*?)\s*\x60{3}\s*",record["text"],re.S|re.I)
    if not block:
        return dict(run=path.name,format_ok=False,passed=0)
    tests=list(suite(record["task"]))
    result=evaluate(block[1],name,tests,preserve_input=record["task"] in ("code-unique","code-windows"))
    return dict(run=path.name,format_ok=True,task=record["task"],code_sha=hashlib.sha256(block[1].encode()).hexdigest(),
                suite_sha=hashlib.sha256(json.dumps(tests).encode()).hexdigest(),**result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("runs",nargs="+",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    reports=[check(path) for path in args.runs]
    with args.out.open('x') as out:json.dump(reports,out,indent=2)
    for report in reports:print(report["run"][-6:],report["passed"],report.get("total"),report.get("error"))
    if not all(r["format_ok"] and r["evaluated"] and r["passed"]==r["total"] for r in reports):raise SystemExit(3)
