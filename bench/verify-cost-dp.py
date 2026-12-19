"""按恰好接受 j 个的分布枚举所有前缀，对照服务端按存活率求边际价值的动态规划。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import struct
import subprocess
import tempfile

PROBE = r'''
#include "speculative-cost.h"
#include <iostream>
int main() {
    int left, rows, floor, paid;
    double row_ms, draft_ms;
    float confidence[10] = {};
    common_draft_cost c(common_draft_cost::mode::cost_dp, 5);
    c.plain.add(100, 5);
    while (std::cin >> left >> rows >> floor >> paid >> row_ms >> draft_ms) {
        for (int i = 0; i < 5; ++i) {
            std::cin >> c.by_position[i].offered >> c.by_position[i].accepted >> confidence[i*2];
        }
        c.remaining = left;
        c.forecast_cap = rows;
        std::cout << c.cost_width(floor, rows, row_ms, draft_ms, paid ? confidence : nullptr, 2) << '\n';
    }
}
'''


def prefix(values):
    return [1.0]+[min(values[:i+1]) for i in range(len(values))]


def expected(left,rows,floor,paid,price,draft,history,confidence):
    prior = [58,49,44,39,32]
    survival = prefix([(a+prior[i]/64)/(n+1) for i,(n,a) in enumerate(history)])
    actual = prefix(confidence) if paid else survival
    def prob(k,s):
        # 恰好 j 个被接受的概率。第 k 个成功即代表整块成功。
        return [s[j]-s[j+1] for j in range(k)]+[s[k]]
    inf = left < 0 or left > 2*(rows+1)
    if inf:
        unit = min([100]+[(100+draft+k*price)/sum((j+1)*p for j,p in enumerate(prob(k,survival)))
                          for k in range(floor, rows+1)])
        left = rows+1
        cost = [unit*i for i in range(left)]
    else:
        cost = [0.]
    def choices(t,s,setup):
        values={0:100+cost[t-1]}
        for k in range(floor, min(t-1,rows)+1):
            values[k]=100+setup+k*price+sum(p*cost[t-1-j] for j,p in enumerate(prob(k,s)))
        return values
    while len(cost)<left:
        cost.append(min(choices(len(cost),survival,draft).values()))
    result=choices(left,actual,0 if paid else draft)
    return min(result,key=result.get),result


def run(source,header):
    rng=random.Random(41214)
    lines,answers=[],[]
    for left in [-1]+list(range(1,16)):
        for cap in range(1,6):
            for floor in range(1,cap+1):
                for paid in (0,1):
                    for i in range(12):
                        offered=rng.randrange(32)
                        history=[]
                        for j in range(5):
                            accepted=rng.randrange(offered+1)
                            history.append((offered,accepted))
                            offered=rng.randrange(accepted+1)
                        confidence=[struct.unpack("f",struct.pack("f",rng.random()**0.3))[0] for _ in history]
                        row_ms,setup=rng.uniform(6,88),rng.uniform(5,170)
                        lines.append(" ".join(map(str,[left,cap,floor,paid,row_ms,setup]+
                            [v for x,c in zip(history,confidence) for v in (*x,c)])))
                        answers.append(expected(left,cap,floor,paid,row_ms,setup,history,confidence))
    directory=Path(tempfile.mkdtemp(prefix="ds1214-dp-"))
    exe=directory/"compare"
    try:
        h=directory/"speculative-cost.h"
        h.write_bytes(header)
        subprocess.run([os.getenv("CXX","c++"),"-std=c++17","-O1","-Wall","-Wextra","-pedantic","-I",str(directory),
                       "-I",str(source/"engine/common"),"-x","c++","-","-o",str(exe)],input=PROBE.encode(),check=True)
        batch=("\n".join(lines)+"\n").encode()
        results=subprocess.run([str(exe)],input=batch,stdout=subprocess.PIPE,check=True).stdout
        widths=list(map(int,results.split()))
        assert len(widths)==len(answers)
        for i,(decision,(want,opts)) in enumerate(zip(widths,answers)):
            assert decision==want,(i,lines[i],decision,want,opts)
        return dict(trials=len(answers),different=0,widths=[widths.count(i) for i in range(6)],
                    header=hashlib.sha256(header).hexdigest(),inputs=hashlib.sha256(batch).hexdigest(),
                    outputs=hashlib.sha256(results).hexdigest())
    finally:
        exe.unlink(missing_ok=True)
        (directory/"speculative-cost.h").unlink(missing_ok=True)
        directory.rmdir()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tree",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    result=run(args.tree,(args.tree/"engine/common/speculative-cost.h").read_bytes())
    print(result)
    with args.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
