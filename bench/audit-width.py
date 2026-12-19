"""核对真实宽度、置信度截断、空草稿开销和逐轮提交。使用原始 SSE 独立重评清单。"""
import argparse
import json
import math
from pathlib import Path
import runpy
import shlex
from run_retrieval import grade

audit = runpy.run_path(str(Path(__file__).with_name("audit-1214.py")))
parse = audit["parse_rows"]


def inspect(d):
    row = audit["check"](d)
    args = shlex.split((d/"command.sh").read_text())
    def value(key):
        return args[args.index(key)+1]

    method = value("--spec-type")
    assert method in ("none", "ngram-simple", "draft-dspark")
    assert not any(a.startswith("INFERSSD_DRAFT_POLICY=") for a in args)
    width = int(value("--spec-draft-n-max")) if method == "draft-dspark" else 0
    threshold = float(value("--spec-draft-p-min")) if width else None
    floor = int(value("--spec-draft-n-min")) if width else 0
    if width:
        assert 1 <= floor <= width
    log = (d/"server.log").read_text(errors="replace")
    calls = []
    pending = None
    for line in log.splitlines():
        if "[dspark_conf]" in line:
            assert width and not pending
            pending, = parse(line, "[dspark_conf]")
            assert float(pending["p_min"]) == threshold
            assert 0 <= int(pending["got"]) <= int(pending["count"]) <= width
        elif "[ssd_empty_draft]" in line:
            event, = parse(line, "[ssd_empty_draft]")
            if width:
                assert pending and int(pending["got"]) < floor
            calls.append(dict(offered=0, accepted=0, replay_rows=0, draft_ms=float(event["draft_ms"]),
                              recompute_ms=0., confidence=pending, pos=int(event["pos"])))
            pending = None
        elif "speculative block audit:" in line:
            block, = parse(line, "speculative block audit:")
            offered, accepted = int(block["proposed"]), int(block["accepted"])
            assert 0 <= accepted <= offered and offered > 0
            if width:
                assert pending and offered <= int(pending["got"])
            calls.append(dict(offered=offered, accepted=accepted, replay_rows=int(block["replay_rows"]),
                              draft_ms=float(block["draft_ms"]), recompute_ms=float(block["recompute_ms"]),
                              confidence=pending, step_ms=float(block["step_ms"])))
            pending = None
    assert not pending and (method != "none" or not calls)
    assert len([v for v in calls if v["offered"]]) == row["blocks"]
    assert math.isclose(sum(v["draft_ms"] for v in calls if v["offered"]), row["verified_draft_ms"])
    assert math.isclose(sum(v["draft_ms"] for v in calls), row["draft_total_ms"])
    assert sum(v["offered"] == 0 for v in calls) == row["empty_draft_calls"]
    assert math.isclose(sum(v["recompute_ms"] for v in calls), row["rollback_total_ms"])
    assert all(math.isfinite(v[k]) and v[k] >= 0 for v in calls for k in ("draft_ms","recompute_ms"))
    if row["task"] == "retrieval":
        sse = (d/"response.sse").read_text().splitlines()
        chunks = [json.loads(s[5:]) for s in sse if s.startswith("data:") and s[5:].strip() not in ("","[DONE]")]
        scored = grade("".join(r.get("content","") for r in chunks if not r["stop"]),
                       json.loads((d/"answers.json").read_bytes()))
        client = json.loads((d/"spec-score.json").read_bytes())
        assert all(client[k] == v for k,v in scored.items())
    strict = row.get("correct") == row["total"] and row.get("format_ok") if row["task"] == "retrieval" \
             else row["content_correct"] == row["total"]
    return dict(run=d.name, method=method, width=width, floor=floor, threshold=threshold, strict=strict,
                offered=sum(t["offered"] for t in calls), accepted=sum(t["accepted"] for t in calls),
                empty=sum(t["offered"] == 0 for t in calls), total_draft_ms=sum(t["draft_ms"] for t in calls),
                calls=calls, row=row)


def validate_grid(data):
    assert len(data) == 39
    for task, n in (("retrieval",2048), ("copy-exact",2048), ("copy-exact",8192)):
        group = [s for s in data if (s["row"]["task"],s["row"]["prompt_n"]) == (task,n)]
        assert all(s["floor"] == int(s["width"] > 0) for s in group)
        expected = {(w,p) for w in (2,3,5) for p in (0.,.5,.65,.75)} | {(0,None)}
        assert {(s["width"],s["threshold"]) for s in group} == expected
        assert len({s["row"]["input_digest"] for s in group}) == 1
        assert {s["method"] for s in group} == {"none","draft-dspark"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path,nargs="+")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--grid",action="store_true")
    opts = ap.parse_args()
    assert len(set(d.resolve() for d in opts.runs)) == len(opts.runs)
    results = [inspect(d) for d in opts.runs]
    if opts.grid:
        validate_grid(results)
    with opts.out.open("x") as out:
        json.dump(results,out,ensure_ascii=False,indent=2)
        out.write("\n")
    for s in results:
        r=s["row"]
        print(s["run"][-6:], r["task"], r["prompt_n"], s["width"], s["threshold"], s["strict"],
              s["accepted"], s["offered"], s["empty"], round(s["total_draft_ms"]),
              round(r["rollback_total_ms"]), round(r["predicted_per_second"],3),
              round(r["decode_total_gb_per_token"],3))
