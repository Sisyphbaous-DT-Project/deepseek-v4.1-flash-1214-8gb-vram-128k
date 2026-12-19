#!/usr/bin/env python3
"""对照首次越过已分配区间时的 KV 版本和真实截断事件。"""
import argparse
import json
from pathlib import Path
import runpy

base = Path(__file__).resolve().parent
audit = runpy.run_path(str(base/"audit-real-1214.py"))
parse = audit["audit"]["parse_rows"]

def validate(directory):
    report = audit["examine"](directory)
    assert report["correct"] and report["format_ok"] and report["stop"] == "eos"
    assert report["partial"] == report["delta_commits"] > 0 and report["fallback_count"] == 0
    log = (directory/"server.log").read_text(errors="surrogateescape")
    growth = parse(log, "[dsv41_delta] event=bind_after_growth")
    commits = parse(log, "speculative delta commit:")
    partials = [r for r in parse(log, "speculative block audit:") if int(r["partial"])]
    assert len(commits) == len(partials) == report["partial"]
    for cut, block in zip(commits, partials):
        assert int(cut["keep_rows"]) == 1+int(block["accepted"]) == int(block["replay_rows"])
        assert int(cut["verify_last"])-int(cut["P"]) == int(block["proposed"])
    assert growth
    for row in growth:
        assert int(row["before"]) < int(row["current"])
        assert log.index("event=bind_after_growth first="+row["first"]+" ") < log.index(" P="+row["first"]+" C=")
        cut, = [r for r in commits if (r["P"],r["verify_last"]) == (row["first"],row["last"])]
        row["commit"] = cut
    report["growth_and_cut"] = growth
    return report

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rows = [validate(p) for p in args.runs]
    assert len({r["input_digest"] for r in rows}) == len({r["output_digest"] for r in rows}) == 1
    assert any(int(g["commit"]["keep_rows"]) == 3 and int(g["commit"]["dropped_rows"]) == 3
               and int(g["commit"]["C"]) % 2 for r in rows for g in r["growth_and_cut"])
    for r in rows:
        print(r["run"][-6:], r["route_digest"][:9], r["output_digest"][:9], r["partial"],
              r["fallback_count"], r["growth_and_cut"][0]["commit"])
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(rows, out, indent=2, ensure_ascii=False)
        out.write("\n")
