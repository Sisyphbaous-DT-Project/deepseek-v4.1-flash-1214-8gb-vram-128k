"""Compare two fixed single-pass window runs, excluding initialization and appended turns."""
import argparse
import json
from pathlib import Path
import re
import runpy

base = Path(__file__).resolve().parent
replay = runpy.run_path(str(base / "audit-p04.py"))
summary = runpy.run_path(str(base / "summarize-spec-run.py"))["summarize"]


def inspect(run):
    d = run / "multiturn"
    root = replay["read_case"](d / "root")
    window = json.loads((d / "window.json").read_bytes())
    log = (run / "server.log").read_text(errors="replace")
    # Exclude the calibration request and all subsequent turns.
    main = log.split("| new prompt,", 2)[1].split("event=release selected_ubatch", 1)[0]
    rows = []
    for line in main.splitlines():
        if "[ssd_prefill_union]" in line:
            rec = dict(re.findall(r"(\w+)=(\w+)", line))
            for key in ("rows", "tile", "ranks", "live", "union", "separate", "layer"):
                rec[key] = int(rec[key])
            assert rec["ranks"] == 6 and rec["live"] == rec["rows"] * 6, rec
            assert 0 < rec["union"] <= rec["separate"] <= rec["live"]
            rows.append(rec)
    assert rows and rows[0]["layer"] == 0 and rows[-1]["layer"] == 39
    assert sum(x["rows"] for x in rows if x["layer"] == 0) == window["rows"]
    assert set(r["layer"] for r in rows) == set(range(40))
    root_summary = window["cases"]["root"]
    assert root_summary["tokens"] == root["tokens"] and not root["cache"]
    stats = summary(run)
    totals = {k: stats.get(k) for k in ("prefill_read_bytes","decode_read_bytes","prefetch_reader_bytes",
              "decode_wait_io_s","mem_available_min_gib","vmhwm_max_gib","gpu_used_peak_mib",
              "proc_io_read_gb","proc_io_minus_expert_gb","prefetch_timely","prefetch_useful")}
    totals.update(union=sum(x["union"] for x in rows), separate=sum(x["separate"] for x in rows),
                  live=sum(x["live"] for x in rows), first_token_s=root_summary["first_token_s"],
                  wall_s=root_summary["wall_s"], prefill_tps=root["prompt_tps"], decode_tps=root["decode_tps"])
    return dict(name=run.name, root=root, routes=rows, metrics=totals,
                tiling=[l for l in main.splitlines() if "[ssd_attn_window]" in l],
                groups=[l for l in main.splitlines() if "[ssd_prefill_group]" in l],
                hashes=(run / "hashes.txt").read_text().splitlines())


def compare(a, b):
    assert a["root"]["request"] == b["root"]["request"]
    result = replay["compare"](a["root"], b["root"])
    same_shape = [(r["layer"],r["rows"]) for r in a["routes"]] == [(r["layer"],r["rows"]) for r in b["routes"]]
    result["same_shape"] = same_shape
    if same_shape:
        for key in ("ids", "weights"):
            mismatches = [r["layer"] for r,s in zip(a["routes"],b["routes"]) if r[key] != s[key]]
            result[key + "_different_layers"] = mismatches
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [inspect(r) for r in args.runs]
    comparisons = [compare(runs[0], b) for b in runs[1:]]
    for data in runs:
        print(data["name"], data["metrics"], data["tiling"][:1])
    print(comparisons)
    args.out.write_text(json.dumps(dict(runs=runs, comparisons=comparisons), indent=2, ensure_ascii=False) + "\n")
