"""从原始 SSE、请求与遥测验证单槽复用及可重复性。"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

summary = runpy.run_path(str(Path(__file__).with_name("summarize-spec-run.py")))["summarize"]


def read_case(p):
    req = json.loads((p / "request.json").read_bytes())
    events = [json.loads(b[5:]) for b in (p / "response.sse").read_bytes().splitlines()
              if b.startswith(b"data:") and b[5:].strip() not in (b"", b"[DONE]")]
    end = events.pop()
    assert end["stop"] and end == json.loads((p / "completion.json").read_bytes())
    assert all(not e["stop"] for e in events)
    assert end["id_slot"] == 0 and not end.get("truncated", False)
    ids = [token for e in events for token in e["tokens"]]
    t = end["timings"]
    assert end["stop_type"] == "limit" and len(ids) == req["n_predict"] == t["predicted_n"]
    assert t["cache_n"] + t["prompt_n"] == len(req["prompt"])
    assert req["cache_prompt"] == (t["cache_n"] > 0)
    probs = [e["top_logprobs"] for z in events for e in z.get("completion_probabilities", [])]
    if req.get("n_probs"):
        assert len(probs) == len(ids) and all(len(e) == req["n_probs"] for e in probs)
    return dict(request=req, tokens=ids, cache=t["cache_n"], probabilities=probs,
                prompt_tps=t["prompt_per_second"], decode_tps=t["predicted_per_second"])


def compare(a, b):
    assert a["request"] == dict(b["request"], cache_prompt=a["request"]["cache_prompt"])
    x, y = a["tokens"], b["tokens"]
    p, q = a["probabilities"], b["probabilities"]
    assert len(x) == len(y)
    return dict(equal=x == y, first_diff=next((i for i in range(len(x)) if x[i] != y[i]), None),
                top_equal=p == q if p and q else None)


def audit(d):
    m = d / "multiturn"
    fixed = (m / "fixed.json").exists()
    src = json.loads((m / ("fixed.json" if fixed else "multiturn.json")).read_bytes())
    times = src if fixed else {t["label"].replace("_root", ""): t for t in src["turns"]}
    cases = {k: read_case(m / k) for k in times}
    if fixed:
        assert cases["prefix"]["request"]["prompt"] == cases["split"]["request"]["prompt"][:99]
        assert cases["split"]["cache"] == 99
        comparisons = {k: compare(v, cases["cold1"]) for k, v in cases.items() if k != "prefix"}
    else:
        for before, after in [("turn1", "turn2_warm"), ("turn2_warm", "turn3_warm")]:
            r = cases[before]
            full = r["request"]["prompt"] + r["tokens"]
            assert full == cases[after]["request"]["prompt"][:len(full)]
            assert cases[after]["cache"] == len(full) - 1
        comparisons = {"warm_vs_cold": compare(cases["turn3_warm"], cases["turn3_cold"])}
        assert comparisons["warm_vs_cold"]["equal"] == src["outputs_equal"]
    totals = summary(d)
    resources = {k: totals[k] for k in ("prefill_read_bytes", "decode_read_bytes", "prefetch_reader_bytes",
                 "proc_io_read_gb", "decode_wait_io_s", "mem_available_min_gib", "vmhwm_max_gib")}
    gpu = [int(l.split(",")[1].split()[0]) for l in (d / "gpu.csv").read_text().splitlines()[1:]
           if len(l.split(",")) == 7 and l.split(",")[1].strip().split()[0].isdigit()]
    resources["gpu_used_peak_mib"] = max(gpu) if gpu else None
    for k, r in cases.items():
        r.update({f: times[k][f] for f in ("first_token_s", "wall_s")})
        assert 0 < r["first_token_s"] <= r["wall_s"]
        r["prompt_hash"] = hashlib.sha256(json.dumps(r["request"]["prompt"]).encode()).hexdigest()
    return dict(resources=resources, comparisons=comparisons, cases=cases)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report = {}
    for d in args.runs:
        r = audit(d)
        report[d.name] = r
        print(d.name, r["comparisons"])
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
