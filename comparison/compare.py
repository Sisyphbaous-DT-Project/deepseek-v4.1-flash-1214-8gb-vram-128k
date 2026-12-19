"""Check the published records, then recompute ratios from raw timings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def verify(score, n):
    t = score["engine"]
    assert t["prompt_n"] == n and not t["cache_n"]
    assert t["predicted_n"] == len(score["token_ids"]) > 1
    for key in ("prompt", "predicted"):
        rate = 1000 * t[key+"_n"] / t[key+"_ms"]
        assert abs(t[key+"_per_second"] - rate) < 0.001
    return t


def archived(name):
    p = HERE / name
    score = read(p / "score.json")
    req = read(p / "request.json")
    assert len(req["prompt"]) == 65536 and not req["cache_prompt"]
    assert score["content_correct"] == 4
    verify(score, 65536)
    samples = [list(map(int, row.split())) for row in (p / "resources.tsv").read_text().splitlines() if row]
    score["read_bytes"] = max(row[6] for row in samples)
    score["peak_rss_kib"] = max(row[4] for row in samples)
    with (p / "gpu.csv").open() as fp:
        rows = csv.reader(fp)
        next(rows)
        score["vram"] = max(int(row[1].strip().split()[0]) for row in rows if row)
    return score


def values(s):
    return dict(prefill=s["engine"]["prompt_per_second"], decode=s["engine"]["predicted_per_second"],
                first_s=s["first_token_s"], request_s=s["wall_s"], reads_GB=s["read_bytes"]/1e9,
                host_GiB=s["peak_rss_kib"]/2**20, vram_MiB=s.get("vram"))


def report(label, base, candidate):
    print("\n" + label)
    print(f"{'Metric':15} {'Upstream':>12} {'v28':>12} {'v28 / old':>12} {'Change':>12}")
    for key, b in values(candidate).items():
        a = values(base)[key]
        if b is not None:
            print(f"{key:15} {a:12.4f} {b:12.4f} {b/a:11.3f}x {100*(b/a-1):+11.2f}%")
    print("Content:", candidate["content_correct"], "/ 4. Strict format:", candidate["format_ok"])
    print("Output tokens:", base["engine"]["predicted_n"], candidate["engine"]["predicted_n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=HERE / "replay" / "score.json")
    args = parser.parse_args()
    old = archived("upstream")
    digest = hashlib.sha256((HERE / "upstream/request.json").read_bytes()).hexdigest()
    new = read(args.replay)
    assert new["request_sha256"] == digest
    verify(new, 65536)
    print("Matching token IDs:", old["token_ids"] == new["token_ids"])
    report("64K: identical request bytes, independently timed", old, new)
    report("64K: different fixtures of the same length", old, archived("release"))
    q = read(HERE.parent/"evidence/CP503-final128.json")[0]
    assert q["prompt_n"] == 131072 and q["correct"] and q["format_ok"]
    print(f"128K: {q['prompt_per_second']:.3f} tok/s, TTFT {q['first_token_s']:.2f}s")
    second = read(HERE / "replay/verified-128k.json")[0]
    assert second["correct"] and second["format_ok"] and second["prompt_n"] == q["prompt_n"]
    assert second["input_digest"] == q["input_digest"]
    assert second["output_digest"] == q["output_digest"]
    print(f"128K public build: {second['prompt_per_second']:.3f} tok/s, TTFT {second['first_token_s']:.2f}s")
    for label in ("prefill-32k", "suffix-2k", "code-2k"):
        score = read(HERE / (label+".json"))["metrics"]
        t = verify(score, 32768 if label=="prefill-32k" else 2048)
        print(f"{label}: {t['prompt_per_second']:.3f} PP, {t['predicted_per_second']:.3f} TG")
    copies = [r for r in read(HERE.parent/"evidence/CP494-capacity.json")
              if r["cache"]["budget_bytes"] == 13 * 2**30]
    assert len(copies) == 4 and len({r["output_digest"] for r in copies}) == 1
    print(f"13 GiB cache, n={len(copies)}: {mean(r['predicted_per_second'] for r in copies):.4f} TG")


if __name__ == "__main__":
    main()
