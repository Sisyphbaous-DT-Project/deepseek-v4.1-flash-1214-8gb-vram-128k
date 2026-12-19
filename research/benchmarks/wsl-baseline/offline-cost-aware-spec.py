#!/usr/bin/env python3
"""Read-only, fixed-prefix sensitivity replay of DSpark n=5 audit logs (Python stdlib)."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import median

DEFAULT_RUNS = (
    "spec-zh-dialogue2048-draft-dspark-*49wOp6", "spec-code2048-draft-dspark-*sGrETv",
    "spec-math2048-draft-dspark-*nom4XR", "spec-longread8192-draft-dspark-*",
    "spec-copy2048-draft-dspark-*dsMdSh", "spec-copy2048-draft-dspark-*tUeQuA",
    "spec-copy2048-draft-dspark-*hyogZZ", "spec-copy32768-*DMvovU",
)
MARKER = "speculative block audit:"
CAP = 5
WARM = 2
ALPHA = 0.30
MARGIN = 0.08
PROBE_AFTER = 4
CONTROL_MS = 0.10


def fields(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


@dataclass(frozen=True)
class Block:
    block: int
    proposed: int
    accepted: int
    sampled: int
    partial: int
    draft_len: int
    draft_ms: float
    step_ms: float
    recompute_ms: float
    decode_ms: float | None = None
    ckpt_ms: float = 0.0
    prep_ms: float | None = None
    post_ms: float | None = None
    recomputed: int | None = None
    replay_rows: int | None = None
    accepted_argmax_matched: int | None = None
    accepted_argmax_checked: int | None = None
    sampled_argmax_matched: int | None = None
    sampled_argmax_checked: int | None = None

    @property
    def core(self):
        return self.step_ms - self.draft_ms - self.recompute_ms

    @property
    def verifier(self):
        return min(self.core, self.decode_ms) if self.decode_ms is not None else self.core


def parse_audit(line):
    if MARKER not in line:
        return None
    raw = fields(line.split(MARKER, 1)[1])
    integers = ("block", "proposed", "accepted", "sampled", "partial", "draft_len",
                "recomputed", "replay_rows", "accepted_argmax_matched", "accepted_argmax_checked",
                "sampled_argmax_matched", "sampled_argmax_checked")
    try:
        b = Block(**{k: (int(raw[k]) if k in integers else float(raw[k]))
                     for k in Block.__dataclass_fields__ if k in raw})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid audit row: {line.strip()}") from exc
    timings = (b.draft_ms, b.step_ms, b.recompute_ms, b.decode_ms, b.ckpt_ms, b.prep_ms)
    if not (b.block > 0 and 0 < b.proposed <= b.draft_len and 0 <= b.accepted <= b.proposed
            and b.sampled == b.accepted + 1 and b.partial == int(b.accepted < b.proposed)
            and all(t is None or (math.isfinite(t) and t >= 0) for t in timings)
            and b.core > b.ckpt_ms):
        raise ValueError(f"inconsistent audit row: {line.strip()}")
    for matched, checked, total in ((b.accepted_argmax_matched, b.accepted_argmax_checked, b.accepted),
                                    (b.sampled_argmax_matched, b.sampled_argmax_checked, b.sampled)):
        if (matched is not None or checked is not None) and not (
                matched is not None and checked == total and 0 <= matched <= checked):
            raise ValueError(f"inconsistent argmax audit: {line.strip()}")
    return b


def parse_telemetry(path):
    report = {"events": Counter(), "decode_rows": Counter(), "decode_events": 0,
              "decode_tokens_seen": 0, "decode_epoch_positions": 0, "malformed": 0,
              "scraped_place_keys": [], "settings": {}, "prefill_read_bytes": 0}
    sums = ("read_bytes", "demand_bytes", "read_requests", "vram_hits", "cache_hits",
            "cache_misses", "wait_io_us", "wall_us", "compute_us")
    report.update(dict.fromkeys(sums, 0))
    positions, keys, tokens = set(), set(), set()
    report["present"] = path.is_file()
    if not report["present"]:
        return report
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                e = json.loads(line)
                if not isinstance(e, dict) or not isinstance(e.get("ev"), str):
                    raise ValueError("event type missing")
            except ValueError:
                report["malformed"] += 1
                continue
            kind = e["ev"]
            report["events"][kind] += 1
            if kind == "ssd.settings":
                keep = ("prefetch.depth", "prefetch.readers", "vram.budget", "host.cache_max_bytes")
                report["settings"] = {k: e.get("values", {}).get(k) for k in keep}
            elif kind == "ssd.prefill.layer":
                report["prefill_read_bytes"] += e.get("read_bytes", 0)
            elif kind == "ssd.place.layer" and e.get("decode"):
                report["decode_events"] += 1
                report["decode_rows"][e.get("rows", "unknown")] += 1
                keys.update(e)
                if e.get("has_token", True) and e.get("token") is not None:
                    tokens.add(e["token"])
                    positions.add((e.get("epoch"), e["token"]))
                for k in sums:
                    report[k] += e.get(k, 0)
    report["decode_tokens_seen"] = len(tokens)
    report["decode_epoch_positions"] = len(positions)
    report["scraped_place_keys"] = sorted(keys)
    return report


def read_json(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return {}  # A live writer may not have finished the JSON document.


def load_run(path):
    blocks, eval_ms, eval_n, prefetch = [], None, None, None
    request_ids, warnings = set(), []
    with (path / "server.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if MARKER in line:
                if not line.endswith("\n"):
                    warnings.append("incomplete final audit line ignored")
                    continue
                blocks.append(parse_audit(line))
                request_ids.add(line.split(MARKER, 1)[0].strip())
            if match := re.search(r"^\s*eval time\s*=\s*([0-9.]+) ms\s*/\s*(\d+) tokens", line):
                eval_ms, eval_n = float(match[1]), int(match[2])
            if "[ssd_cpu_sink_prefetch]" in line:
                raw = fields(line)
                if raw.get("reason") == "destroy" and "reader_bytes" in raw:
                    prefetch = int(raw["reader_bytes"])
    if len(request_ids) > 1 or [b.block for b in blocks] != list(range(1, len(blocks) + 1)):
        raise ValueError("expected an ordered single request starting at block 1")
    summary = read_json(path / "summary.json")
    completion = read_json(path / "completion.json")
    score = read_json(path / "spec-score.json")
    meta = {**(score.get("engine") or {}), **(completion.get("timings") or {})}
    for k in ("prompt_n", "predicted_n", "predicted_ms", "draft_n", "draft_n_accepted"):
        if k not in meta and summary.get(k) is not None:
            meta[k] = summary[k]
    full_n, full_ms = meta.get("predicted_n", eval_n), meta.get("predicted_ms", eval_ms)
    stop = completion.get("stop_type") or score.get("stop_type") or summary.get("stop_type")
    telemetry = parse_telemetry(path / "telemetry.jsonl")
    telemetry["prefetch_reader_bytes_request_unattributed"] = prefetch
    for k in ("content_correct", "total", "wall_s", "first_token_s"):
        meta[k] = score.get(k, summary.get(k))
    return blocks, full_n, full_ms, stop, telemetry, meta, warnings


@dataclass(frozen=True)
class Scenario:
    verifier_width_share: float = 0.35
    draft_fixed_share: float = 0.75
    plain_multiplier: float = 1.0
    unknown_tail_credit: float = 0.0


def model_costs(n, draft5, core5, verify5, ckpt, scenario):
    if n == 0:
        return max(1.0, (core5 - verify5 * scenario.verifier_width_share - ckpt)
                   * scenario.plain_multiplier)
    draft = draft5 * (scenario.draft_fixed_share + (1 - scenario.draft_fixed_share) * n / CAP)
    return draft + core5 - verify5 * scenario.verifier_width_share * (1 - n / CAP)


def simulate_block(b, n, scenario):
    """Return cost to cover this exact logged span and first-step observed accepts."""
    if not 0 <= n <= b.proposed == CAP:
        raise ValueError("replay requires an n=5 logged block and 0 <= action <= 5")
    if n == b.proposed:
        return b.step_ms, b.accepted
    a = min(n, b.accepted)
    plain = model_costs(0, b.draft_ms, b.core, b.verifier, b.ckpt_ms, scenario)
    first = model_costs(n, b.draft_ms, b.core, b.verifier, b.ckpt_ms, scenario)
    if a < n:
        first += b.recompute_ms  # same prefix/replay row count as the logged rejection
    unseen = b.sampled - (1 + a)
    bridge = plain - scenario.unknown_tail_credit * max(0.0, plain - b.step_ms / b.sampled)
    return first + unseen * bridge, a


def expected_commit(survival, n):
    return 1 + sum(survival[1:n + 1])


class Controller:
    def __init__(self, policy, scenario):
        self.policy, self.scenario = policy, scenario
        self.p, self.skips, self.low_streak = 0.80, 0, 0
        self.good, self.risk = [0.0] * CAP, [0.0] * CAP
        self.profile = None
        self.replay_ms = {}

    def survival(self):
        s = [1.0]
        for hit, risk in zip(self.good, self.risk):
            s.append(s[-1] * (hit + 1.5) / (risk + 2.0))
        return s

    def choose(self, index):
        if self.policy == "fixed5" or index <= WARM or self.profile is None:
            return CAP
        if self.skips >= PROBE_AFTER:
            return CAP
        if self.policy == "ema":
            return 0 if self.p < 0.25 else (2 if self.p < 0.55 else CAP)
        s = self.survival()
        draft, core, verify, ckpt = self.profile
        rates = [1 / (model_costs(0, draft, core, verify, ckpt, self.scenario) + CONTROL_MS)]
        for n in range(1, CAP + 1):
            rollback = sum((s[j] - s[j + 1]) * self.replay_ms.get(j + 1, core * (0.25 + 0.07 * j))
                           for j in range(n))
            time = model_costs(n, draft, core, verify, ckpt, self.scenario) + rollback + CONTROL_MS
            rates.append(expected_commit(s, n) / time)
        best = max(range(CAP, -1, -1), key=rates.__getitem__)
        if best == 0 and self.low_streak < 2:
            best = max(range(CAP, 0, -1), key=rates.__getitem__)
        return best if rates[best] >= (1 + MARGIN) * rates[CAP] else CAP

    def observe(self, b, n, accepted):
        if not n:
            self.skips += 1
            return
        self.skips = 0
        self.low_streak = self.low_streak + 1 if accepted == 0 else 0
        self.p = (1 - ALPHA) * self.p + ALPHA * accepted / n
        for j in range(CAP):
            self.good[j] *= 1 - ALPHA
            self.risk[j] *= 1 - ALPHA
            if j < n and j <= accepted:
                self.risk[j] += 1
                self.good[j] += j < accepted
        # For this replay, use only actual width-5 observations to update the timing profile.
        if n == CAP and b.block > 1:
            values = (b.draft_ms, b.core, b.verifier, b.ckpt_ms)
            if self.profile is None or b.block == WARM:
                self.profile = values
            else:
                self.profile = tuple((1 - ALPHA) * x + ALPHA * y for x, y in zip(self.profile, values))
        if accepted < n and b.block > WARM:
            rows = accepted + 1
            old = self.replay_ms.get(rows, b.recompute_ms)
            self.replay_ms[rows] = (1 - ALPHA) * old + ALPHA * b.recompute_ms


def replay(blocks, policy, predicted_n, predicted_ms, scenario):
    c = Controller(policy, scenario)
    ms, used = 0.0, []
    for b in blocks:
        n = c.choose(b.block)
        cost, accepted = simulate_block(b, n, scenario)
        ms += cost + (CONTROL_MS if policy != "fixed5" else 0.0)
        used.append(n)
        c.observe(b, n, accepted)
    audit_n = sum(b.sampled for b in blocks)
    audit_ms = sum(b.step_ms for b in blocks)
    # Caller checks reconciliation; use a signed residual so the fixed policy exactly reproduces wall time.
    total = ms + (predicted_ms - audit_ms if predicted_ms is not None else 0.0)
    tokens = predicted_n if predicted_n is not None else audit_n
    return {"tokens": tokens, "ms": total, "ms_per_token": total / tokens,
            "speedup": (predicted_ms if predicted_ms is not None else audit_ms) / total,
            "actions": Counter(used), "trace": used}


def pearson(pairs):
    if len(pairs) < 2:
        return None
    x, y = zip(*pairs)
    dx = [a - sum(x) / len(x) for a in x]
    dy = [b - sum(y) / len(y) for b in y]
    scale = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return sum(a * b for a, b in zip(dx, dy)) / scale if scale else None


def lag_stats(blocks):
    rates = [b.accepted / b.proposed for b in blocks]
    pairs = list(zip(rates, rates[1:]))
    zero, positive = ([b for a, b in pairs if a == 0], [b for a, b in pairs if a > 0])
    def mean(xs):
        return sum(xs) / len(xs) if xs else None
    return {"pairs": len(pairs), "pearson": pearson(pairs),
            "persistence_mae": mean([abs(b - a) for a, b in pairs]),
            "running_mean_mae": mean([abs(b - mean(rates[:i + 1])) for i, (_, b) in enumerate(pairs)]),
            "next_after_zero": [len(zero), mean(zero)], "next_after_nonzero": [len(positive), mean(positive)]}


def describe(values):
    xs = sorted(x for x in values if x is not None)
    if not xs:
        return None
    return {"n": len(xs), "min": xs[0], "p50": median(xs), "p90": xs[math.ceil(.9 * len(xs)) - 1],
            "max": xs[-1], "sum": sum(xs), "mean": sum(xs) / len(xs)}


def summarize(path):
    blocks, n, ms, stop, tel, meta, warnings = load_run(path)
    out = {"run": path.name, "stop": stop, "reported_n": n, "reported_ms": ms, "meta": meta,
           "warnings": warnings, "telemetry": tel, "blocks": [asdict(b) for b in blocks]}
    if not blocks:
        out["warnings"].append("no audit blocks yet")
        return out
    sampled, step = sum(b.sampled for b in blocks), sum(b.step_ms for b in blocks)
    out["audit_n"], out["audit_ms"] = sampled, step
    out["uncovered_tokens"] = n - sampled if n is not None else None
    out["wall_residual_ms"] = ms - step if ms is not None else None
    out["distributions"] = {k: Counter(getattr(b, k) for b in blocks)
                            for k in ("proposed", "accepted", "sampled", "partial", "draft_len")}
    out["times"] = {scope: {k: describe(getattr(b, k) for b in rows)
                            for k in ("draft_ms", "decode_ms", "step_ms", "recompute_ms")}
                    for scope, rows in (("all", blocks), ("steady", blocks[WARM:]),
                                        ("partial_steady", [b for b in blocks[WARM:] if b.partial]),
                                        ("full_steady", [b for b in blocks[WARM:] if not b.partial]))}
    out["lag"] = lag_stats(blocks)
    argmax = {}
    for b in blocks:
        a = argmax.setdefault(str(b.draft_len), [0, 0, 0, 0, 0])
        a[0] += 1
        a[1] += b.accepted_argmax_matched or 0
        a[2] += b.accepted_argmax_checked or 0
        a[3] += b.sampled_argmax_matched or 0
        a[4] += b.sampled_argmax_checked or 0
    out["argmax_by_draft_len"] = argmax
    if tel["decode_events"]:
        out["decode_read_GB_per_reported_token"] = tel["read_bytes"] / (1e9 * n) if n else None
        out["decode_routed_GB_per_reported_token"] = tel["demand_bytes"] / (1e9 * n) if n else None
        prefetch = tel["prefetch_reader_bytes_request_unattributed"]
        out["read_amplification_proxy"] = (1 + prefetch / tel["read_bytes"]
                                           if tel["read_bytes"] and prefetch is not None else None)
    eligible = all(b.proposed == b.draft_len == CAP for b in blocks)
    recon = (n is None or n >= sampled) and (ms is None or ms >= step - 1.0)
    for key, observed in (("draft_n", sum(b.proposed for b in blocks)),
                          ("draft_n_accepted", sum(b.accepted for b in blocks))):
        if meta.get(key) is not None and meta[key] != observed:
            recon = False
            out["warnings"].append(f"{key} mismatch: completion {meta[key]}, audit {observed}")
    if not eligible or not recon:
        out["warnings"].append("replay ineligible: non-n=5 trace or conflicting audit/completion totals")
        return out
    if n is None or ms is None:
        out["warnings"].append("partial capture: replay is limited to audited spans")
        n, ms = None, None
    default = Scenario()
    scenarios = [Scenario(*args) for args in product((0.0, .35, .65), (.50, .75, 1.0),
                                                     (.8, 1.0, 1.2), (0.0, .5))]
    out["scenario"] = asdict(default)
    out["replay"] = {p: replay(blocks, p, n, ms, default) for p in ("fixed5", "ema", "cost")}
    for p in ("ema", "cost"):
        values = [replay(blocks, p, n, ms, s)["speedup"] for s in scenarios]
        conservative = [v for v, s in zip(values, scenarios) if s.unknown_tail_credit == 0]
        out["replay"][p]["speedup_sensitivity_54"] = [min(values), max(values)]
        out["replay"][p]["speedup_plain_tail_27"] = [min(conservative), max(conservative)]
    return out


def print_report(out):
    print(f"\n{out['run']} | stop={out['stop']} | report={out['reported_n']} tok / {out['reported_ms']} ms")
    for warning in out["warnings"]:
        print(f"  WARNING: {warning}")
    if not out["blocks"]:
        return
    print(f"  audit={len(out['blocks'])} blocks / {out['audit_n']} sampled / {out['audit_ms']:.3f} ms; "
          f"uncovered={out['uncovered_tokens']} tokens / {out['wall_residual_ms']} ms")
    print("  accepted sequence:", " ".join(str(b["accepted"]) for b in out["blocks"]))
    print("  distributions:", {k: dict(sorted(v.items())) for k, v in out["distributions"].items()})
    print("  argmax by width [blocks, accepted match/check, sampled match/check]:", out["argmax_by_draft_len"])
    for label, times in out["times"].items():
        print(f"  {label} med/p90 ms:", {k: [round(v['p50'], 3), round(v['p90'], 3)] if v else None
                                             for k, v in times.items()})
    print("  lag:", out["lag"])
    tel = out["telemetry"]
    print("  telemetry events:", dict(tel["events"]), "decode rows:", dict(tel["decode_rows"]),
          "decode epoch positions:", tel["decode_epoch_positions"], "malformed:", tel["malformed"])
    print("  GB/tok physical demand, routed demand, amplification proxy:",
          *(out.get(k) for k in ("decode_read_GB_per_reported_token", "decode_routed_GB_per_reported_token",
                                 "read_amplification_proxy")))
    for p, r in out.get("replay", {}).items():
        bounds = r.get("speedup_sensitivity_54")
        span = f" [{bounds[0]:.3f}, {bounds[1]:.3f}]" if bounds else ""
        print(f"  {p:6s} {r['ms_per_token']:8.2f} ms/tok {r['speedup']:.4f}x{span}; "
              f"actions={dict(sorted(r['actions'].items()))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="*", type=Path, help="single-request run directories; default is the named study cohort")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--json", action="store_true", help="emit audit rows, diagnostics and replay to stdout as JSON")
    args = ap.parse_args()
    paths = list(dict.fromkeys(args.runs or [p for pat in DEFAULT_RUNS for p in sorted(args.root.glob(pat)) if p.is_dir()]))
    if not paths:
        ap.error("no matching run directories; specify --root or explicit directories")
    for path in paths:
        if not (path / "server.log").is_file():
            ap.error(f"missing {path / 'server.log'}")
    try:
        results = [summarize(path) for path in paths]
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        for run in results:
            print_report(run)


if __name__ == "__main__":
    main()
