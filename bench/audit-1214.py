"""Reconcile request, terminal SSE, target-verification, prefetch and process measurements."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import runpy
from statistics import mean, stdev

base = Path(__file__).resolve().parent
summary = runpy.run_path(str(base / "summarize-spec-run.py"))["summarize"]


def parse_rows(log, marker):
    return [dict(re.findall(r"(\w+)=([^\s]+)", line)) for line in log.splitlines() if marker in line]


def prefill_layers(log):
    """将权重分组还原为图节点，同时用实际每段读取的并集检查完整性。"""
    result, segments = [], []
    part = None
    for line in log.splitlines():
        if "[ssd_prefill_partition]" in line:
            assert part is None
            part = {k: int(v) for k, v in parse_rows(line, "[ssd_prefill_partition]")[0].items()}
            continue
        if "[ssd_prefill_union]" not in line:
            continue
        item = parse_rows(line, "[ssd_prefill_union]")[0]
        layer, rows = int(item["layer"]), int(item["rows"])
        if part is None:
            assert not segments
            result.append(dict(layer=layer, rows=rows))
            continue
        assert part["layer"] == layer and part["length"] == rows and rows > 0
        assert part["part"] == len(segments) < part["parts"] <= 8
        assert part["distinct"] == int(item["union"])
        assert part["offset"] == sum(p["length"] for p in segments)
        assert (part["rows"] - part["offset"] - rows) % part["micro"] == 0
        assert rows <= part["micro"] or part["distinct"] <= part["limit"]
        if segments:
            assert all(segments[0][k] == part[k] for k in ("layer","rows","micro","parts","limit","cost"))
        segments.append(part)
        if len(segments) == part["parts"]:
            assert sum(p["length"] for p in segments) == part["rows"]
            assert sum(p["distinct"] for p in segments) == part["cost"]
            result.append(dict(layer=layer, rows=part["rows"], segments=segments))
            segments = []
        part = None
    assert part is None and not segments
    return result


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(d):
    request = json.loads((d / "request.json").read_bytes())
    score = json.loads((d / "spec-score.json").read_bytes())
    final = json.loads((d / "completion.json").read_bytes())
    rows = [json.loads(row[5:]) for row in (d / "response.sse").read_bytes().splitlines()
            if row.startswith(b"data:") and row[5:].strip() not in (b"", b"[DONE]")]
    assert rows.pop() == final and final["stop"] and not final.get("truncated")
    assert all(not r["stop"] for r in rows)
    ids = [x for line in rows for x in line.get("tokens", [])]
    assert ids == score["token_ids"]
    tokens = request["prompt"]
    timing = final["timings"]
    assert timing == score["engine"] and timing["cache_n"] == 0 and timing["prompt_n"] == len(tokens)
    assert len(tokens) == score["actual_size"]
    log_file = d / "watchdog.log"
    monitor = log_file.read_text().strip()
    if monitor:
        # The server's /proc entries can disappear after request completion.
        # Keep the notice, and reject any earlier interruption or memory guard.
        end = float((d / "client-end.time").read_text())
        last = int((d / "resources.tsv").read_text().splitlines()[-1].split()[0])
        assert re.fullmatch(r"awk: [^\n]*cannot open file ./proc/\d+/(io|status). for reading: (Permission denied|No such file or directory)", monitor), monitor
        assert last >= int(end) and log_file.stat().st_mtime > end, (last, end, monitor)
    if score["task"] in ("copy-exact", "retrieval"):
        assert score["requested_size"] == len(tokens)
    if score["task"] == "copy-exact":
        from run_spec_fixture import grade_copy
        expected = json.loads((d / "answers.json").read_bytes())
        scored = grade_copy("".join(r.get("content", "") for r in rows), expected)
        assert scored["content_correct"] == score["content_correct"] and scored["total"] == score["total"]
        assert len(ids) == timing["predicted_n"] == request["n_predict"]
    log = (d / "server.log").read_text(errors="replace")
    audits = parse_rows(log, "speculative block audit:")
    costs = parse_rows(log, "[ssd_draft_cost] source=")
    history = parse_rows(log, "[ssd_history] proposed=")
    if history:
        assert not costs
        assert [int(h["proposed"]) for h in history] == [int(a["proposed"]) for a in audits]
        assert "--spec-draft-model" not in (d / "command.sh").read_text()
    for a in audits:
        assert int(a["accepted"]) == int(a["accepted_argmax_checked"]) == int(a["accepted_argmax_matched"]), a
        assert int(a["sampled"]) == int(a["sampled_argmax_checked"]) == int(a["sampled_argmax_matched"]), a
        assert int(a["accepted"]) + 1 == int(a["sampled"])
    proposed = sum(int(r["proposed"]) for r in audits)
    accepted = sum(int(r["accepted"]) for r in audits)
    if timing.get("draft_n"):
        assert timing["draft_n"] == proposed and timing["draft_n_accepted"] == accepted
    routes = parse_rows(log.split("| new prompt,")[-1], "[ssd_prefill_union]")
    for r in routes:
        assert int(r["ranks"]) == 6 and int(r["live"]) == 6 * int(r["rows"])
    if routes:
        assert {int(r["layer"]) for r in routes} == set(range(40))
        assert sum(int(r["rows"]) for r in routes if int(r["layer"]) == 0) == len(tokens)
    gpu_rows = [l.split(",") for l in (d/"gpu.csv").read_text().splitlines() if l.count(",") == 6]
    r = summary(d)
    r.pop("text_preview", None)
    r["gpu_max_c"] = max((int(x[4]) for x in gpu_rows if x[4].strip().isdigit()), default=None)
    r["attempt"] = d.name
    r["post_request_monitor_notice"] = monitor or None
    r["startup_to_health_s"] = float((d/"ready.time").read_text()) - float((d/"launch.time").read_text())
    r["launch_to_client_end_s"] = float((d/"client-end.time").read_text()) - float((d/"launch.time").read_text())
    r["input_digest"] = digest(request)
    r["output_digest"] = digest(ids)
    r["emitted_ids"] = len(ids)
    r["blocks"] = len(audits)
    r["verified_tokens"] = sum(int(a["sampled"]) for a in audits)
    r["partial"] = sum(int(a["partial"]) for a in audits)
    r["delta_commits"] = log.count("speculative delta commit:")
    # 验证图只覆盖非空的建议。空调用计入完整提议时间，旧控制器日志可用于补齐。
    zero = parse_rows(log, "[ssd_empty_draft]")
    empty_steps = [x for x in costs if not int(x["proposed"])]
    if costs and zero:
        assert [x["draft_ms"] for x in zero if float(x["draft_ms"])] == [x["draft_ms"] for x in empty_steps if float(x["draft_ms"])]
    r["verified_draft_ms"] = sum(float(a["draft_ms"]) for a in audits)
    # 空调用包括纯策略选择和置信度截空。真实题另列单独的 DSpark 截空时间。
    r["empty_proposal_ms"] = sum(float(a["draft_ms"]) for a in (zero or empty_steps))
    r["empty_draft_calls"] = len(zero or empty_steps)
    r["draft_total_ms"] = r["verified_draft_ms"] + r["empty_proposal_ms"]
    r["rollback_total_ms"] = sum(float(a["recompute_ms"]) for a in audits)
    if audits:
        r["first_block_ms"] = float(audits[0]["step_ms"])
        r["after_first_block_tps"] = (timing["predicted_n"] - int(audits[0]["sampled"]) - 1) * 1000 / (
                timing["predicted_ms"] - r["first_block_ms"]) if timing["predicted_ms"] > r["first_block_ms"] else None
    r["draft_sources"] = dict(Counter(a["source"] for a in costs))
    if history:
        r["draft_sources"] = dict(history=len(history))
    r["continued"] = sum(int(a.get("cursor", 0)) for a in (costs or history))
    r["resizes"] = parse_rows(log, "[ssd_compute_resize]")
    r["buffer_warnings"] = [line for line in log.splitlines() if "does not match expectation" in line]
    r["delta_fallback"] = log.count("speculative delta commit unavailable")
    r["faults"] = parse_rows(log, "[test_history_fault]")
    r["restore_positions"] = [int(row["C"]) for row in parse_rows(log, "speculative delta commit:")
                              if int(row["C"]) % 2 and int(row["dropped_rows"]) >= 2]
    r["width_histogram"] = dict(Counter(a["proposed"] for a in audits))
    r["verification_rate"] = accepted / proposed if proposed else None
    r["slot_rows"] = sum(int(row["live"]) for row in routes)
    r["route_digest"] = digest([(u["layer"],u["rows"],u["ids"],u["weights"]) for u in routes]) if routes else None
    logical = prefill_layers(log.split("| new prompt,")[-1])
    r["groups"] = [u["rows"] for u in logical if u["layer"] == 0]
    r["partitions"] = [u for u in logical if "segments" in u]
    r["union"] = sum(int(u["union"]) for u in routes)
    r["separate"] = sum(int(u["separate"]) for u in routes)
    r["source_hashes"] = (d / "hashes.txt").read_text().splitlines()
    return r


def stats(rows):
    report = {}
    for field in ("predicted_per_second", "prompt_per_second", "first_token_s", "wall_s", "startup_to_health_s",
                  "launch_to_client_end_s", "decode_total_gb_per_token", "decode_wait_io_s", "first_block_ms",
                  "proc_io_read_gb", "proc_io_minus_expert_gb", "gpu_used_peak_mib", "draft_total_ms"):
        xs = [r[field] for r in rows if r.get(field) is not None]
        if xs:
            report[field] = dict(n=len(xs), mean=mean(xs), sd=stdev(xs) if len(xs)>1 else None, low=min(xs), high=max(xs))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    data = [check(p) for p in args.runs]
    for row in data:
        print(row["attempt"].split("-")[-1], row["task"], row.get("correct"), row.get("content_correct"),
              round(row["predicted_per_second"],4), round(row["wall_s"],3), row["draft_sources"],
              row["continued"], row["partial"], row["delta_commits"],row["decode_total_gb_per_token"])
    if args.out:
        args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
