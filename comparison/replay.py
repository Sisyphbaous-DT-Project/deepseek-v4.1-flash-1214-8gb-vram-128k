"""Replay the exact archived 65,536-token request on a new local service."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic, sleep

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "bench"))
from run_retrieval import grade

HOST = "127.0.0.1"


def ready(proc, port):
    end = monotonic() + 240
    while proc.poll() is None and monotonic() < end:
        con = http.client.HTTPConnection(HOST, port, timeout=2)
        try:
            con.request("GET", "/health")
            r = con.getresponse()
            if r.status == 200:
                return
        except OSError:
            pass
        finally:
            con.close()
        sleep(0.25)
    raise RuntimeError("Server unavailable. Inspect server.log.")


def complete(port, payload):
    conn = http.client.HTTPConnection(HOST, port, timeout=5400)
    started = monotonic()
    parts, ids, ttft, last = [], [], None, None
    try:
        conn.request("POST", "/completion", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read(256)))
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() in (b"", b"[DONE]"):
                continue
            part = json.loads(line[5:])
            if part.get("stop"):
                last = part
                continue
            parts.append(part.get("content", ""))
            ids.extend(part.get("tokens", []))
            if ttft is None and (part.get("tokens") or part.get("content")):
                ttft = monotonic() - started
        wall = monotonic() - started
    finally:
        conn.close()
    if last is None or ttft is None:
        raise RuntimeError("Incomplete SSE response")
    t = last["timings"]
    if t["cache_n"] or t["prompt_n"] != 65536 or len(ids) != t["predicted_n"]:
        raise ValueError(t)
    raw = "".join(parts)
    records = json.loads((HERE/"upstream/answers.json").read_bytes())
    return dict(grade(raw, records), text=raw, first_token_s=ttft, wall_s=wall, token_ids=ids,
                stop_type=last.get("stop_type"), engine=t, request_sha256=hashlib.sha256(payload).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path, help="New results directory")
    a = ap.parse_args()
    payload = (HERE/"upstream/request.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != "6fdef622ef61375d590e2c8c6cb8d69dd1f45036df58bc74878d2796bc28de0c":
        raise ValueError("The archived request was modified")
    a.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    args = ["bash", str(ROOT/"start-128k.sh"), "--context", "66560", "--port", str(port), "--telemetry"]
    with (a.out/"server.log").open("xb") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready(proc, port)
            report = complete(port, payload)
            task = Path("/proc")/str(proc.pid)
            report["read_bytes"] = int(next(x.split()[1] for x in (task/"io").read_text().splitlines()
                                            if x.startswith("read_bytes:")))
            report["peak_rss_kib"] = int(next(x.split()[1] for x in (task/"status").read_text().splitlines()
                                              if x.startswith("VmHWM:")))
            data = json.dumps(report, indent=2, ensure_ascii=False)
            (a.out/"score.json").write_text(data+"\n")
            print(data)
            if report["content_correct"] != 4:
                raise SystemExit("Content check failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
