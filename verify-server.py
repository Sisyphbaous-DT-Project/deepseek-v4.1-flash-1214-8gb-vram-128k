#!/usr/bin/env python3
"""用发布目录的实际启动器验证 1214 模板、流式聊天和文件槽恢复，结束本次启动的服务。"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from time import monotonic, sleep, time

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"


def request(port, route, body=None):
    conn = http.client.HTTPConnection(HOST, port, timeout=300)
    try:
        payload = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        conn.request("POST" if payload else "GET", route, payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{route} HTTP {response.status} {data[:200]!r}")
        return json.loads(data)
    finally:
        conn.close()


def chat(port, prompt, out, expected):
    body = dict(prompt, stream=True, stream_options=dict(include_usage=True), temperature=0, max_tokens=48, seed=1214, cache_prompt=True)
    (out/"request.json").write_text(json.dumps(body, indent=2, ensure_ascii=False)+"\n")
    conn = http.client.HTTPConnection(HOST, port, timeout=300)
    words, reasons, usage = [], [], []
    first = done = None
    start = monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body,ensure_ascii=False).encode(),
                     {"Content-Type": "application/json"})
        data = conn.getresponse()
        if data.status != 200 or data.headers.get_content_type() != "text/event-stream":
            raise ValueError((data.status,data.read(512)))
        with (out/"response.sse").open("xb") as stream:
            for line in data:
                stream.write(line)
                if not line.startswith(b"data:"):
                    continue
                value = line[5:].strip()
                if value == b"[DONE]":
                    done = monotonic()
                    break
                event = json.loads(value)
                if event.get("usage") is not None:
                    if event["choices"]:
                        raise ValueError("用量帧同时携带了内容")
                    usage.append(event["usage"])
                for choice in event["choices"]:
                    fragment = choice["delta"].get("content")
                    if fragment:
                        if first is None:
                            first = monotonic()
                        words.append(fragment)
                    if choice.get("finish_reason"):
                        reasons.append(choice["finish_reason"])
    finally:
        conn.close()
    answer = "".join(words).strip()
    if not first or not done or reasons != ["stop"] or not re.fullmatch(re.escape(expected)+r"[。.]?",answer):
        raise RuntimeError(f"请查阅实际流式输出 {reasons} {answer!r}")
    if len(usage)!=1:
        raise RuntimeError("缺少唯一的流式用量帧")
    u=usage[0]
    if u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"] or u["completion_tokens"]<1:
        raise ValueError("流式 token 计数异常")
    return dict(usage=u, answer=answer, first_s=first-start, wall_s=done-start, finish_reason=reasons[0])


def probe(port, out, child):
    limit = monotonic()+210
    while monotonic() < limit:
        if child.poll() is not None:
            raise RuntimeError(f"启动器提前退出，退出码为 {child.returncode}，查看 {out/'server.log'}")
        try:
            conn = http.client.HTTPConnection(HOST, port, timeout=3)
            try:
                conn.request("GET", "/health")
                reply = conn.getresponse()
                data = reply.read()
                if reply.status == 200 and json.loads(data).get("status") == "ok":
                    return time()
            finally:
                conn.close()
        except (ConnectionError,TimeoutError):
            pass
        sleep(.25)
    raise TimeoutError("健康检查超时")


def exercise(port, out):
    prompt = "计算 17 加 25 的和，只写十进制数字，不要解释。"
    body = dict(messages=[dict(role="user", content=prompt)], add_generation_prompt=True,
                chat_template_kwargs=dict(enable_thinking=False,thinking_mode="chat"), reasoning_effort="none")
    template = request(port, "/apply-template", body)
    expected = "<｜begin▁of▁sentence｜><｜User｜>"+prompt+"<｜Assistant｜></think>"
    if template["prompt"] != expected or template["tokens"][0] != 0:
        raise ValueError("聊天模板不符合 1214 单轮对话边界")
    result = chat(port, body, out, "42")
    first = result["usage"]
    if first["prompt_tokens"]!=len(template["tokens"]) or first["prompt_tokens_details"]["cached_tokens"]!=0:
        raise ValueError("新进程的首轮输入长度或缓存计数异常")
    path = out/"slots"/"probe.bin"
    def slot(action):
        return request(port, "/slots/0?action="+action, dict(filename=path.name))
    saved = slot("save")
    erased = slot("erase")
    restored = slot("restore")
    if (saved["n_saved"] < len(template["tokens"]) or
            not saved["n_saved"] == erased["n_erased"] == restored["n_restored"] or
            not saved["n_written"] == path.stat().st_size == restored["n_read"]):
        raise ValueError((saved,erased,restored))
    with path.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    # 第二轮不把需要的数字放进新问题。核对对话模板真实的共同前缀和实际缓存计数。
    messages=body["messages"]+[dict(role="assistant",content=result["answer"]),
                              dict(role="user",content="将上一步的结果减去 2。只写十进制数字，不要解释。")]
    follow=dict(body,messages=messages)
    rendered=request(port,"/apply-template",follow)
    prefix=0
    for a,b in zip(template["tokens"],rendered["tokens"]):
        if a!=b:
            break
        prefix+=1
    if prefix < len(template["tokens"])-2:
        raise ValueError("后续模板改变了首轮用户输入")
    folder=out/"followup"
    folder.mkdir()
    continuation=chat(port,follow,folder,"40")
    later=continuation["usage"]
    reused=later["prompt_tokens_details"]["cached_tokens"]
    if later["prompt_tokens"]!=len(rendered["tokens"]) or not prefix <= reused <= min(saved["n_saved"],later["prompt_tokens"]):
        raise ValueError(f"恢复后没有复用已存前缀，或计数不符 {later}")
    return dict(result, prompt_n=len(template["tokens"]), stored=saved, restored=restored,
                slot_sha256=digest,common_prompt=prefix,followup=continuation)


def actual_options(child, integrated):
    # 只读取待核对的本服务选项，不保存其它环境变量。
    desired = {"ADAPT_READERS":"1", "PREFILL_HINT_K":"12", "HINT_CONSENSUS":"1",
               "PAIR_REFIT":"1", "DRAFT_RESET_COST":"1", "DRAFT_POLICY":"cost_dp",
               "ENGRAM_WINDOW":"1", "CACHE_WAIT_COST":"1", "GROUP_WAIT_COST":"1",
               "LAST_COLD":"1", "ONLINE_PLAN":"1", "PREFILL_HISTORY":"half",
               "GROUP_EXPERTS":"280", "IQ1S_MULTI":"1", "CACHE_BLOCK_HEAT":"1",
               "PREFETCH_BUDGET_MB":"320", "PREFETCH_CALIBRATE":"1"}
    expected = {"INFERSSD_"+k:v for k,v in desired.items()}
    path = Path(f"/proc/{child.pid}")
    seen = {}
    for entry in (path/"environ").read_bytes().split(b"\0"):
        name,_,value = entry.partition(b"=")
        key=name.decode(errors="replace")
        if key in expected or key=="INFERSSD_GPU_CPUS":
            seen[key]=value.decode()
    if integrated:
        if any(seen.get(k)!=v for k,v in expected.items()) or not seen.get("INFERSSD_GPU_CPUS"):
            raise ValueError(f"服务实际选项未对齐 {seen}")
        args=(path/"cmdline").read_bytes().decode().split("\0")
        settings=Path(args[args.index("--ssd-settings")+1]).read_text()
        if "model.engram_prefetch = 1" not in settings or "cpu.io_cpus = " not in settings:
            raise ValueError("服务未读到按组预读或 CPU 角色配置")
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新的检查结果目录")
    parser.add_argument("--tree", type=Path, help="可选，覆盖源码树路径")
    parser.add_argument("--task", choices=("chat","code","math","copy","read"), default="chat")
    parser.add_argument("--integrated",action="store_true",help="核对组合选项、实际进程和多轮槽位")
    a = parser.parse_args()
    os.umask(0o077)
    out = a.out.resolve()
    out.mkdir(parents=True)
    with socket.socket() as free:
        free.bind((HOST,0))
        port = free.getsockname()[1]
    cmd = [sys.executable, "-B", str(ROOT/"serve-1214.py"), "--port",str(port), "--task",a.task,
           "--slot-dir",str(out/"slots"),"--telemetry"]
    if a.tree:
        cmd.extend(["--tree",str(a.tree.resolve())])
    if a.integrated:
        cmd += ["--decode","cost_dp","--group","4096","--adapt-readers","--prefill-hint-k","12",
                "--hint-consensus","--pair-refit","--draft-reset-cost","--online-plan","--retain",
                "--engram-window","--cache-wait-cost","--group-limit","280","--group-wait-cost",
                "--last-cold","--cpu-roles","--iq1s-multi","--prefill-history","half",
                "--prefetch-budget-mb","320","--prefetch-calibrate"]
    plan = subprocess.check_output(cmd+["--check"], text=True)
    (out/"plan.txt").write_text(plan)
    report = dict(task=a.task,port=port)
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    with (out/"server.log").open("xb") as log, (out/"gpu.csv").open("xb") as gpu:
        sampler = subprocess.Popen([exe,"-i","0","--query-gpu=timestamp,memory.used,temperature.gpu",
                                    "--format=csv,noheader,nounits","--loop=1"],stdout=gpu)
        try:
            report["launch"] = time()
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                report["ready"] = probe(port,out,child)
                report["observed_options"] = actual_options(child,a.integrated)
                report.update(exercise(port,out))
                report["end"] = time()
                stats = Path(f"/proc/{child.pid}/status").read_text().splitlines()
                report["vmhwm_kib"] = int(next(s for s in stats if s.startswith("VmHWM:")).split()[1])
                io = Path(f"/proc/{child.pid}/io").read_text().splitlines()
                report["proc_read_bytes"] = int(next(s for s in io if s.startswith("read_bytes:")).split()[1])
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(45)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                        raise
        finally:
            sampler.terminate()
            sampler.wait(10)
    if child.returncode not in (0,-15):
        raise RuntimeError(f"服务退出码异常 {child.returncode}")
    gpu = [l.split(",") for l in (out/"gpu.csv").read_text().splitlines() if l.count(",")==2]
    report["gpu_peak_mib"] = max(int(l[1]) for l in gpu)
    report["gpu_peak_c"] = max(int(l[2]) for l in gpu)
    lines = (out/"server.log").read_text(errors="replace").splitlines()
    folder = Path(next(s.split(" ",1)[1] for s in lines if s.startswith("本次参数目录 ")))
    info = json.loads((folder/"launch.json").read_text())
    if info["plan"]["port"] != port or not (folder/"telemetry.jsonl").stat().st_size:
        raise RuntimeError("启动参数或遥测不完整")
    report["plan"] = info["plan"]
    exe = Path(info["command"][0])
    with exe.open("rb") as f:
        report["binary_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    (out/"verified.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(f"服务验证通过，首字 {report['first_s']:.3f} 秒，结果见 {out/'verified.json'}")


if __name__ == "__main__":
    main()
