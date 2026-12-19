#!/usr/bin/env python3
"""在 WSL 中以前台进程启动五片 1214 服务。--check 仅检查本地文件并显示选档。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

LAB = Path(os.getenv("DS1214_LAB", str(Path.home() / "ds1214-v28"))).expanduser().resolve()
MODEL = Path(os.getenv("DS1214_MODEL_DIR", str(Path.home() / "models/ds1214/UD-IQ1_S")))
DRAFT = Path(os.getenv("DS1214_DRAFT", str(Path.home() / "models/drafts/MicaQuant-MRE/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf")))
PROFILES = {"chat": "plain", "code": "fixed", "math": "fixed", "copy": "history", "read": "plain"}
SHARDS = (5782365, 49120285760, 48899707968, 24358546240, 110595290592)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=PROFILES, default="chat")
    p.add_argument("--decode", choices=("auto","plain","fixed","history","measured","cost_dp"), default="auto")
    p.add_argument("--context", type=int, default=16384, help="上下文总容量，含生成部分")
    p.add_argument("--group", type=int, choices=(2048,4096,8192), help="预填权重复用跨度上限")
    p.add_argument("--cache-mib", type=int, help="主存专家缓存上限（MiB），0 关闭，默认依据任务与可用主存选择")
    p.add_argument("--history-width", type=int, choices=(5, 15, 31, 41), help="历史草稿的最大长度")
    p.add_argument("--prefetch-depth",type=int,choices=range(65),metavar="0..64",default=8,help="解码预读候选深度，0 关闭")
    p.add_argument("--prefetch-readers",type=int,choices=range(1,17),metavar="1..16",default=3,help="后台预读线程上限")
    p.add_argument("--prefetch-single",type=int,choices=range(65),metavar="0..64",help="单行解码的预读候选上限")
    p.add_argument("--prefetch-local",action="store_true",help="用层内的命中历史估计候选价值")
    p.add_argument("--prefetch-calibrate",action="store_true",help="按预测与实测校准解码预读候选")
    p.add_argument("--prefetch-budget-mb",type=int,help="每次遍历模型的需求读与预读合计软目标，十进制 MB，按层分配")
    p.add_argument("--adapt-readers", action="store_true", help="按读盘空闲窗口调节解码预读并发")
    p.add_argument("--prefill-hint-k",type=int,choices=range(6,17),metavar="6..16",help="预填下一层读取候选数，实际路由仍为 6")
    p.add_argument("--hint-consensus",action="store_true",help="合并多行验证中的预读候选排名")
    p.add_argument("--pair-refit",action="store_true",help="缩批后重新评估共享分组")
    p.add_argument("--draft-reset-cost",action="store_true",help="新请求不沿用上轮的草稿硬件计时")
    p.add_argument("--prefill-history",choices=("rank","half"),help="按历史预测重排预读，half 另过滤低概率项")
    p.add_argument("--retain",action="store_true",help="每层保留 16、近期 64 行和整块计频")
    p.add_argument("--iq1s-multi",action="store_true",help="启用 CPU 多列低比特点积")
    p.add_argument("--engram-window",action="store_true",help="按专家 I/O 空闲期和使用顺序预读 Engram")
    p.add_argument("--cache-wait-cost",action="store_true",help="用观测等待时间调整专家准入、淘汰和留存")
    p.add_argument("--group-limit",type=int,metavar="1..384",help="跨微批专家并集软上限")
    p.add_argument("--group-wait-cost",action="store_true",help="使用上一批暴露的等待时间估计分组代价")
    p.add_argument("--online-plan",action="store_true",help="按实际反馈和切换代价选择提示批宽")
    p.add_argument("--last-cold",action="store_true",help="仅对末个就绪不完整的冷专家拆分计算")
    p.add_argument("--cpu-roles",action="store_true",help="依照物理核和 SMT 兄弟分配计算、GPU、读盘线程")
    p.add_argument("--tail",choices=("clip","guarded","off"),default="clip",
                   help="常规尾裁、保留末组整批依赖并固定预填顺序，或关闭尾裁")
    p.add_argument("--host-sampling",action="store_true",help="在主机执行采样，与长文逐步比对配置相同")
    p.add_argument("--ordered", action="store_true", help="按提交次序执行 GPU 专家，便于预填数值复核")
    p.add_argument("--port", type=int, default=18821)
    p.add_argument("--model-dir", type=Path, default=MODEL)
    p.add_argument("--draft", type=Path, default=DRAFT)
    p.add_argument("--tree", type=Path, default=LAB / os.getenv("DS1214_BUILD_NAME", "ds1214"), help="构建后的源码树")
    p.add_argument("--slot-dir", type=Path, help="启用本地槽位保存和恢复接口")
    p.add_argument("--telemetry", action="store_true", help="在本次目录保留逐层统计")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not 2048 <= a.context <= 263168 or a.group and a.group > a.context:
        p.error("上下文应为 2048 至 263168，且至少容纳一个完整分组")
    if a.cache_mib is not None and not 0 <= a.cache_mib <= 20480:
        p.error("主存专家缓存应在 0 至 20480 MiB 的进程预算内")
    if a.history_width and (PROFILES[a.task] if a.decode == "auto" else a.decode) != "history":
        p.error("--history-width 只适用于历史草稿")
    method = PROFILES[a.task] if a.decode=="auto" else a.decode
    if a.prefetch_budget_mb is not None and a.prefetch_budget_mb <= 0:
        p.error("--prefetch-budget-mb 必须为正数")
    if a.draft_reset_cost and method not in ("cost_dp","measured"):
        p.error("--draft-reset-cost 适用于 measured 和 cost_dp")
    if a.pair_refit and not (a.task=="read" or a.group or a.ordered or a.tail=="guarded"):
        p.error("--pair-refit 需要 --task read、显式 --group 或有序预填")
    if a.group_limit is not None and not 1 <= a.group_limit <= 384:
        p.error("--group-limit 应在 1 到 384 之间")
    if a.group_wait_cost and not a.group_limit:
        p.error("--group-wait-cost 需要 --group-limit 指定分组上限")
    if (a.group_limit or a.online_plan) and not (a.task=="read" or a.group):
        p.error("分组选项需要 --task read 或显式 --group")
    if not 1 <= a.port <= 65535:
        p.error("端口超出范围")
    return a


def check_model(path, size):
    p = path.expanduser().resolve(strict=True)
    if not p.is_file() or p.stat().st_size != size:
        raise SystemExit(f"文件大小与本次实验版本不符 {p.name}")
    with p.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit(f"GGUF 文件头异常 {p.name}")
    return str(p)


def available():
    info = Path("/proc/meminfo").read_text().splitlines()
    ram = int(next(s.split()[1] for s in info if s.startswith("MemAvailable:"))) // 1024
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    vram = int(subprocess.check_output([exe, "-i", "0", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True).strip())
    return ram, vram


def choose(task, context, ram, vram):
    # 宽预填的进程峰值约 20 GiB。此处按可用空间选初始上限，各批仍执行引擎原有的预算检查。
    if task == "read" and context >= 16384 and ram >= 20480 and vram >= 6400:
        return 8192
    if task == "read" and context >= 8192 and ram >= 18432 and vram >= 6400:
        return 4096
    return 2048


def cache_limit(task, method, context, ram):
    # 13 GiB 只用于短上下文纯历史复制，预留 8 GiB 主机余量和至少 3 GiB 非缓存空间。
    wide = task == "copy" and method == "history" and context <= 16384 and ram >= 24576
    target = 13312 if wide else 11264
    return min(target, max(0, ram - 8192 - 3072))


def core_roles():
    # 按进程可见的物理核分组，先用每个计算核的一条线程，再补 SMT 兄弟。
    allowed = sorted(os.sched_getaffinity(0))
    groups = {}
    for cpu in allowed:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        siblings = (root/"thread_siblings_list").read_text().strip()
        groups.setdefault(siblings, []).append(cpu)
    cores = list(groups.values())
    if len(cores)<4:
        raise SystemExit("可见物理核太少，省略 --cpu-roles 可使用默认线程策略")
    compute = [core[0] for core in cores[:-2]] + [cpu for core in cores[:-2] for cpu in core[1:]]
    return dict(compute=compute[:10],gpu=cores[-2],io=cores[-1])


def build(a):
    tree = a.tree.expanduser().resolve(strict=True)
    exe = tree / "build-linux-cuda/bin/inferssd-server"
    if not exe.is_file() or not os.access(exe, os.X_OK):
        raise SystemExit(f"请先构建 {exe}")
    files = [check_model(a.model_dir / f"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{i:05d}-of-00005.gguf", size)
             for i, size in enumerate(SHARDS, 1)]
    ram, vram = available()
    group = a.group or choose(a.task, a.context, ram, vram)
    micro = 1024 if group == 8192 else 512
    reading = a.task == "read"
    method = PROFILES[a.task] if a.decode == "auto" else a.decode
    cache = a.cache_mib if a.cache_mib is not None else cache_limit(a.task, method, a.context, ram)
    settings = [
        "inferssd-settings 1", "expert.source = " + json.dumps(files),
        "host.headroom_mib = 8192", "host.budget_mib = 20480", f"host.cache_max_bytes = {cache * 2**20}",
        "vram.budget = 2147483648", "vram.max_slots = 384", "vram.reserve_mib = 1024",
        f"prefetch.depth = {a.prefetch_depth}", f"prefetch.readers = {a.prefetch_readers}", "prefill.lookahead = 1",
        f"model.engram_prefetch = {int(a.engram_window)}", "kv.spill_directory = []"
    ]
    opts = dict(INFERSSD_P02_REQUEST_LAYERS="20", INFERSSD_P02_REQUEST_GPU="1",
                INFERSSD_FA_CPU_DECODE="1", GGML_FA_SPARSE_IDX="0",
                INFERSSD_VRAM_PRIME_MIB="2816", INFERSSD_VRAM_WARM_FIRST_USE="0",
                INFERSSD_VRAM_UPLOAD_BATCH="1", LLAMA_GRAPH_REUSE_DISABLE="1", LLAMA_SPEC_DIFF_ROLLBACK="1")
    cmd = [str(exe), "-m", files[0], "--host", "127.0.0.1", "--port", str(a.port),
           "-np", "1", "-c", str(a.context), "-b", str(group), "-ub", str(group),
           "-t", "10", "-tb", "10", "--mmap", "--defer-experts", "--no-repack", "--no-warmup",
           "--fit", "off", "--cache-ram", "0", "--device", "CUDA0", "--split-mode", "none", "-ngl", "9", "-fa", "on"]
    ordered = a.ordered or a.tail == "guarded"
    if a.tail == "off":
        opts.pop("INFERSSD_P02_REQUEST_LAYERS")
        opts.pop("INFERSSD_P02_REQUEST_GPU")
    elif a.tail == "guarded":
        opts["INFERSSD_P02_WHOLE_BATCH"] = "2"
    if reading or a.group or ordered:
        opts.update(INFERSSD_PAIRED_PREFILL="shared", INFERSSD_PAIR_ROWS=str(micro),
                    INFERSSD_EXPERT_UBATCH=str(micro) if ordered else "0",
                    INFERSSD_PAIR_PARTIAL="1", INFERSSD_LAZY_QUANT="1", INFERSSD_PAIR_PACK="1",
                    INFERSSD_PREFILL_ORDER="gpu" if ordered else "gpu_ready")
    if reading:
        opts["GGML_FA_SPARSE_IDX"] = "1"
        if a.context >= 16384:
            opts.update(INFERSSD_SPARSE_ROWS="8",INFERSSD_GATHER_MIN_HISTORY="8192",
                        INFERSSD_CANDIDATE_EARLY="1",INFERSSD_ENGRAM_DETACH="1")
    if ordered or a.tail == "off" or a.host_sampling or a.online_plan or a.group_limit:
        cmd.append("--no-backend-sampling")
    if a.slot_dir:
        opts["INFERSSD_DSV41_RAW_POS"] = "1"
        opts["INFERSSD_FA_WHOLE_TILES"] = "1"
        cmd += ["--slot-save-path", str(a.slot_dir.expanduser().resolve())]
    if method in ("fixed", "measured", "cost_dp"):
        draft = check_model(a.draft, 4139505728)
        cmd += ["--spec-type", "draft-dspark", "--spec-draft-model", draft,
                "--spec-draft-ngl", "1", "--spec-draft-device", "CUDA0", "--spec-draft-p-min", "0",
                "--spec-draft-n-min", "5" if method == "fixed" else "1", "--spec-draft-n-max", "5"]
        if method in ("measured","cost_dp"):
            opts["INFERSSD_DRAFT_POLICY"] = method
    elif method == "history":
        width = a.history_width or 31
        opts.update(INFERSSD_SUFFIX_ONLY="1", INFERSSD_RESERVE_ADJACENT="1", INFERSSD_ENGRAM_LOCAL="1",
                    INFERSSD_DECODE_GRAPH_REUSE="1", INFERSSD_LAZY_QUANT="1")
        cmd += ["--spec-type", "suffix", "--spec-draft-n-min", "1", "--spec-draft-n-max", str(width)]
    else:
        cmd += ["--spec-type", "none"]
    if a.prefetch_single is not None:
        opts["INFERSSD_PREFETCH_SINGLE"]=str(a.prefetch_single)
    if a.prefetch_budget_mb is not None:
        opts["INFERSSD_PREFETCH_BUDGET_MB"]=str(a.prefetch_budget_mb)
    if a.prefetch_local:
        opts["INFERSSD_PREFETCH_LOCAL"]="1"
    if a.prefetch_calibrate:
        opts["INFERSSD_PREFETCH_CALIBRATE"]="1"
    if a.adapt_readers:
        opts["INFERSSD_ADAPT_READERS"]="1"
    if a.prefill_hint_k:
        opts["INFERSSD_PREFILL_HINT_K"]=str(a.prefill_hint_k)
    if a.hint_consensus:
        opts["INFERSSD_HINT_CONSENSUS"]="1"
    if a.pair_refit:
        opts["INFERSSD_PAIR_REFIT"]="1"
    if a.draft_reset_cost:
        opts["INFERSSD_DRAFT_RESET_COST"]="1"
    if a.prefill_history:
        opts["INFERSSD_PREFILL_HISTORY"]=a.prefill_history
    if a.retain:
        opts.update(INFERSSD_CARRY_PER_LAYER="16",INFERSSD_PREFILL_RECENT_ROWS="64",INFERSSD_CACHE_BLOCK_HEAT="1")
    if a.iq1s_multi:
        opts["INFERSSD_IQ1S_MULTI"]="1"
    for attr,key in (("engram_window","ENGRAM_WINDOW"),("cache_wait_cost","CACHE_WAIT_COST"),
                     ("group_wait_cost","GROUP_WAIT_COST"),("online_plan","ONLINE_PLAN"),
                     ("last_cold","LAST_COLD")):
        if getattr(a,attr):
            opts["INFERSSD_"+key]="1"
    if a.group_limit:
        opts["INFERSSD_GROUP_EXPERTS"]=str(a.group_limit)
    roles = core_roles() if a.cpu_roles else None
    if roles:
        settings.append("cpu.io_cpus = " + ",".join(map(str,roles["io"])))
        opts["INFERSSD_GPU_CPUS"]=",".join(map(str,roles["gpu"]))
        mask=format(sum(1<<cpu for cpu in roles["compute"]),"x")
        for flag in ["-t","-tb"]:
            cmd[cmd.index(flag)+1]=str(len(roles["compute"]))
        cmd += ["--cpu-mask",mask,"--cpu-mask-batch",mask,"--cpu-strict","1","--cpu-strict-batch","1"]
    report = dict(task=a.task, decode=method, tail=a.tail, ordered=ordered, context=a.context, group=group, micro=micro if "INFERSSD_PAIRED_PREFILL" in opts else group,
                  cache_mib=cache, cpu_roles=roles, history_width=width if method == "history" else None,
                  ram_available_mib=ram, cuda0_free_mib=vram, shards=len(files), host="127.0.0.1", port=a.port)
    opts["LD_LIBRARY_PATH"] = os.pathsep.join([str(LAB/"cuda-12.9.1/lib"), "/usr/lib/wsl/lib"])
    report["resources_ready"] = ram >= 12288 and vram >= 6400
    return report, cmd, opts, "\n".join(settings)+"\n"


def main():
    a = arguments()
    report, cmd, opts, settings = build(a)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if a.check:
        print(settings, end="")
        preview = ["env"] + [f"{k}={v}" for k,v in sorted(opts.items())] + cmd
        preview.extend(["--ssd-settings", "<本次参数目录>/settings.ssd"])
        if a.telemetry:
            preview.extend(["--ssd-telemetry", "<本次参数目录>/telemetry.jsonl"])
        print(shlex.join(preview))
        return
    os.umask(0o077)
    lock = os.open(LAB / "d02-cuda-factorial.lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("本机实验或服务正在使用同一设备")
    os.set_inheritable(lock, True)
    if not report["resources_ready"]:
        raise SystemExit("未达到实测启动条件，请释放资源后重试。需要 12288 MiB 可用主存和 6400 MiB 空闲显存。")
    if a.slot_dir:
        a.slot_dir.expanduser().mkdir(mode=0o700, parents=True, exist_ok=True)
    runs = LAB / "service-runs"
    runs.mkdir(exist_ok=True, mode=0o700)
    folder = Path(tempfile.mkdtemp(prefix="local-", dir=runs))
    (folder/"settings.ssd").write_text(settings)
    cmd += ["--ssd-settings", str(folder/"settings.ssd")]
    if a.telemetry:
        cmd += ["--ssd-telemetry", str(folder/"telemetry.jsonl")]
    (folder/"launch.json").write_text(json.dumps(dict(plan=report, command=cmd, options=opts),indent=2)+"\n")
    print(f"本次参数目录 {folder}", flush=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("INFERSSD_", "LLAMA_SPEC_"))}
    env.pop("GGML_OP_OFFLOAD_MIN_BATCH",None)
    env.update(opts)
    os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
