#!/usr/bin/env bash
# 用交付包内的实际服务和五片模型，核对清单四问、资源峰值、长文全词表或短文投机路径。
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")/bench"
n=${1:-131072}
case "$n" in
    8192) arm=fixed ;;
    65536|131072) arm=plain ;;
    *) echo "用法 bash verify-context.sh [8192|65536|131072]" >&2; exit 2 ;;
esac
test "$#" -le 1
sha256sum --check --strict --quiet files.sha256
export DS1214_SPEC_TREE=${DS1214_BUILD_NAME:-ds1214}
export DS1214_SPEC_UBATCH=8192 DS1214_SPEC_LOOKAHEAD=1 DS1214_HOST_SAMPLING=1 DS1214_READ_LOGITS=1
export DS1214_FA_SPARSE_IDX=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192
export INFERSSD_CANDIDATE_EARLY=1 INFERSSD_ENGRAM_DETACH=1 INFERSSD_TRACE_FA=1
export INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024 INFERSSD_EXPERT_UBATCH=0
export INFERSSD_PREFILL_ORDER=gpu_ready INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PAIR_PARTIAL=1
export INFERSSD_ONLINE_PLAN=1 INFERSSD_PAIR_REFIT=1 INFERSSD_PREFILL_HISTORY=half INFERSSD_ADAPT_READERS=1
export INFERSSD_PREFILL_AUDIT_ROWS=512 LLAMA_SPEC_CONF_LOG=1
export DS1214_SPEC_RAM_MIB=11264 DS1214_SPEC_PREFETCH_DEPTH=8 DS1214_SPEC_PREFETCH_READERS=3
if [[ $arm == fixed ]]; then
    unset DS1214_READ_LOGITS
    export DS1214_SPEC_UBATCH=4096 INFERSSD_PAIR_ROWS=512 DS1214_SPEC_N_MIN=5 DS1214_SPEC_N_MAX=5
    export INFERSSD_PREFILL_HINT_K=12 INFERSSD_HINT_CONSENSUS=1 INFERSSD_AUDIT_DECODE_HINTS=1
    export INFERSSD_ENGRAM_WINDOW=1 DS1214_SPEC_ENGRAM_PREFETCH=1 INFERSSD_LAST_COLD=1
    export INFERSSD_CACHE_WAIT_COST=1 INFERSSD_GROUP_WAIT_COST=1 INFERSSD_GROUP_EXPERTS=256
    export INFERSSD_CACHE_BLOCK_HEAT=1 INFERSSD_CARRY_PER_LAYER=16 INFERSSD_PREFILL_RECENT_ROWS=64
    export INFERSSD_IQ1S_MULTI=1
fi
run=$(bash run-controls.sh lookup "$n" "$arm" | while IFS= read -r line; do
    printf '%s\n' "$line" >&2
    if [[ $line == 'rc=0 root='* ]]; then printf '%s\n' "${line#rc=0 root=}"; fi
done)
test -s "$run/client-end.time"
python3 -B - "$run" "$n" <<'PY'
import json, re, runpy, sys
from pathlib import Path

d, n = Path(sys.argv[1]), int(sys.argv[2])
facts = json.loads((d/"model-facts.json").read_bytes())
if not (len(set(facts["files"]))==5 and facts["layers"]==40 and
        facts["experts"]["count"]==384 and facts["experts"]["used"]==6):
    raise SystemExit("目标模型分片、层数或路由与预期不符")
audit = runpy.run_path("audit-rss.py")
r = audit["inspect"](d)
a = r["answer"]
if not (r["prompt_n"]==sum(r["groups"])==n and a["exact"] and r["correct"] and
        r["format_ok"] and r["content_correct"]==r["total"]==4 and r["predicted_n"]==len(a["ids"])):
    raise SystemExit("输入、格式或答案核对失败，请保留运行目录")
log = (d/"server.log").read_text(errors="replace")
if n == 8192:
    # 固定五行才能直接核验投机路径，普通短问题可能被成本策略整轮跳过。
    hints = runpy.run_path("audit-decode-hints.py")["inspect"](d)
    r["order_counts"] = hints["order_counts"]
    for name in ("ssd_wait_cost","ssd_group_cost","ssd_prefill_partition","ssd_online_sample","engram_window"):
        r[name] = audit["attn"]["parse"](log, "["+name+"]")
    if not (r["draft_n"]>0 and r["draft_n_accepted"]>0 and
            r["partial"]==r["delta_commits"]>0 and not r["delta_fallback"] and
            r["order_counts"]["multirow"]>0 and r["order_counts"]["changed"]>0 and
            any(float(row["prior_us"])>0 for row in r["ssd_group_cost"]) and
            any(int(row["parts"])>1 for row in r["ssd_prefill_partition"]) and
            len(r["ssd_online_sample"])>=2 and r["engram_window"] and
            any(int(row["samples"])>0 for row in r["ssd_wait_cost"])):
        raise SystemExit("组合路径触发不全，请查看本次运行日志")
    print("草稿接受、差量提交、候选融合和分组", r["draft_n_accepted"], r["delta_commits"],
          r["order_counts"]["changed"], len(r["ssd_group_cost"]))
else:
    eos = int(re.search(r"EOS token\s*=\s*(\d+)",log)[1])
    if not (r["stop_type"]=="eos" and a["first_miss"] is None and
            a["ids"]==a["gold_ids"]+[eos]==[row["top"] for row in a["logits"]]):
        raise SystemExit("全词表、已发出的 ID 或结束符校验失败")
    print("全词表逐步核验通过",len(a["logits"]))
with (d/"verified.json").open("x") as f:
    json.dump([r], f, ensure_ascii=False, allow_nan=False, indent=2)
    f.write("\n")
print("完整输入和答案通过",n,"4/4",r["attempt"],flush=True)
PY
