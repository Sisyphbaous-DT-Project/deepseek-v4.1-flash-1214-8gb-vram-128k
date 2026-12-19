#!/usr/bin/env bash
set -euo pipefail
umask 077
sparse=${DS1214_FA_SPARSE_IDX:-0}
case "$sparse" in 0|1) ;; *) echo 'DS1214_FA_SPARSE_IDX expects 0 or 1' >&2; exit 2 ;; esac
logs=$(cd "$(dirname "$0")" && pwd)
work=$(cd "${DS1214_LAB:-$HOME/ds1214-v28}" && pwd)
out=${DS1214_RESULTS:-$work/benchmarks}
mkdir -p "$out"
out=$(cd "$out" && pwd)
export DS1214_MODEL_DIR=${DS1214_MODEL_DIR:-$HOME/models/ds1214/UD-IQ1_S}
DS1214_MODEL_DIR=$(cd "$DS1214_MODEL_DIR" && pwd)
task=${1:?pass task: retrieval, copy or copy-exact}
size=${2:-8192}
case $task in
    retrieval|copy|copy-exact) client=run_spec_fixture.py ;;
    note|code-fix|code-unique|code-windows|math-recheck|math-stock|math-batch|math-batch-steps|lookup|lookup-alt|zh-dialogue|math|code|longread) client=run_spec_real.py ;;
    *) echo "unsupported task $task"; exit 2 ;;
esac
case $size in 2048|8192|16384|32768|65536|131072|262144) ;; *) echo "unsupported size $size"; exit 2 ;; esac
spec_type=${DS1214_SPEC_TYPE:-none}
variant=${DS1214_SPEC_VARIANT:-C-hybrid-on}
case $variant in
    C-hybrid-on)
        engine_tree=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
        variant_env=(INFERSSD_P02_REQUEST_LAYERS=20 INFERSSD_P02_REQUEST_GPU=1 LLAMA_GRAPH_REUSE_DISABLE=1)
        ;;
    D-hybrid-off-noreuse)
        engine_tree=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
        variant_env=(LLAMA_GRAPH_REUSE_DISABLE=1)
        ;;
    *) echo "unsupported variant $variant"; exit 2 ;;
esac
ub=${DS1214_SPEC_UBATCH:-1024}
batch=${DS1214_SPEC_BATCH:-$ub}
vram=${DS1214_SPEC_VRAM_MIB:-2048}
[[ $ub =~ ^(512|1024|2048|2560|4096|8192)$ ]] || exit 2
[[ $batch == "$ub" ]] || exit 2
[[ $vram == 2048 ]] || exit 2
if (( size <= 16384 )); then ctx=$((size * 2)); else ctx=$((size + 1024)); fi
port=${DS1214_SPEC_PORT:-18800}
n_predict=${DS1214_SPEC_N_PREDICT:-}
timeout_s=${DS1214_SPEC_TIMEOUT:-600}
engine="$work/$engine_tree/build-linux-cuda/bin/inferssd-server"
export LD_LIBRARY_PATH="$work/cuda-12.9.1/lib:/usr/lib/wsl/lib"

exec 9>"$work/d02-cuda-factorial.lock"
flock -n -E 73 9
if pgrep -x inferssd-server >/dev/null; then exit 2; fi
awk '$1 == "MemAvailable:" && $2 >= 12582912 {ok=1} END {exit !ok}' /proc/meminfo
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
    awk 'NR==1 && $1>=6400 {ok=1} END {exit !(NR==1 && ok)}'

label=$size
if [[ ${DS1214_DIRECT_PROMPT:-0} == 1 ]]; then
    [[ "$client" == run_spec_real.py && $task != lookup* ]] || exit 2
    label=-direct
fi
run=$(mktemp -d "$out/spec-${task}${label}-${spec_type}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
cd "$work"
facts="$run/model-facts.json"
"$engine" --ssd-model-facts "$DS1214_MODEL_DIR/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf" >"$facts" 2>"$run/model-facts.log"
model=$(python3 - "$facts" "$run/settings.ssd" <<'PY'
import json, os, sys
from pathlib import Path
facts = json.loads(Path(sys.argv[1]).read_text())
root = Path(os.environ["DS1214_MODEL_DIR"]).resolve(strict=True)
experts = facts["experts"]
if facts.get("architecture") != "deepseek41" or (experts["count"], experts["used"], len(experts["layers"])) != (384,6,40):
    raise SystemExit("模型架构、专家数量或路由宽度不符")
files = [str(Path(f).resolve(strict=True)) for f in facts["files"]]
expected = [str(root / f"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{i:05d}-of-00005.gguf") for i in range(1,6)]
if files != expected:
    raise SystemExit("五片权重名称、路径或次序不符")
NL = chr(10)
settings = "inferssd-settings 1" + NL + "expert.source = " + json.dumps(files) + NL
settings += "host.headroom_mib = 8192" + NL
settings += "vram.budget = 2147483648" + NL
settings += "prefetch.depth = %d" % int(os.environ.get("DS1214_SPEC_PREFETCH_DEPTH", "0")) + NL
settings += "prefetch.readers = %d" % int(os.environ.get("DS1214_SPEC_PREFETCH_READERS", "3")) + NL
settings += "prefill.lookahead = %d" % int(os.environ.get("DS1214_SPEC_LOOKAHEAD", "0")) + NL
settings += "model.engram_prefetch = %d" % int(os.environ.get("DS1214_SPEC_ENGRAM_PREFETCH", "0")) + NL
settings += "kv.spill_directory = []" + NL + "vram.max_slots = 384" + NL + "vram.reserve_mib = 1024" + NL
if os.environ.get("DS1214_SPEC_HOST_MIB"):
    settings += "host.budget_mib = %d" % int(os.environ["DS1214_SPEC_HOST_MIB"]) + NL
    settings += "host.cache_max_bytes = %d" % (int(os.environ.get("DS1214_SPEC_RAM_MIB", "0")) * 1024 * 1024) + NL
Path(sys.argv[2]).write_text(settings)
print(files[0])
PY
)
spec_extra=()
if [[ -n "${DS1214_SPEC_N_MAX:-}" ]]; then spec_extra+=(--spec-draft-n-max "$DS1214_SPEC_N_MAX"); fi
if [[ -n "${DS1214_SPEC_N_MIN:-}" ]]; then spec_extra+=(--spec-draft-n-min "$DS1214_SPEC_N_MIN"); fi
if [[ -n "${DS1214_SPEC_DRAFT_MODEL:-}" ]]; then spec_extra+=(--spec-draft-model "$DS1214_SPEC_DRAFT_MODEL"); fi
if [[ -n "${DS1214_SPEC_DRAFT_NGL:-}" ]]; then spec_extra+=(--spec-draft-ngl "$DS1214_SPEC_DRAFT_NGL"); fi
if [[ -n "${DS1214_SPEC_DRAFT_DEVICE:-}" ]]; then spec_extra+=(--spec-draft-device "$DS1214_SPEC_DRAFT_DEVICE"); fi
if [[ -n "${DS1214_SPEC_DRAFT_P_MIN:-}" ]]; then spec_extra+=(--spec-draft-p-min "$DS1214_SPEC_DRAFT_P_MIN"); fi
if [[ -n "${DS1214_SPEC_NGRAM_SIMPLE_N:-}" ]]; then spec_extra+=(--spec-ngram-simple-size-n "$DS1214_SPEC_NGRAM_SIMPLE_N"); fi
if [[ -n "${DS1214_SPEC_NGRAM_SIMPLE_M:-}" ]]; then spec_extra+=(--spec-ngram-simple-size-m "$DS1214_SPEC_NGRAM_SIMPLE_M"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MOD_N_MATCH:-}" ]]; then spec_extra+=(--spec-ngram-mod-n-match "$DS1214_SPEC_NGRAM_MOD_N_MATCH"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MOD_N_MIN:-}" ]]; then spec_extra+=(--spec-ngram-mod-n-min "$DS1214_SPEC_NGRAM_MOD_N_MIN"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MOD_N_MAX:-}" ]]; then spec_extra+=(--spec-ngram-mod-n-max "$DS1214_SPEC_NGRAM_MOD_N_MAX"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K_SIZE_N:-}" ]]; then spec_extra+=(--spec-ngram-map-k-size-n "$DS1214_SPEC_NGRAM_MAP_K_SIZE_N"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K_SIZE_M:-}" ]]; then spec_extra+=(--spec-ngram-map-k-size-m "$DS1214_SPEC_NGRAM_MAP_K_SIZE_M"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K_MIN_HITS:-}" ]]; then spec_extra+=(--spec-ngram-map-k-min-hits "$DS1214_SPEC_NGRAM_MAP_K_MIN_HITS"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K4V_SIZE_N:-}" ]]; then spec_extra+=(--spec-ngram-map-k4v-size-n "$DS1214_SPEC_NGRAM_MAP_K4V_SIZE_N"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K4V_SIZE_M:-}" ]]; then spec_extra+=(--spec-ngram-map-k4v-size-m "$DS1214_SPEC_NGRAM_MAP_K4V_SIZE_M"); fi
if [[ -n "${DS1214_SPEC_NGRAM_MAP_K4V_MIN_HITS:-}" ]]; then spec_extra+=(--spec-ngram-map-k4v-min-hits "$DS1214_SPEC_NGRAM_MAP_K4V_MIN_HITS"); fi
args=(-m "$model" --ssd-settings "$run/settings.ssd" --ssd-telemetry "$run/telemetry.jsonl"
    --host 127.0.0.1 --port "$port" -np 1 -c "$ctx" -b "$batch" -ub "$ub" -t "${DS1214_SPEC_THREADS:-8}" -tb "${DS1214_SPEC_THREADS:-8}"
    --mmap --defer-experts --no-repack --no-warmup --fit off --cache-ram 0
    --spec-type "$spec_type" "${spec_extra[@]}" --device CUDA0 --split-mode none -ngl "${DS1214_SPEC_NGL:-8}" -fa on)
if [[ ${DS1214_HOST_SAMPLING:-0} == 1 ]]; then args+=(--no-backend-sampling); fi
if [[ -n ${DS1214_OVERRIDE_TENSOR:-} ]]; then args+=(--override-tensor "$DS1214_OVERRIDE_TENSOR"); fi
audit_env=()
if [[ ${DS1214_SPEC_AUDIT:-0} == 1 ]]; then audit_env=(LLAMA_SPEC_AUDIT=1); fi
if [[ ${DS1214_FULL_AUDIT:-0} == 1 ]]; then
    [[ $spec_type == none ]] || { echo "完整逐步数值对照需普通解码" >&2; exit 2; }
    export INFERSSD_AUDIT_ROUTE_PATH="$run/routes.bin" INFERSSD_AUDIT_LOGITS_PATH="$run/logits.f32"
elif [[ ${DS1214_READ_LOGITS:-0} == 1 ]]; then
    [[ $spec_type == none && $task == lookup* ]] || exit 2
    export INFERSSD_AUDIT_LOGITS_PATH="$run/logits.f32"
fi
engine_run=("$engine")
if [[ -n "${DS1214_SPEC_NSYS_OUT:-}" ]]; then
    nsys_trace=${DS1214_SPEC_NSYS_TRACE:-cuda,nvtx,osrt}
    engine_run=(nsys profile --force-overwrite true -o "$DS1214_SPEC_NSYS_OUT" --trace="$nsys_trace" "$engine")
    printf '%s\n' "${engine_run[*]}" > "$run/nsys-wrap.txt"
fi
{
    printf 'env LD_LIBRARY_PATH=%q ' "$LD_LIBRARY_PATH"
    if [[ -v GGML_OP_OFFLOAD_MIN_BATCH ]]; then printf '%q ' "GGML_OP_OFFLOAD_MIN_BATCH=$GGML_OP_OFFLOAD_MIN_BATCH"; fi
    for key in "${!INFERSSD_@}" "${!LLAMA_SPEC_@}"; do
        [[ -n "$key" ]] && printf '%q ' "$key=${!key}"
    done
    printf '%q ' "${variant_env[@]}" "${audit_env[@]}" GGML_FA_SPARSE_IDX="$sparse"
    printf '%q ' "$engine" "${args[@]}"
    printf '\n'
} > "$run/command.sh"
printf '%s\n' "$run"
src="$work/$engine_tree/engine"
sha256sum "$engine" "$work/$engine_tree"/build-linux-cuda/bin/lib{llama,ggml-cuda,ggml-cpu}.so "$work/$engine_tree/engine/src/models/deepseek41.cpp" "$work/$engine_tree/engine/tools/server/server-context.cpp" "$work/$engine_tree/engine/src/llama-kv-cache-dsv4.cpp" \
    "$src/ggml/src/ggml-cuda/fattn-common.cuh" "$src/ggml/src/ggml-cuda/fattn-sparse.cuh" \
    "$src/ggml/src/ggml-cpu/ssd/cpu-prefill.cpp" "$src/ggml/src/ggml-cpu/ssd/cpu-sink.cpp" \
    "$src/common/speculative.cpp" "$src/src/llama-context.cpp" "$work/$engine_tree/build-linux-cuda/bin/libllama-common.so" \
    "$logs/$client" "$logs/run_retrieval.py" "$logs/grade_function.py" "$logs/real_cases.py" "$logs/run-spec-eval-128k.sh" > "$run/hashes.txt"
if [[ -f "$src/common/speculative-cost.h" ]]; then sha256sum "$src/common/speculative-cost.h" >> "$run/hashes.txt"; fi
bash "$logs/hash-extension.sh" "$work/$engine_tree" "$run/hashes.txt"
date -u +%s.%N > "$run/launch.time"
env "${variant_env[@]}" "${audit_env[@]}" GGML_FA_SPARSE_IDX="$sparse" "${engine_run[@]}" "${args[@]}" > "$run/server.log" 2>&1 &
pid=$!
watchdog=
gpu_monitor=
cleanup() {
    # 正常完成后等采样器读取最后一份 /proc，异常退出仍立即关闭服务。
    if [[ -n $watchdog && -s "$run/client-end.time" ]]; then
        wait "$watchdog" 2>/dev/null || true
        watchdog=
    fi
    [[ -z $gpu_monitor ]] || kill "$gpu_monitor" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    # nsys needs to finalize/flush large reports after SIGTERM (observed ~30 s).
    for ((i=0; i<120; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    [[ -z $watchdog ]] || wait "$watchdog" 2>/dev/null || true
    [[ -z $gpu_monitor ]] || wait "$gpu_monitor" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
(
    while kill -0 "$pid" 2>/dev/null; do
        last_sample=0
        if [[ -s "$run/client-end.time" ]]; then last_sample=1; fi
        awk -v now="$(date +%s)" '/^(MemAvailable|SwapFree|VmRSS|VmHWM|VmSwap|read_bytes|RssAnon|RssFile|RssShmem):/{v[$1]=$2} END{printf "%s %s %s %s %s %s %s %s %s %s\n", now,v["MemAvailable:"],v["SwapFree:"],v["VmRSS:"],v["VmHWM:"],v["VmSwap:"],v["read_bytes:"],v["RssAnon:"]+0,v["RssFile:"]+0,v["RssShmem:"]+0}' /proc/meminfo "/proc/$pid/status" "/proc/$pid/io" || break
        if ! awk '/^MemAvailable:/{exit !($2 >= 3145728)}' /proc/meminfo; then
            printf 'Guard: Linux MemAvailable fell below 3 GiB\n' >&2
            kill -TERM "$pid" 2>/dev/null || true
            break
        fi
        if ((last_sample)); then break; fi
        sleep 1
    done
) > "$run/resources.tsv" 2> "$run/watchdog.log" &
watchdog=$!
/usr/lib/wsl/lib/nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv --loop=1 > "$run/gpu.csv" 2> "$run/gpu-sampler.log" &
gpu_monitor=$!
base="http://127.0.0.1:$port"
ready=0
for ((i=0; i<90; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    if curl -q -fsS --noproxy '*' --max-time 2 "$base/health" -o "$run/health.json" 2>/dev/null; then ready=1; break; fi
    sleep 1
done
if (( ready == 0 )); then tail -n 40 "$run/server.log" >&2; exit 3; fi
date -u +%s.%N > "$run/ready.time"
np_args=()
if [[ -n "$n_predict" ]]; then np_args=(--n-predict "$n_predict"); fi
if [[ $label == -direct ]]; then np_args+=(--direct); fi
set +e
timeout --signal=TERM --kill-after=10s "$((timeout_s + 30))s" python3 -B "$logs/$client" \
    "$port" "$run" "$task" "$size" --timeout "$timeout_s" "${np_args[@]}"
rc=$?
set -e
date -u +%s.%N > "$run/client-end.time"
echo "rc=$rc root=$run"
exit "$rc"
