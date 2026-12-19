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
port=${DS1214_SPEC_PORT:-18821}
timeout_s=${DS1214_SPEC_TIMEOUT:-900}
tree="$work/${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}"
engine="$tree/build-linux-cuda/bin/inferssd-server"
profile=${P04_PROFILE:-fast}
client=${P04_CLIENT:-run-multiturn-reuse.py}
spec=${P04_SPEC:-dspark}
case "$profile" in
    fast) vram=2147483648; depth=${DS1214_SPEC_PREFETCH_DEPTH:-8}; batch=2048; prime=2816 ;;
    numeric) vram=0; depth=0; batch=512; prime=0 ;;
    *) exit 2 ;;
esac
batch=${P04_BATCH:-$batch}
[[ "$client" == run-*.py && "$client" != */* && -f "$logs/$client" ]] || exit 2
[[ "$spec" == dspark || "$spec" == plain || "$spec" == measured || "$spec" == cost_dp ]] || exit 2
ahead=${DS1214_SPEC_LOOKAHEAD:-0}
readers=${DS1214_SPEC_PREFETCH_READERS:-3}
cache=${DS1214_SPEC_RAM_MIB:-11264}
[[ $ahead =~ ^[01]$ && $depth =~ ^[0-9]+$ && $readers =~ ^[0-9]+$ && $cache =~ ^[0-9]+$ ]] || exit 2
[[ -x $engine ]] || { echo "missing engine $engine" >&2; exit 2; }
export LD_LIBRARY_PATH="$work/cuda-12.9.1/lib:/usr/lib/wsl/lib"

exec 9>"$work/d02-cuda-factorial.lock"
flock -n -E 73 9
if pgrep -x inferssd-server >/dev/null; then exit 2; fi
awk '$1 == "MemAvailable:" && $2 >= 12582912 {ok=1} END {exit !ok}' /proc/meminfo
/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
    awk 'NR==1 && $1>=6400 {ok=1} END {exit !(NR==1 && ok)}'

run=$(mktemp -d "$out/p04-multiturn-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
cd "$work"
facts="$run/model-facts.json"
"$engine" --ssd-model-facts "$DS1214_MODEL_DIR/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf" >"$facts" 2>"$run/model-facts.log"
model=$(python3 - "$facts" "$run/settings.ssd" "$vram" "$depth" "$ahead" "$readers" "$cache" <<'PY'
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
Path(sys.argv[2]).write_text(
    "inferssd-settings 1\nexpert.source = " + json.dumps(files) + "\n"
    "host.headroom_mib = 8192\nhost.budget_mib = 20480\nhost.cache_max_bytes = %d\n"
    f"vram.budget = {sys.argv[3]}\nvram.max_slots = 384\nvram.reserve_mib = 1024\n"
    f"prefetch.depth = {sys.argv[4]}\nprefetch.readers = {sys.argv[6]}\nprefill.lookahead = {sys.argv[5]}\nmodel.engram_prefetch = 0\n"
    "kv.spill_directory = []\n" % (int(sys.argv[7]) * 1024 * 1024))
print(files[0])
PY
)
args=(-m "$model" --ssd-settings "$run/settings.ssd" --ssd-telemetry "$run/telemetry.jsonl"
    --host 127.0.0.1 --port "$port" -np 1 -c "${P04_CONTEXT:-4096}" -b "$batch" -ub "${P04_UBATCH:-$batch}" -t 10 -tb 10
    --mmap --defer-experts --no-repack --no-warmup --fit off --cache-ram 0
    --device CUDA0 --split-mode none -ngl "${P04_NGL:-9}" -fa on)
if [[ ${P04_SAVE:-0} == 1 ]]; then
    mkdir "$run/slots"
    args+=(--slot-save-path "$run/slots")
fi
if [[ ${DS1214_HOST_SAMPLING:-0} == 1 ]]; then args+=(--no-backend-sampling); fi
if [[ -n ${DS1214_OVERRIDE_TENSOR:-} ]]; then args+=(--override-tensor "$DS1214_OVERRIDE_TENSOR"); fi
if [[ "$spec" != plain ]]; then
    floor=5
    if [[ "$spec" != dspark ]]; then export INFERSSD_DRAFT_POLICY="$spec"; floor=1; fi
    args+=(--spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-n-min "$floor"
    --spec-draft-model "${DS1214_DRAFT:-$HOME/models/drafts/MicaQuant-MRE/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf}"
    --spec-draft-ngl 1 --spec-draft-device CUDA0 --spec-draft-p-min 0
    )
fi
if [[ ${P04_LOGITS:-0} == 1 ]]; then
    [[ "$spec" == plain && ${P04_PROBS:-0} -gt 0 ]] || exit 2
    export INFERSSD_AUDIT_LOGITS_PATH="$run/logits.f32"
fi
if [[ ${P04_ROUTES:-0} == 1 ]]; then
    export INFERSSD_AUDIT_ROUTE_PATH="$run/routes.bin"
fi
env_args=(
    INFERSSD_P02_REQUEST_LAYERS=${P04_TAIL:-20} INFERSSD_P02_REQUEST_GPU=1 LLAMA_GRAPH_REUSE_DISABLE=1
    INFERSSD_VRAM_PRIME_MIB=$prime INFERSSD_VRAM_WARM_FIRST_USE=0 INFERSSD_VRAM_UPLOAD_BATCH=1
    INFERSSD_FA_CPU_DECODE=1 LLAMA_SPEC_DIFF_ROLLBACK=1 LLAMA_SPEC_AUDIT=1 GGML_FA_SPARSE_IDX="$sparse"
)
{
    printf 'env LD_LIBRARY_PATH=%q ' "$LD_LIBRARY_PATH"
    if [[ -v GGML_OP_OFFLOAD_MIN_BATCH ]]; then printf '%q ' "GGML_OP_OFFLOAD_MIN_BATCH=$GGML_OP_OFFLOAD_MIN_BATCH"; fi
    for key in "${!INFERSSD_@}" "${!LLAMA_SPEC_@}"; do
        [[ -n "$key" ]] && printf '%q ' "$key=${!key}"
    done
    printf '%q ' "${env_args[@]}"
    printf '%q ' "$engine" "${args[@]}"
    printf '\n'
} > "$run/command.sh"
printf '%s\n' "$run"
printf '%s\n' "$profile $client $spec n_probs=${P04_PROBS:-0}" > "$run/profile.txt"
sha256sum "$engine" "$tree"/build-linux-cuda/bin/lib{llama,ggml-cuda,ggml-cpu}.so* "$tree/engine/src/models/deepseek41.cpp" "$tree/engine/tools/server/server-context.cpp" "$tree/engine/src/llama-kv-cache-dsv4.cpp" "$logs/$client" "$logs/run-multiturn-reuse.py" "$logs/run-p04-multiturn.sh" > "$run/hashes.txt"
bash "$logs/hash-extension.sh" "$tree" "$run/hashes.txt"
date -u +%s.%N > "$run/launch.time"
env "${env_args[@]}" "$engine" "${args[@]}" > "$run/server.log" 2>&1 &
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
        awk -v now="$(date +%s)" '/^(MemAvailable|SwapFree|VmRSS|VmHWM|VmSwap|read_bytes):/{v[$1]=$2} END{printf "%s %s %s %s %s %s %s\n", now,v["MemAvailable:"],v["SwapFree:"],v["VmRSS:"],v["VmHWM:"],v["VmSwap:"],v["read_bytes:"]}' /proc/meminfo "/proc/$pid/status" "/proc/$pid/io" || break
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
for ((i=0; i<150; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    if curl -q -fsS --noproxy '*' --max-time 2 "$base/health" -o "$run/health.json" 2>/dev/null; then ready=1; break; fi
    sleep 1
done
if (( ready == 0 )); then tail -n 60 "$run/server.log" >&2; exit 3; fi
date -u +%s.%N > "$run/ready.time"
set +e
timeout --signal=TERM --kill-after=10s "${timeout_s}s" python3 -B "$logs/$client" \
    "$port" "$run/multiturn" --n-predict "${P04_PREDICT:-24}" --timeout "$timeout_s" \
    > "$run/multiturn.out" 2> "$run/multiturn.err"
rc=$?
set -e
date -u +%s.%N > "$run/client-end.time"
echo "rc=$rc run=$run"
exit "$rc"
