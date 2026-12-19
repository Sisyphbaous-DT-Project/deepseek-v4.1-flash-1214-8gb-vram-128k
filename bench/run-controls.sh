#!/usr/bin/env bash
# 同一题目按给定顺序执行，环境变量只作用于当前子进程。
set -euo pipefail
cd "$(dirname "$0")"
task=${1:?task}
size=${2:?prompt length}
shift 2
[[ $# -gt 0 ]] || exit 2
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
for arm in "$@"; do
    (
        case "$arm" in
            plain) spec=none ;;
            fixed) spec=draft-dspark ;;
            retained)
                spec=draft-dspark
                export INFERSSD_PREFILL_RECENT_ROWS=64 INFERSSD_CARRY_PER_LAYER=16 INFERSSD_CACHE_BLOCK_HEAT=1 ;;
            history) spec=suffix; export INFERSSD_SUFFIX_ONLY=1 DS1214_SPEC_N_MIN=1 ;;
            adaptive) spec=draft-dspark; export DS1214_SPEC_N_MIN=1 ;;
            suffix|cost|mixed|measured|cost_dp)
                spec=draft-dspark
                export INFERSSD_DRAFT_POLICY=$arm DS1214_SPEC_N_MIN=1 ;;
            *) echo "unknown arm $arm" >&2; exit 2 ;;
        esac
        printf 'arm=%s task=%s size=%s start=%s\n' "$arm" "$task" "$size" "$(date -u +%FT%TZ)"
        for ((i=0;i<30;i++)); do
            if ! pgrep -x inferssd-server >/dev/null && /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
                awk 'NR==1 && $1>=6400 {ok=1} END{exit !(NR==1 && ok)}'; then break; fi
            sleep 1
        done
        bash run-long-1214.sh "$size" "$task" "$spec"
        printf 'arm=%s end=%s\n' "$arm" "$(date -u +%FT%TZ)"
    )
done
