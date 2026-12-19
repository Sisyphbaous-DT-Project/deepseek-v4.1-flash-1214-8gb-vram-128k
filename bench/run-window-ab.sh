#!/usr/bin/env bash
# 固定请求和服务二进制，显式传入注意力分块顺序。
set -euo pipefail
cd "$(dirname "$0")"
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
export P04_PROFILE=${P04_PROFILE:-numeric} P04_SPEC=${P04_SPEC:-plain} P04_PROBS=5
export P04_CLIENT=run-window-check.py P04_BATCH=${P04_BATCH:-2048} P04_PREDICT=${P04_PREDICT:-4}
export INFERSSD_PREFILL_AUDIT_ROWS=${INFERSSD_PREFILL_AUDIT_ROWS:-512}
for tile in "$@"; do
    echo "profile=$P04_PROFILE spec=$P04_SPEC tile=$tile batch=$P04_BATCH"
    # Windows 显存统计有释放延迟。仅等待上个服务退出，不改变原有准入线。
    for ((i=0;i<30;i++)); do
        if ! pgrep -x inferssd-server >/dev/null && /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
            awk 'NR==1 && $1>=6400 {ok=1} END{exit !(NR==1 && ok)}'; then break; fi
        sleep 1
    done
    INFERSSD_ATTN_UBATCH="$tile" bash run-p04-multiturn.sh
done
