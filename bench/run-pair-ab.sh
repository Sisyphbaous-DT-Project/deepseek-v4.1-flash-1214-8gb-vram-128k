#!/usr/bin/env bash
# 相同批容量，不改变正式服务参数。各臂独立重启，按调用方指定顺序运行。
set -euo pipefail
cd "$(dirname "$0")"
rows=${1:?one microbatch width}
shift
[[ $rows =~ ^(128|256|512|1024|2048)$ && $# -gt 0 ]] || exit 2
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
export INFERSSD_PAIR_ROWS=$rows INFERSSD_FA_WHOLE_TILES=1
export P04_SPEC=plain P04_PROFILE=${P04_PROFILE:-numeric}
pieces=${P04_GROUPS:-2}
[[ "$pieces" =~ ^[2-8]$ ]] || exit 2
export P04_BATCH=$((pieces * rows)) P04_PREDICT=${P04_PREDICT:-5}
export P04_ROWS=${P04_CHECK_ROWS:-$P04_BATCH}
[[ $P04_ROWS =~ ^[1-9][0-9]*$ ]] && (( P04_ROWS <= P04_BATCH && P04_ROWS > rows )) || exit 2
export P04_CONTEXT=${P04_CONTEXT:-$((P04_ROWS > 2048 ? P04_ROWS + 1024 : 4096))}
export P04_LOGITS=1 P04_ROUTES=1 P04_SAVE=0 P04_SHORT_PROBE=0
export INFERSSD_PREFILL_AUDIT_ROWS=$rows
if ((P04_ROWS < 8192 && P04_ROWS != 2048)); then P04_SHORT_PROBE=1; fi
for arm in "$@"; do
    [[ $arm =~ ^(native|wide|serial|shared)$ ]] || exit 2
    printf 'mode=%s rows=%s profile=%s\n' "$arm" "$rows" "$P04_PROFILE"
    INFERSSD_PAIRED_PREFILL=$arm bash run-window-ab.sh 0
done
