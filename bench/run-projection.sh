#!/usr/bin/env bash
# 上下文、采样与专家预算相同，仅比较下一个 8 层或 16 层的两道注意力输出投影。
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
export LLAMA_SPEC_CONF_LOG=1 DS1214_SPEC_NGL=9 INFERSSD_PREFILL_AUDIT_ROWS=512
export DS1214_HOST_SAMPLING=1
function select_projections() {
    local count=$1 layers="" i
    unset DS1214_OVERRIDE_TENSOR
    if ((count)); then
        for ((i=32-count; i<32; ++i)); do
            layers=${layers:+$layers|}$i
        done
        export DS1214_OVERRIDE_TENSOR="^blk[.]($layers)[.]attn_output_(a|b)[.]weight$=CUDA0"
    fi
    echo "projection placement layers=$count"
}
case "${1:-list}" in
    list|--help)
        echo 'bash run-projection.sh profile|read|math|code'
        echo 'profile 记录 CPU 算子和完整词表。read 使用 32K 清单，math 和 code 各有三轮交替。'
        exit 0 ;;
    profile|read|math|code) (( $# == 1 )) || exit 2 ;;
    *) exit 2 ;;
esac
case "$1" in
    profile)
        export DS1214_SPEC_UBATCH=8192 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024 INFERSSD_EXPERT_UBATCH=0
        export INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PREFILL_ORDER=gpu DS1214_FA_SPARSE_IDX=1
        export INFERSSD_TRACE_FA=1 INFERSSD_CPU_OP_PROFILE_US=25 DS1214_READ_LOGITS=1
        for count in 0 8 16; do
            select_projections "$count"
            bash run-controls.sh lookup 8192 plain
        done ;;
    read)
        export DS1214_SPEC_UBATCH=8192 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024 INFERSSD_EXPERT_UBATCH=0
        export INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PREFILL_ORDER=gpu DS1214_FA_SPARSE_IDX=1
        export INFERSSD_TRACE_FA=1 INFERSSD_PAIR_PARTIAL=1 INFERSSD_GATHER_MIN_HISTORY=8192
        export INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_CANDIDATE_EARLY=1 DS1214_READ_LOGITS=1
        for count in 16 8 0; do
            select_projections "$count"
            bash run-controls.sh lookup 32768 plain
        done ;;
    math|code)
        export DS1214_SPEC_N_PREDICT=384
        task=math-recheck
        if [[ $1 == code ]]; then task=code-windows; fi
        for count in 0 8 16 16 0 8 8 16 0; do
            select_projections "$count"
            bash run-controls.sh "$task" 2048 fixed
        done ;;
esac
