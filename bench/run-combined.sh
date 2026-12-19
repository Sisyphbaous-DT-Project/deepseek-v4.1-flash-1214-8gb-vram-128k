#!/usr/bin/env bash
# 扩展同一构建的组合对照，保留每次启动的完整记录。
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
export LLAMA_SPEC_CONF_LOG=1 INFERSSD_PREFILL_AUDIT_ROWS=512
if [[ $# == 0 || ${1:-} == --help ]]; then
    cat <<'HELP'
bash run-combined.sh <组名>
  depth4      4 GiB 深度 2 和 4 各两次交替，配合 run-study.sh matrix 和 run-matched.sh depth
  direct      不填充的真实题面，四类任务，两种解码各三次独立启动
  rollback    三种实际任务开启或关闭差量提交，固定草稿宽 5，整块重算
  budget      固定宽 5，11/13 GiB × 预读深度 2/8 × 跨阶段留存开关，编程和库存题
  history     13 GiB，31 和 41 草稿上限，2K 和 8K 各三轮
  copy-long   同版 8K 查表复制，普通、固定草稿和纯历史的跨微批预填
  consensus   逐行名次和多行倒数排名融合，记录实际下一层候选
  read128     128K 主清单，固定顺序、普通生成与历史过滤，各三次
HELP
    exit 0
fi
(( $# == 1 )) || exit 2
set_long_reading() {
    export DS1214_SPEC_UBATCH=8192 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024
    export INFERSSD_PAIR_PARTIAL=1 INFERSSD_PREFILL_ORDER=gpu INFERSSD_EXPERT_UBATCH=0
    export INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1 INFERSSD_TRACE_FA=1 DS1214_FA_SPARSE_IDX=1
    export DS1214_HOST_SAMPLING=1
}
set_history_options() {
    export INFERSSD_RESERVE_ADJACENT=1 INFERSSD_ENGRAM_LOCAL=1 INFERSSD_DECODE_GRAPH_REUSE=1 INFERSSD_LAZY_QUANT=1
}
case "$1" in
    depth4)
        export DS1214_SPEC_LOOKAHEAD=0 DS1214_SPEC_RAM_MIB=4096
        for depth in 2 4 4 2; do
            echo "additional depth=$depth"
            DS1214_SPEC_PREFETCH_DEPTH=$depth bash run-controls.sh copy-exact 2048 fixed
        done
    ;;
    direct)
        export DS1214_DIRECT_PROMPT=1
        for pair in plain,fixed fixed,plain plain,fixed; do
            IFS=, read -r first second <<< "$pair"
            DS1214_SPEC_N_PREDICT=100 bash run-controls.sh note 2048 "$first" "$second"
            DS1214_SPEC_N_PREDICT=144 bash run-controls.sh code-fix 2048 "$second" "$first"
            DS1214_SPEC_N_PREDICT=384 bash run-controls.sh code-windows 2048 "$first" "$second"
            DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-recheck 2048 "$second" "$first"
        done
    ;;
    rollback)
        for param in note,100,0 code-fix,144,1 math-batch-steps,192,0; do
            IFS=, read -r task predict first <<< "$param"
            for flag in "$first" "$((1-first))"; do
                echo "rollback $task delta=$flag"
                LLAMA_SPEC_REPLAY_BATCH=1 LLAMA_SPEC_DIFF_ROLLBACK=$flag DS1214_SPEC_N_PREDICT=$predict bash run-controls.sh "$task" 2048 fixed
            done
        done
    ;;
    budget)
        for param in code-unique,256 math-stock,384; do
            IFS=, read -r task predict <<< "$param"
            order=(101 010 110 001 100 011 000 111)
            if [[ $task == math-stock ]]; then order=(111 000 011 100 001 110 010 101); fi
            for p in "${order[@]}"; do
                amount=$((11264+2048*${p:0:1}))
                depth=$((2+6*${p:1:1}))
                arm=fixed
                if [[ ${p:2:1} == 1 ]]; then arm=retained; fi
                echo "budget $task ram=$amount depth=$depth arm=$arm"
                DS1214_SPEC_N_PREDICT=$predict DS1214_SPEC_RAM_MIB=$amount DS1214_SPEC_PREFETCH_DEPTH=$depth bash run-controls.sh "$task" 2048 "$arm"
            done
        done
    ;;
    history)
        set_history_options
        export DS1214_SPEC_RAM_MIB=13312
        for n in 2048 8192; do
            for width in 41 31 31 41 41 31; do
                echo "copy $n width=$width"
                DS1214_SPEC_N_MAX=$width bash run-controls.sh copy-exact "$n" history
            done
        done
    ;;
    copy-long)
        set_long_reading
        for arm in plain fixed history; do
            (
                if [[ $arm == history ]]; then
                    set_history_options
                    export DS1214_SPEC_N_MAX=41
                fi
                bash run-controls.sh copy-exact 8192 "$arm"
            )
        done
    ;;
    consensus)
        export INFERSSD_AUDIT_DECODE_HINTS=1
        for task in code-unique math-stock copy-exact; do
            (
                arm=fixed
                order=(0 1)
                case "$task" in
                    code-unique) export DS1214_SPEC_N_PREDICT=256 ;;
                    math-stock) export DS1214_SPEC_N_PREDICT=384; order=(1 0) ;;
                    copy-exact) arm=history; set_history_options; export DS1214_SPEC_N_MAX=41 DS1214_SPEC_RAM_MIB=13312 ;;
                esac
                for flag in "${order[@]}"; do
                    echo "consensus $task flag=$flag"
                    INFERSSD_HINT_CONSENSUS=$flag bash run-controls.sh "$task" 2048 "$arm"
                done
            )
        done
    ;;
    read128)
        set_long_reading
        export INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
        for policy in half base base half half base; do
            (
                echo "read128 policy=$policy"
                unset INFERSSD_PREFILL_HISTORY
                if [[ $policy == half ]]; then export INFERSSD_PREFILL_HISTORY=half; fi
                bash run-controls.sh lookup 131072 plain
            )
        done
    ;;
    *) echo "使用 bash run-combined.sh --help 查看组名" >&2; exit 2 ;;
esac
