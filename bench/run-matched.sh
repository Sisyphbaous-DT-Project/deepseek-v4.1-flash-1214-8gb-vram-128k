#!/usr/bin/env bash
# 补齐按已测条件换序的对照。默认只列实验组。
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
export LLAMA_SPEC_CONF_LOG=1 INFERSSD_PREFILL_AUDIT_ROWS=512
ulimit -c 0
set_reading_options() {
    export DS1214_SPEC_UBATCH=8192 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024 INFERSSD_EXPERT_UBATCH=0
    export INFERSSD_PREFILL_ORDER=gpu_ready INFERSSD_TRACE_FA=1 DS1214_FA_SPARSE_IDX=1
    export INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1
}
set_prefix_options() {
    export DS1214_SPEC_LOOKAHEAD=1 DS1214_HOST_SAMPLING=1 DS1214_FA_SPARSE_IDX=1 P04_BATCH=8192 P04_PREDICT=64 P04_SPEC=plain P04_PROFILE=fast
    export INFERSSD_LAZY_QUANT=1 INFERSSD_PAIR_PACK=1 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=1024 INFERSSD_EXPERT_UBATCH=0
    export INFERSSD_PAIR_PARTIAL=1 INFERSSD_PREFILL_ORDER=gpu_ready INFERSSD_TRACE_FA=1 INFERSSD_CANDIDATE_EARLY=1 INFERSSD_ENGRAM_DETACH=1
}

case "${1:-list}" in
    list|--help)
        cat <<'HELP'
bash run-matched.sh <组名>
  partial     四种非整宽的固定专家放置，对照 run-study.sh partial
  hints       8K 下一层 6/12 个候选的逐行记录
  forecasts   32K 候选宽度与历史过滤四组对照
  memo        单进程从 2K 切换到 32K 再返回，成组重试开关
  history     32K 跨批历史的第二、三次换序，先运行 run-study.sh history
  long        128K 主清单的半概率门槛开关
  capacity    11/13 GiB 缓存的复制任务换序复测，配合 run-study.sh traffic
  depth       4/8 GiB 的预读深度 2、4 换序复测，配合 run-study.sh matrix
  retention   跨阶段留存和整块计频组合的第二、三次换序，对照 run-study.sh retention
  readers     解码预读并发固定与按空闲窗口调整，三类任务
  reading     8K 和 32K 主清单，三轮共享、主机采样，交替配置
  verify      独立历史草稿宽度 31/41 的 2K 与 8K 对照
  dialogue    多轮交接脚本三种解码的第二和第三轮，加三次清空计时对照
  code        三类编程、两类数学和中文交接，三轮，另测固定宽 5 的留存策略
HELP
        exit 0 ;;
esac
(( $# == 1 )) || exit 2
case "$1" in
    partial)
        set_prefix_options
        export P04_PROFILE=numeric DS1214_SPEC_LOOKAHEAD=0
        export P04_TAIL=0 P04_CLIENT=run-window-check.py P04_LOGITS=1 P04_ROUTES=1 P04_PROBS=5 P04_PREDICT=6 P04_SHORT_PROBE=1 P04_CONTEXT=9216
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_EXPERT_UBATCH=1024 INFERSSD_PREFILL_AUDIT_ROWS=1024
        for size in 4736 4288 3904 3264; do
            for mode in serial shared; do
                echo "fallback sample $size $mode"
                INFERSSD_PAIRED_PREFILL=$mode P04_ROWS=$size bash run-p04-multiturn.sh
            done
        done
    ;;
    hints)
        set_prefix_options
        export P04_ROWS=8192 P04_CONTEXT=9216 P04_TAIL=20 P04_CLIENT=run-window-check.py
        export P04_LOGITS=1 P04_ROUTES=1 P04_PROBS=5 P04_PREDICT=6
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_EXPERT_UBATCH=1024 INFERSSD_PREFILL_AUDIT_ROWS=1024
        export INFERSSD_AUDIT_HINTS=1
        for width in 6 12; do
            echo "hint capture k=$width"
            INFERSSD_PREFILL_HINT_K=$width bash run-p04-multiturn.sh
        done
    ;;
    forecasts)
        set_reading_options
        export INFERSSD_PREFILL_ORDER=gpu DS1214_HOST_SAMPLING=1 INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
        for setting in 6,off 12,off 12,half 6,half; do
            (
                IFS=, read -r k method <<< "$setting"
                export INFERSSD_PREFILL_HINT_K=$k
                unset INFERSSD_PREFILL_HISTORY
                if [[ $method == half ]]; then export INFERSSD_PREFILL_HISTORY=half; fi
                echo "forecast k=$k history=$method"
                bash run-controls.sh lookup 32768 plain
            )
        done
    ;;
    memo)
        set_prefix_options
        export P04_CLIENT=run-lookup-ladder.py P04_CONTEXT=33792 DS1214_SPEC_TIMEOUT=1800
        export INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192
        for choice in 0 1; do
            echo "joined memo $choice"
            INFERSSD_PAIR_REFIT=$choice bash run-p04-multiturn.sh
        done
    ;;
    history)
        set_reading_options
        export INFERSSD_PREFILL_ORDER=gpu DS1214_HOST_SAMPLING=1 INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
        for setting in half base rank rank half base; do
            (
                echo "rotated prefill $setting"
                unset INFERSSD_PREFILL_HISTORY
                if [[ $setting != base ]]; then export INFERSSD_PREFILL_HISTORY=$setting; fi
                bash run-controls.sh lookup-alt 32768 plain
            )
        done
    ;;
    long)
        set_reading_options
        export INFERSSD_PREFILL_ORDER=gpu DS1214_HOST_SAMPLING=1 INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
        for policy in half base; do
            (
                echo "128K $policy"
                unset INFERSSD_PREFILL_HISTORY
                if [[ $policy == half ]]; then export INFERSSD_PREFILL_HISTORY=half; fi
                bash run-controls.sh lookup 131072 plain
            )
        done
    ;;
    capacity)
        for size in 13312 11264 11264 13312 13312 11264; do
            echo "copy RAM MiB=$size"
            DS1214_SPEC_RAM_MIB=$size DS1214_SPEC_N_MAX=31 INFERSSD_RESERVE_ADJACENT=1 INFERSSD_ENGRAM_LOCAL=1 INFERSSD_DECODE_GRAPH_REUSE=1 INFERSSD_LAZY_QUANT=1 bash run-controls.sh copy-exact 2048 history
        done
    ;;
    depth)
        export DS1214_SPEC_LOOKAHEAD=0
        for xy in 8192,2 4096,2 8192,4 4096,4 4096,4 8192,4 4096,2 8192,2; do
            IFS=, read -r ram depth <<< "$xy"
            echo "repeat cache ram=$ram depth=$depth"
            DS1214_SPEC_RAM_MIB=$ram DS1214_SPEC_PREFETCH_DEPTH=$depth bash run-controls.sh copy-exact 2048 fixed
        done
    ;;
    retention)
        export DS1214_SPEC_N_PREDICT=256
        for setting in combined baseline baseline combined; do
            echo "retention $setting"
            if [[ $setting == combined ]]; then
                INFERSSD_PREFILL_RECENT_ROWS=64 INFERSSD_CARRY_PER_LAYER=16 INFERSSD_CACHE_BLOCK_HEAT=1 bash run-controls.sh code-unique 2048 fixed
            else
                bash run-controls.sh code-unique 2048 fixed
            fi
        done
    ;;
    readers)
        export DS1214_SPEC_PREFETCH_READERS=3
        for method in 0 1; do
            echo "code plain readers=$method"
            INFERSSD_ADAPT_READERS=$method INFERSSD_PREFETCH_LOCAL=1 INFERSSD_PREFETCH_SINGLE=3 DS1214_SPEC_N_PREDICT=256 bash run-controls.sh code-unique 2048 plain
        done
        for method in 1 0; do
            echo "stock fixed readers=$method"
            INFERSSD_ADAPT_READERS=$method DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-stock 2048 fixed
        done
        for method in 0 1; do
            echo "history readers=$method"
            INFERSSD_ADAPT_READERS=$method DS1214_SPEC_RAM_MIB=13312 DS1214_SPEC_N_MAX=31 INFERSSD_RESERVE_ADJACENT=1 INFERSSD_ENGRAM_LOCAL=1 INFERSSD_DECODE_GRAPH_REUSE=1 INFERSSD_LAZY_QUANT=1 bash run-controls.sh copy-exact 2048 history
        done
    ;;
    reading)
        set_reading_options
        export DS1214_HOST_SAMPLING=1 INFERSSD_PREFILL_ORDER=gpu INFERSSD_PAIR_PARTIAL=1
        for n in 8192 32768; do
            (
                if (( n >= 16384 )); then
                    export INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
                fi
                for group in plain,fixed fixed,plain plain,fixed; do
                    IFS=, read -r first second <<< "$group"
                    bash run-controls.sh lookup "$n" "$first" "$second"
                done
            )
        done
    ;;
    verify)
        export INFERSSD_ENGRAM_LOCAL=1 INFERSSD_DECODE_GRAPH_REUSE=1 INFERSSD_LAZY_QUANT=1
        for width in 31 41 41 31 31 41; do
            echo "exact copy width=$width"
            DS1214_SPEC_N_MAX=$width bash run-controls.sh copy-exact 2048 history
        done
        for width in 41 31; do
            echo "8K copy width=$width"
            DS1214_SPEC_N_MAX=$width bash run-controls.sh copy-exact 8192 history
        done
    ;;
    dialogue)
        export P04_CLIENT=run-dialogue.py P04_PROFILE=fast P04_PREDICT=256 DS1214_HOST_SAMPLING=1
        export INFERSSD_DSV41_RAW_POS=1 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=512 INFERSSD_EXPERT_UBATCH=0
        export INFERSSD_PAIR_PARTIAL=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PAIR_PACK=1 INFERSSD_PREFILL_ORDER=gpu_ready
        export INFERSSD_TRACE_FA=1 DS1214_FA_SPARSE_IDX=1
        for method in reset cost_dp plain dspark reset dspark cost_dp reset plain; do
            echo "repeated note $method"
            if [[ $method == reset ]]; then
                P04_SPEC=cost_dp INFERSSD_DRAFT_RESET_COST=1 DS1214_SPEC_LOOKAHEAD=1 bash run-p04-multiturn.sh
            else
                P04_SPEC=$method DS1214_SPEC_LOOKAHEAD=1 bash run-p04-multiturn.sh
            fi
        done
    ;;
    code)
        # 三种解码循环换序，留存对照紧邻固定宽 5 的基线。
        for order in fixed,retained,measured,cost_dp measured,cost_dp,retained,fixed cost_dp,fixed,retained,measured; do
            IFS=, read -ra modes <<< "$order"
            DS1214_SPEC_N_PREDICT=256 bash run-controls.sh code-unique 2048 "${modes[@]}"
            DS1214_SPEC_N_PREDICT=144 bash run-controls.sh code-fix 2048 "${modes[@]}"
            DS1214_SPEC_N_PREDICT=384 bash run-controls.sh code-windows 2048 "${modes[@]}"
            DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-recheck 2048 "${modes[@]}"
            DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-stock 2048 "${modes[@]}"
            note_order=${order/retained,/}
            IFS=, read -ra note_modes <<< "$note_order"
            DS1214_SPEC_N_PREDICT=100 bash run-controls.sh note 2048 plain "${note_modes[@]}"
        done
    ;;
    *) echo "使用 bash run-matched.sh --help 查看组名" >&2; exit 2 ;;
esac
