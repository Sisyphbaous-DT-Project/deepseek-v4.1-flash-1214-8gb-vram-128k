#!/usr/bin/env bash
# 固定的五片实验矩阵。只运行命令行选中的一组，输出目录和资源保护沿用底层运行器。
set -euo pipefail
cd "$(dirname "$0")"
umask 077
usage() {
    cat <<'HELP'
bash run-study.sh <组名>
  policy      普通步与草稿决策、动态规划、留出代码及数学
  traffic     按需与预读、预算及读线程，共 11 个请求
  matrix      主存 0/1280/4096/8192 MiB 与深度 0/2/4/16 的 16 个组合
  retention   代码题的 6 种留存和热度策略
  grid        2K/8K 复制与 2K 检索，宽 2/3/5、四档门槛和普通基线
  ngram       8K 的 n-gram 草稿与逐行/合批重放
  prime       32K 和 64K 显存预分配测试，关开开关
  placement   8K 检索，8/9 层卸载交替三次
  residency   256K 同版文件映射释放开关，每臂可读数 TB
  refit       128K 不裁剪，观察缩批后的非整宽拼接
  history     32K 备用清单的跨批预读对照
  ladder      单进程长度切换，另做一次 CPU 算子计时
  delta       同版本开关差量提交，32K 与 128K
  partial     4736、4288、3904、3264 行的串行与共享数值对照
  dialogue    交接纠错和旧书交换，包含冷重算
  guard       固定 CPU 专家，比较整批保护与不裁剪
  slots N     原槽追加、恢复、冷重算，以及新进程重载同一文件
  retry       128K 关闭尾裁，成组重试与原生降档对照
  alt N       第二份独立数字清单，保留完整词表
  branch N [lookup|lookup-alt]   保存公共清单后分支提问
  traced N    三臂历史位置观测。256K 每臂可读数 TB
  factorial   8K 共享、尾裁和跨层预读，含数值与计时
  carry       8K 共享、尾裁和跨批保留
N 取 2048、8192、16384、32768、65536、131072 或 262144。
HELP
}
name=${1:-list}
if [[ "$name" == list || "$name" == --help ]]; then usage; exit 0; fi
if [[ "$name" == branch || "$name" == traced || "$name" == slots || "$name" == alt ]]; then
    n=${2:-0}
    [[ "$n" =~ ^(2048|8192|16384|32768|65536|131072|262144)$ ]] || { usage >&2; exit 2; }
    seed=${3:-lookup}
    [[ "$seed" == lookup || "$seed" == lookup-alt ]] || exit 2
    if [[ "$name" == branch ]]; then (( $# <= 3 )); else (( $# == 2 )); fi
else
    (( $# == 1 )) || { usage >&2; exit 2; }
fi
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

case "$name" in
    policy)
        DS1214_SPEC_N_PREDICT=256 bash run-controls.sh code-unique 2048 cost_dp measured fixed
        DS1214_SPEC_N_PREDICT=144 bash run-controls.sh code-fix 2048 measured cost_dp
        DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-recheck 2048 cost_dp fixed measured
        DS1214_SPEC_N_PREDICT=384 bash run-controls.sh code-windows 2048 fixed cost_dp measured
        DS1214_SPEC_N_PREDICT=512 bash run-controls.sh math-batch-steps 2048 cost_dp measured
        DS1214_SPEC_N_PREDICT=100 bash run-controls.sh note 2048 measured cost_dp
        DS1214_SPEC_N_PREDICT=12 bash run-controls.sh lookup 8192 cost_dp
        DS1214_SPEC_N_MAX=31 bash run-controls.sh copy-exact 2048 cost_dp
    ;;
    traffic)
        for setting in baseline no-read low-depth priced local large-local large-off; do
            (
                echo "cache $setting"
                case "$setting" in
                    baseline) ;;
                    no-read) export DS1214_SPEC_PREFETCH_DEPTH=0 ;;
                    low-depth) export INFERSSD_PREFETCH_SINGLE=2 DS1214_SPEC_PREFETCH_READERS=1 ;;
                    priced) export INFERSSD_PREFETCH_BUDGET_MB=320 INFERSSD_PREFETCH_CALIBRATE=1 ;;
                    local) export INFERSSD_PREFETCH_SINGLE=3 INFERSSD_PREFETCH_LOCAL=1 DS1214_SPEC_PREFETCH_READERS=2 ;;
                    large-local) export DS1214_SPEC_RAM_MIB=13312 INFERSSD_PREFETCH_SINGLE=3 INFERSSD_PREFETCH_LOCAL=1 DS1214_SPEC_PREFETCH_READERS=2 ;;
                    large-off) export DS1214_SPEC_RAM_MIB=13312 DS1214_SPEC_PREFETCH_DEPTH=0 ;;
                esac
                DS1214_SPEC_N_PREDICT=256 bash run-controls.sh code-unique 2048 plain
            )
        done
        for size in 11264 13312; do
            DS1214_SPEC_RAM_MIB=$size DS1214_SPEC_N_MAX=31 INFERSSD_RESERVE_ADJACENT=1 INFERSSD_ENGRAM_LOCAL=1 INFERSSD_DECODE_GRAPH_REUSE=1 INFERSSD_LAZY_QUANT=1 bash run-controls.sh copy-exact 2048 history
            DS1214_SPEC_RAM_MIB=$size DS1214_SPEC_N_PREDICT=384 bash run-controls.sh math-stock 2048 fixed
        done
    ;;
    matrix)
        export DS1214_SPEC_LOOKAHEAD=0
        for xy in 4096,4 8192,0 1280,2 0,16 1280,16 4096,0 0,2 8192,4 0,4 1280,0 8192,16 4096,2 8192,2 0,0 4096,16 1280,4; do
            IFS=, read -r ram depth <<< "$xy"
            echo "cache-grid ram=$ram depth=$depth"
            DS1214_SPEC_RAM_MIB=$ram DS1214_SPEC_PREFETCH_DEPTH=$depth bash run-controls.sh copy-exact 2048 fixed
        done
    ;;
    retention)
        export DS1214_SPEC_N_PREDICT=256
        for setting in baseline carry tail both heat combined; do
            (
                echo "phase $setting"
                case "$setting" in
                    baseline) ;;
                    carry) export INFERSSD_CARRY_PER_LAYER=16 ;;
                    tail) export INFERSSD_PREFILL_RECENT_ROWS=64 ;;
                    both) export INFERSSD_PREFILL_RECENT_ROWS=64 INFERSSD_CARRY_PER_LAYER=16 ;;
                    heat) export INFERSSD_CACHE_BLOCK_HEAT=1 ;;
                    combined) export INFERSSD_PREFILL_RECENT_ROWS=64 INFERSSD_CARRY_PER_LAYER=16 INFERSSD_CACHE_BLOCK_HEAT=1 ;;
                esac
                bash run-controls.sh code-unique 2048 fixed
            )
        done
    ;;
    grid)
        # 调换各宽度内的阈值顺序，避免把顺序升温当作阈值效应。
        for spec in copy-exact,2048 copy-exact,8192 retrieval,2048; do
            IFS=, read -r task n <<< "$spec"
            bash run-controls.sh "$task" "$n" plain
            for width in 2 5 3; do
                case "$width" in
                    2) conf=(0 0.65 0.5 0.75) ;;
                    5) conf=(0.75 0.5 0.65 0) ;;
                    3) conf=(0.5 0 0.75 0.65) ;;
                esac
                for p in "${conf[@]}"; do
                    echo "width=$width p_min=$p"
                    DS1214_SPEC_N_MAX=$width DS1214_SPEC_DRAFT_P_MIN=$p bash run-controls.sh "$task" "$n" adaptive
                done
            done
        done
    ;;
    ngram)
        export LLAMA_SPEC_DIFF_ROLLBACK=0
        for task in copy-exact retrieval; do
            for replay in 0 1; do
                echo "8K ngram $task replay=$replay"
                LLAMA_SPEC_REPLAY_BATCH=$replay bash run-long-1214.sh 8192 "$task" ngram-simple
            done
        done
    ;;
    prime)
        set_reading_options
        export DS1214_HOST_SAMPLING=1 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_PAIR_PARTIAL=1 INFERSSD_ENGRAM_DETACH=1
        for n in 32768 65536; do
            for mib in 0 2816 2816 0; do
                echo "length=$n prime=$mib"
                INFERSSD_VRAM_PRIME_MIB=$mib bash run-controls.sh lookup "$n" fixed
            done
        done
    ;;
    placement)
        for layers in 9 8 8 9 9 8; do
            echo "8K offload=$layers"
            DS1214_SPEC_NGL=$layers bash run-controls.sh retrieval 8192 fixed
        done
    ;;
    residency)
        set_reading_options
        export DS1214_READ_LOGITS=1 DS1214_HOST_SAMPLING=1 INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8
        for flag in 0 1; do
            echo "256K gpu_ready detach=$flag"
            INFERSSD_ENGRAM_DETACH=$flag bash run-controls.sh lookup 262144 plain
        done
    ;;
    refit)
        set_reading_options
        export DS1214_READ_LOGITS=1 DS1214_HOST_SAMPLING=1 INFERSSD_PREFILL_ORDER=gpu
        export INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_PAIR_PARTIAL=1 INFERSSD_ENGRAM_DETACH=1
        DS1214_SPEC_VARIANT=D-hybrid-off-noreuse bash run-controls.sh lookup 131072 plain
    ;;
    history)
        set_reading_options
        export INFERSSD_PREFILL_ORDER=gpu DS1214_HOST_SAMPLING=1 INFERSSD_ENGRAM_DETACH=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1
        for setting in base rank half; do
            (
                echo "prefill history $setting"
                if [[ $setting != base ]]; then export INFERSSD_PREFILL_HISTORY=$setting; fi
                bash run-controls.sh lookup-alt 32768 plain
            )
        done
    ;;
    ladder)
        set_prefix_options
        export P04_CLIENT=run-lookup-ladder.py P04_CONTEXT=33792 DS1214_SPEC_TIMEOUT=1800
        export INFERSSD_SPARSE_ROWS=8
        for cutoff in 0 16384 8192 1048576; do
            echo "ladder $cutoff"
            INFERSSD_GATHER_MIN_HISTORY=$cutoff bash run-p04-multiturn.sh
        done
        echo "profile"
        INFERSSD_CPU_OP_PROFILE_US=25 INFERSSD_GATHER_MIN_HISTORY=8192 bash run-p04-multiturn.sh
    ;;
    delta)
        set_reading_options
        export DS1214_HOST_SAMPLING=1 INFERSSD_GATHER_MIN_HISTORY=8192 INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_PAIR_PARTIAL=1 INFERSSD_ENGRAM_DETACH=1 LLAMA_SPEC_REPLAY_BATCH=1
        for n in 32768 131072; do
            for flag in 0 1; do
                echo "same build delta=$flag length=$n"
                LLAMA_SPEC_DIFF_ROLLBACK=$flag bash run-controls.sh lookup "$n" fixed
            done
        done
    ;;
    partial)
        set_prefix_options
        export P04_TAIL=0 P04_CLIENT=run-window-check.py P04_LOGITS=1 P04_ROUTES=1 P04_PROBS=5 P04_PREDICT=6 P04_SHORT_PROBE=1 P04_CONTEXT=9216
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_EXPERT_UBATCH=1024 INFERSSD_PREFILL_AUDIT_ROWS=1024
        for size in 4736 4288 3904 3264; do
            for mode in serial shared; do
                echo "fallback sample $size $mode"
                INFERSSD_PAIRED_PREFILL=$mode P04_ROWS=$size bash run-p04-multiturn.sh
            done
        done
    ;;
    dialogue)
        export P04_CLIENT=run-dialogue.py P04_PROFILE=fast P04_PREDICT=256 DS1214_HOST_SAMPLING=1
        export INFERSSD_DSV41_RAW_POS=1 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_ROWS=512 INFERSSD_EXPERT_UBATCH=0
        export INFERSSD_PAIR_PARTIAL=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PAIR_PACK=1 INFERSSD_PREFILL_ORDER=gpu_ready
        export INFERSSD_TRACE_FA=1 DS1214_FA_SPARSE_IDX=1
        for treatment in plain,1 dspark,1 cost_dp,1 plain,0 dspark,0; do
            IFS=, read -r method ahead <<< "$treatment"
            echo "note $method ahead=$ahead"
            P04_SPEC=$method DS1214_SPEC_LOOKAHEAD=$ahead bash run-p04-multiturn.sh
        done
        for method in plain cost_dp; do
            echo "book $method"
            P04_SPEC=$method P04_SCENARIO=book DS1214_SPEC_LOOKAHEAD=1 bash run-p04-multiturn.sh
        done
    ;;
    guard)
        export P04_CLIENT=run-window-check.py P04_SPEC=plain P04_LOGITS=1 P04_ROUTES=1 P04_PROBS=5 P04_PREDICT=10 P04_PROFILE=numeric P04_BATCH=2048 P04_UBATCH=2048
        export DS1214_FA_SPARSE_IDX=1 INFERSSD_ATTN_UBATCH=0 INFERSSD_EXPERT_UBATCH=512 INFERSSD_FA_WHOLE_TILES=1 INFERSSD_LAZY_QUANT=1 INFERSSD_PAIRED_PREFILL=shared INFERSSD_PAIR_PACK=1 INFERSSD_PAIR_ROWS=512 INFERSSD_SPARSE_ROWS=0 INFERSSD_TRACE_FA=1
        for flag in 0 20; do
            echo "fixed guard $flag"
            P04_TAIL=$flag INFERSSD_P02_WHOLE_BATCH=2 bash run-p04-multiturn.sh
        done
    ;;
    slots)
        set_prefix_options
        export P04_LOGITS=1 P04_PROBS=5 P04_SAVE=1 P04_PREDICT=12
        export P04_ROWS="$n" P04_CONTEXT=$((n+1024)) DS1214_SPEC_TIMEOUT=$((1200+n/24))
        export INFERSSD_DSV41_RAW_POS=1 INFERSSD_FA_WHOLE_TILES=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192
        export INFERSSD_PREFILL_ORDER=gpu INFERSSD_EXPERT_UBATCH=1024
        # 即使冷重算的 ID 不同也保留跨进程证据，最后原样返回首个比较的失败码。
        rc=0
        export P04_CLIENT=run-window-check.py
        first=$(bash run-p04-multiturn.sh) || rc=$?
        printf '%s\n' "$first"
        path=${first%%$'\n'*}
        if [[ $rc != 0 && $rc != 3 && $rc != 4 ]]; then exit "$rc"; fi
        [[ $first == *"rc=$rc run=$path" && ${path##*/} == p04-multiturn-* ]] || exit 2
        export P04_REFERENCE=${path##*/} P04_CLIENT=run-slot-reopen.py
        bash run-p04-multiturn.sh
        exit "$rc"
    ;;
    retry)
        set_reading_options
        export DS1214_READ_LOGITS=1 DS1214_HOST_SAMPLING=1 INFERSSD_PREFILL_ORDER=gpu
        export INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_PAIR_PARTIAL=1 INFERSSD_ENGRAM_DETACH=1
        export DS1214_SPEC_VARIANT=D-hybrid-off-noreuse
        for mode in 0 1; do
            echo "refit 128K rejoin=$mode"
            INFERSSD_PAIR_REFIT=$mode bash run-controls.sh lookup 131072 plain
        done
    ;;
    alt)
        set_reading_options
        export DS1214_READ_LOGITS=1 DS1214_HOST_SAMPLING=1 INFERSSD_PREFILL_ORDER=gpu
        export INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_PAIR_PARTIAL=1 INFERSSD_ENGRAM_DETACH=1
        export INFERSSD_GATHER_MIN_HISTORY=8192
        bash run-controls.sh lookup-alt "$n" plain
    ;;
    branch)
        set_prefix_options
        export P04_CLIENT=run-lookup-branches.py P04_SAVE=1 P04_SCENARIO="$seed" P04_ROWS="$n" P04_CONTEXT=$((n+1024))
        export INFERSSD_DSV41_RAW_POS=1 INFERSSD_FA_WHOLE_TILES=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_GATHER_MIN_HISTORY=8192
        export DS1214_SPEC_TIMEOUT=$((1200+n/48))
        bash run-p04-multiturn.sh
    ;;
    traced)
        set_reading_options
        export DS1214_READ_LOGITS=1 DS1214_HOST_SAMPLING=1 INFERSSD_PREFILL_ORDER=gpu
        export INFERSSD_CANDIDATE_EARLY=1 INFERSSD_SPARSE_ROWS=8 INFERSSD_TRACE_SELECTION_FROM=$((n-56))
        if (( n >= 32768 )); then export INFERSSD_ENGRAM_DETACH=1; fi
        for arm in 11 10 01; do
            (
                export DS1214_FA_SPARSE_IDX=${arm:0:1}
                if [[ ${arm:1:1} == 0 ]]; then export DS1214_SPEC_VARIANT=D-hybrid-off-noreuse; fi
                bash run-controls.sh lookup "$n" plain
            )
        done
    ;;
    factorial)
        for capture in 1 0; do
            DS1214_FULL_AUDIT=$capture bash run-factorial.sh
        done
    ;;
    carry)
        DS1214_FULL_AUDIT=0 DS1214_FACTOR_CARRY=1 bash run-factorial.sh
    ;;
    *) usage >&2; exit 2 ;;
esac
