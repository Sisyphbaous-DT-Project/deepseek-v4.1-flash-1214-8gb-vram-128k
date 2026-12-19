#!/usr/bin/env bash
# 三因素全组合。所有臂使用相同的主模型、输入、设备顺序、注意力微批与专家列上限。
set -euo pipefail
cd "$(dirname "$0")"
export DS1214_SPEC_TREE=${DS1214_SPEC_TREE:-${DS1214_BUILD_NAME:-ds1214}}
# 关闭 P02 时也用相同的主机采样，防止后端采样器阻止跨微批执行。
export DS1214_HOST_SAMPLING=1
export DS1214_SPEC_UBATCH=8192 DS1214_FA_SPARSE_IDX=1 INFERSSD_SPARSE_ROWS=1
export INFERSSD_PAIR_ROWS=2048 INFERSSD_EXPERT_UBATCH=2048 INFERSSD_PREFILL_ORDER=gpu
export INFERSSD_PREFILL_AUDIT_ROWS=2048 INFERSSD_TRACE_FA=1 INFERSSD_PAIR_PACK=1 INFERSSD_LAZY_QUANT=1
export DS1214_FULL_AUDIT=${DS1214_FULL_AUDIT:-1}
if (( $# == 0 )); then set -- 111 000 010 101 100 011 001 110; fi
for arm in "$@"; do
    [[ $arm =~ ^[01]{3}$ ]] || exit 2
    (
        export INFERSSD_PAIRED_PREFILL=serial DS1214_SPEC_VARIANT=D-hybrid-off-noreuse
        if [[ ${arm:0:1} == 1 ]]; then export INFERSSD_PAIRED_PREFILL=shared; fi
        if [[ ${arm:1:1} == 1 ]]; then export DS1214_SPEC_VARIANT=C-hybrid-on; fi
        if [[ ${DS1214_FACTOR_CARRY:-0} == 1 ]]; then
            export DS1214_SPEC_UBATCH=4096 DS1214_SPEC_LOOKAHEAD=1
            export INFERSSD_CARRY_PER_LAYER=$((16 * ${arm:2:1}))
            echo "factorial order shared,tail,carry arm=$arm"
        else
            export DS1214_SPEC_LOOKAHEAD=${arm:2:1}
            unset INFERSSD_CARRY_PER_LAYER
            echo "factorial order shared,tail,lookahead arm=$arm"
        fi
        bash run-controls.sh lookup 8192 plain
    )
done
