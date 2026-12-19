#!/usr/bin/env bash
# 顶层脚本已记录服务器及主库。补齐影响预填、缓存、草稿和断点状态的实验源码。
set -euo pipefail
tree=${1:?source root}
out=${2:?hash file}
logs=$(cd "$(dirname "$0")" && pwd)
files=(
 "$tree"/engine/src/{ssd/decode-hints.h,llama-ext.h,llama-context.cpp,llama-context.h,llama-graph.cpp,llama-graph.h,llama-model.cpp,llama-model.h,llama-mmap.cpp,llama-mmap.h,llama-dsv41-pair.inc,llama-kv-cache-dsv4.cpp,models/{deepseek41.cpp,deepseek41-engram.h,dsv41-tail-plan.h,dsv41-query-view.h,dsv41-sparse-rows.h},ssd/{cpu-runtime.h,prefill-groups.h}}
 "$tree"/engine/ggml/src/ggml-cpu/ssd/{cpu-sink.cpp,cpu-prefill.cpp,cpu-sink-vram.inc}
 "$tree"/engine/ggml/src/ggml-cpu/{ops.cpp,ggml-cpu.c} "$tree"/engine/src/models/deepseek41-candidate.h
 "$tree"/engine/ggml/src/ggml-cuda/{lightning-indexer.cu,lightning-indexer-select.cu}
 "$tree"/engine/ggml/src/ggml-ssd/{host/expert-cache.h,host/io-window.h,place/{runtime-policy.h,group-columns.h}}
 "$tree"/engine/ggml/src/ggml-cuda/ssd/{group-compute-adapter.cu,vram-tier.cpp,vram-compute-api.h}
 "$tree"/engine/common/{dsv41-batch-policy.h,speculative.cpp,speculative.h,speculative-cost.h,speculative-suffix.h}
 "$tree"/build-linux-cuda/bin/libllama-common.so
 "$logs"/{run-study.sh,run-matched.sh,run-combined.sh,run-projection.sh,run-controls.sh,run-long-1214.sh,run-window-ab.sh,run-pair-ab.sh,run-dialogue.py,run_retrieval.py,real_cases.py,grade_function.py,hash-extension.sh}
)
pending=()
for file in "${files[@]}"; do
    if [[ -f $file ]] && ! grep -Fq -- "  $file" "$out"; then pending+=("$file"); fi
done
if (( ${#pending[@]} )); then sha256sum -- "${pending[@]}" >> "$out"; fi
