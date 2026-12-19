#!/usr/bin/env bash
# 在 WSL Arch 的独立工作目录内构建，不改动仓库中的引擎源码。
set -euo pipefail
umask 077
release=$(cd "$(dirname "$0")" && pwd)
lab=$(cd "${DS1214_LAB:-$HOME/ds1214-v28}" && pwd)
name=${DS1214_BUILD_NAME:-ds1214}
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "构建目录名无效" >&2; exit 2; }
tree="$lab/$name"
for needed in toolroot/usr/bin/cmake toolroot/usr/bin/ninja cuda-12.9.1/bin/nvcc gcc14-host; do
    [[ -x "$lab/$needed" ]] || { echo "缺少 $lab/$needed，请查阅构建环境说明" >&2; exit 2; }
done
exec 9>"$lab/d02-cuda-factorial.lock"
flock -w "${DS1214_LOCK_WAIT:-1}" -E 73 9
if pgrep -x inferssd-server >/dev/null; then echo "请先停止占用设备的服务" >&2; exit 2; fi
(cd "$release" && sha256sum -c --strict source-package.sha256)
if [[ ! -e $tree ]]; then
    mkdir "$tree"
    (cd "$release/ds1214" && sha256sum -c --quiet --strict "$release/source.sha256")
    cp -a "$release/ds1214/." "$tree/"
fi
cd "$tree"
# 已有源码不覆盖，文件不一致时通过 DS1214_BUILD_NAME 指定另一个目录。
sha256sum -c --quiet --strict "$release/source.sha256"
export PATH="$lab/toolroot/usr/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin"
export LD_LIBRARY_PATH="$lab/toolroot/usr/lib:$lab/cuda-12.9.1/lib:/usr/lib/wsl/lib"
configure=(cmake --preset linux-cuda
    -DCMAKE_CUDA_ARCHITECTURES=89-real
    -DCMAKE_CUDA_COMPILER:STRING="$lab/cuda-12.9.1/bin/nvcc"
    -DCMAKE_CUDA_HOST_COMPILER="$lab/gcc14-host"
    -DCUDAToolkit_ROOT="$lab/cuda-12.9.1"
    -DCUDA_cuda_driver_LIBRARY=/usr/lib/wsl/lib/libcuda.so
    -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
    -DCMAKE_CUDA_FLAGS="-L$lab/cuda-12.9.1/lib -Xlinker=-rpath-link=$lab/glibc236-sysroot/lib/x86_64-linux-gnu"
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF -DGGML_CUDA_NCCL=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON)
build=build-linux-cuda
if [[ ! -e "$build/build.ninja" || ${DS1214_RECONFIGURE:-0} == 1 ]]; then
    "${configure[@]}"
    # GCC 14 的隐式搜索路径含 Debian 链接脚本，只让 CUDA 搜索目录进入 Arch 的最终链接。
    python3 -B - "$lab" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]) / 'cuda-12.9.1'
paths = ';'.join(str(root / sub) for sub in ('lib','lib64/stubs','lib64'))
files = list(Path('build-linux-cuda/CMakeFiles').glob('*/CMakeCUDACompiler.cmake'))
assert len(files) == 1
p = files[0]
lines = p.read_text().splitlines(keepends=True)
matches = [i for i, s in enumerate(lines) if s.startswith('set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES ')]
assert len(matches) == 1
lines[matches[0]] = f'set(CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES "{paths}")\n'
p.write_text(''.join(lines))
PY
    "${configure[@]}"
fi
cmake --build "$build" -j "${DS1214_JOBS:-10}" --target inferssd-server \
    test-dsv41-tail-plan test-dsv41-query-view test-dsv41-delta test-dsv41-candidate \
    test-ssd-cpu-prefill-graph test-ssd-cpu-prefill test-ssd-prefill-cost test-ssd-runtime-policy \
    test-spec-adapt test-speculative-suffix test-ssd-precompute-memory test-ssd-host-prefault test-ssd-host-arbiter \
    test-ssd-cache-lease test-ssd-iq1s-gemm test-ssd-vram-group test-ssd-cpu-api test-ssd-cpu-sink
ctest --test-dir "$build" --output-on-failure --no-tests=error \
    -R '^(test-dsv41-(tail-plan|query-view|candidate)|dsv41_delta(_disabled)?|ssd_cpu_prefill(_graph)?|ssd_prefill_cost|ssd_runtime_policy|test-spec-adapt|speculative_suffix|ssd_precompute_memory|ssd_host_prefault|ssd_host_arbiter|test-ssd-cache-lease|ssd_cpu_api|ssd_cpu_sink|ssd_rows_boundary|ssd_cpu_sink_rows(_d1)?|ssd_cpu_sink_prefetch|ssd_cpu_sink_schedule_invalid|ssd_cpu_sink_threadpool(_poll)?|ssd_cpu_sink_swiglu(_q2)?(_ordinary)?|dsv41_q2_cpu_sink_decode|dsv41_mixed_iq_cpu_sink_decode)$'
INFERSSD_LAZY_QUANT=1 INFERSSD_PAIR_PACK=1 INFERSSD_IQ1S_MULTI=1 \
    ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^(ssd_cpu_prefill|ssd_cpu_prefill_graph|ssd_runtime_policy)$'
INFERSSD_LAST_COLD=1 INFERSSD_ADAPT_READERS=1 \
    ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^(ssd_rows_boundary|ssd_cpu_sink_prefetch|ssd_cpu_sink_rows(_d1)?|ssd_runtime_policy)$'
python3 -B "$release/bench/verify-cost-dp.py" "$tree" --out "$build/verify-dp-$(date -u +%Y%m%dT%H%M%S%NZ).json"
sha256sum "$build"/bin/{inferssd-server,libllama.so,libllama-common.so,libggml-cpu.so,libggml-cuda.so}
echo "构建与定向回归完成 $tree"
