# 36 · Prefill 源码研发与实测门槛

本章承接[算法验证清单](35-算法实机验证清单.md)的 P01 和 P02。固定 InferSSD `7da63328aa6d46462cc29ca2a6101402dca167dc` 的两项并行源码审查已回收。本章记录先进入实验的改动与已验证的机会估计，后续补丁、测试、构建和实机 A/B 分段追加。

## P01：固定注意力微批，扩大同层专家复用

记 U 为注意力微批，B 为单次专家执行行数，G 为同一批专家权重可复用的行跨度。当前 B=U，原生 CUDA/RAM 缓存可跨批复用一部分专家，G 并无保证。在 384 GPU 专家槽且宿主专家缓存未启用的三条真实运行轨上，配对 `ssd.place.layer` 和 `ssd.prefill.layer` 相邻事件，使用权重 facts 计量剩余冷缺失。对每层每组，`可去重逻辑字节 = (Σ|冷缺失集合|−|冷缺失并集|)×每专家逻辑字节`。排除启动探测，在原生缓存判定后计算；由冷缺失重建的逻辑流量与日志实际读取量之比均约 99.84%。

| 任务，U=512 | 实读 GB | 两微批组：可去重 GB（实读比例） | 四微批组：可去重 GB（实读比例） | 两 / 四微批组最大单层冷并集 |
|---|---:|---:|---:|---:|
| 4K 续写 | 356.401 | 149.177（41.86%） | 236.239（66.28%） | 2.26 / 2.43 GiB |
| 8K 续写 | 698.831 | 299.905（42.92%） | 473.021（67.69%） | 2.18 / 2.38 GiB |
| 8K 位置回收 | 620.188 | 247.463（39.90%） | 402.334（64.87%） | 1.97 / 2.14 GiB |

结果是同路由、同原生冷热标签下对分组去重的理想字节机会；真实调度的额外驻留、预取、传输、归并和时钟开销另计。只按原顺序给所有 40 层保留权重，与逐层只保留当前层的容量成本不同。运行的 `ssd.place.layer` 只有压缩后的逐层专家并集，没有逐行实际 rank 和权重。按实机日志复算：

```bash
cd /workspace/research/benchmarks/wsl-baseline
python -B replay-prefill-union.py cpu-facts-20261215T132634Z.json \
  cuda-prefill4096-20261215T145805Z-DgCc9o/telemetry.jsonl \
  cuda-prefill8192-20261215T151358Z-dkagEv/telemetry.jsonl \
  cuda-retrieval8192-20261215T152337Z-SWK4bf/telemetry.jsonl
```

**实现分段。** 第一段从 `engine/src/ssd/cpu-runtime.h:770–838` 的现有 sink ABI 记录默认关闭、有限条数的逐行 `ids[K,T]` 与 `weights[1,K,T]`，带层、实际 U 和绝对位置，沿用 `cpu-sink.cpp:3475–3509` 的 drain 后汇总。当前日志足够证明字节机会；新增事件的用途是验证重排的精确路由和归约。第二段在 `deepseek41.cpp:1371–1495` 的 FFN 路由前后拆固定 U 的图；共用原 `cpu-prefill.cpp:340–416,723–839` 倒排分组，不另建专家执行器。等 U 验证后，先做同一层两份 512 行切片的权重复用，保留原始分派和归约；再独立测 B=1024。超出原生服务实际 admission 的样本用直接引擎夹具。切片保存绝对位置、四路 HC 状态、真实路由 rank、权重与 `pre_mix`。跨图拥有缓冲和 cache lease，复用的原始 KV 环槽在最后一个读者释放前不能覆盖，失败后使用能够恢复数据的 checkpoint 或重放。同精度比较先沿用原 CPU/GPU 分工与各自归约，浮点例 `[1e20,-1e20,1]` 在全 rank 和 GPU 优先相加时可不同。

## P02：全宽拆分共享历史发布，再验证裁剪

首个机械补丁保持张量形状、原始顺序和 `full_norm == query_norm`，只从 `engine/src/models/deepseek41.cpp:1119–1217` 拆 private `publish_owned_history_v41`，为全行的 owner 压缩 K、索引 K 与 compressor persist 建立显式接口。`build_attention_v41` 在原调用点按原顺序展开放置；显式图根和发布时序与原图逐一对照。query、raw K/SWA、top-k、HC、FFN 与末层输出选择保持原计算。该步骤的产出是可核查的写读边界和等价基线。

后续验证层 20 的全行共享历史和 index K，资格锁定 1214 的 owner 图、单流连续文本、绝对位置、128 SWA、末位输出和已声明状态观察集合。按最新[闭包推导](26-流式推理的约束与新算法.md)，终位单输出需 2541 行；若同时保留各层最后 134 个 raw 槽需至少 2547 行，可用 2560 矩形作比较。读到的压缩余组、raw slot、未来行屏蔽、top-k 继承、HC 以及 append logits 分开核对。先用完全独立的行域规划器和小 DAG 比对，再接入请求级图。当前原生 DSV4.1 的 metadata undo 不恢复张量内容；真实回退靠有效 checkpoint 或重放。源代码已有共享 KV 和候选块路径，未提供精确 query 裁剪开关。

## 接入顺序与资源协调

P01 的观测补丁与 P02 的全宽机械拆分可用各自独立源码副本开展。先跑模型无关测试和图等价，再串行占用 GPU/SSD 做配对。以 2K/8K 位置回收和 4K/8K 续写的实测轨为基本质量/吞吐用例，随后增加 16K 至 128K 档。归档 SHA、编译产物、失败路径和精度门；P01/P02 单独通过之后再做 2×2 联合消融。

## 初版追加复算：4 KiB 页精度与优先级修订

复算程序（本地记录 `benchmarks/wsl-baseline/replay-prefill-decode-4k-pages.py`）读取归档的 `data/u1.json` 至 `u5.json`。对每个真实缺失专家的 gate/up/down 切片，按所在文件绝对偏移分别向下取整起点、向上取整终点至 4 KiB。两份 8K 的 **1280 条正式 PP 层记录以及 3120 条生成层记录逐条匹配** `read_bytes`。排除探测；保持原生 GPU 命中不变，按层和组做缺失并集。

| 复用跨度 | 续写原路线 GB | 检索原路线 GB | 续写尾段组合 GB | 检索尾段组合 GB |
|---:|---:|---:|---:|---:|
| 512（原路线实测） | 698.83 | 620.19 | 397.71 | 376.46 |
| 1024 | 398.44 | 372.32 | 235.41 | 236.46 |
| 2048 | 225.05 | 217.20 | 143.68 | 148.26 |
| 4096 | 127.77 | 126.55 | 82.64 | 87.16 |
| 8192 | 74.39 | 73.14 | 63.31 | 63.98 |

最大单层并集：8K 续写全宽分组为 2.706 GiB。尾段列的假设是层 0–19 全输入，层 20–39 仅保留最后五次 512 行的既有专家轨迹，后半以 2560 尾段的起始位置重新分组。若按全输入坐标切 2048 组，续写/检索得 144.00/145.54 GB；分组原点本身影响结果。63.31 GB 相对 698.83 GB 下降约 90.94%。该数字还依赖精确闭包、原始路由和原有 GPU 冷热标签能否同时兑现，未计激活、共享状态与额外搬运。累计专家等待/计算独立复核为续写 98.522/132.680 秒、检索 87.360/119.377 秒；这是逐层观测之和，可用于选优化方向，端到端收益使用请求计时与关键路径定价。

**D02 复核。** 固定现有 GPU 命中，在每层对同一生成前向的 GPU miss 先集中查询、再按 `selected_experts` 顺序更新 LRU；容量按各层页对齐后最大单槽求和。31/47 个生成前向，冷启动，无推测预读。

| RAM 槽 / 层 | 容量约 GiB | 续写读盘减幅 | 检索读盘减幅 |
|---:|---:|---:|---:|
| 6 | 1.68 | 13.08% | 17.94% |
| 12 | 3.36 | 20.21% | 26.76% |
| 20 | 5.60 | 26.85% | 38.65% |
| 28 | 7.84 | 30.79% | 50.22% |

最大档续写/检索每生成前向从 1.139/1.021 GB 降到 0.789/0.508 GB。相对于初版的 30.71%/50.63%，差约 +0.08/−0.41 个百分点；四档最大差 0.47 个百分点，仍需她使用的同批访问次序/入缓存规则才可精确归因。正式比较先冻结驱逐规则，再用留出提示和至少每任务数百个生成前向；首次做等显存预算的 GPU-only → GPU+RAM，验证原生实际准入字节、缓存命中、等待、吞吐和内存峰值。保留有限 cgroup 与有效预算门，单独查清 WSL 的可用方案。

复现（不需读量化权重内容）：

```bash
root=/workspace/research
cd "$root/benchmarks/wsl-baseline"
python -B replay-prefill-decode-4k-pages.py "$root" \
  cuda-prefill8192-20261215T151358Z-dkagEv/telemetry.jsonl \
  cuda-retrieval8192-20261215T152337Z-SWK4bf/telemetry.jsonl
```

完整重放 JSON（本地记录 `benchmarks/wsl-baseline/8k-prefill-decode-page-replay.json`）。

## 首批工程工件状态

同一已核 SHA-256 的归档展开到 Arch 的 `~/ds1214-lab/p01-route-audit` 与 `~/ds1214-lab/p02-owner-split` 两个独立副本。原始 CPU 版 `test-llama-archs` 和 `test-dsv41-candidate` 2/2 通过（本地记录 `benchmarks/wsl-baseline/p02-original-tests-20261215T153114Z.log`），P02 可以开始全宽拆分。P01 的 `engine/src/ssd/route-observation.h` 独立组件已实现：有界负载、按行保留专家 ID 原序，权重按原 F32 位模式输出。父代理复验了独立 C++17 编译、ASan/UBSan 模型无关单测和 `cpu-runtime.h` 与基线逐字节一致。下一步接引擎的观测事件和绝对位置合同，并作为性能比较单独开关；上述组件状态不等同于运行时已接入。

### P02-0 · 全宽 owner 写入拆分

可应用补丁（本地记录 `benchmarks/wsl-baseline/p02-owner-split.patch`），SHA-256 `d5e683439ec87a71456933748f80f54c9d307ace1d5d3154f95ccb9e6578c037`。在 `/home/user/ds1214-lab/p02-owner-split` 中改 `engine/src/models/deepseek41.cpp` 和 `models.h`：`publish_owned_history_v41` 接收全行 `full_norm`，负责压缩 K、索引 K 和压缩配对余项，沿原图的 guard 和展开位置进入；调用点用同一个 attention norm 作为全行与 query 输入，并校验身份。静态核对移入函数体除缩进及参数名外逐字一致；把调用展开后，整个 `deepseek41.cpp` 还原成原版逐字节内容。`git apply --check` 对固定归档原树通过。

CPU 候选构建与测试日志（本地记录 `benchmarks/wsl-baseline/p02-owner-split-tests-20261215T153843Z.log`）：与原版相同的 4 项测试全部通过（`test-llama-archs`、`test-kv-cache-grow-deepseek41`、`test-dsv41-engram-layouts`、`test-dsv41-candidate`）。复现用 Arch 隔离 CMake 工具链，候选目录内：

```bash
export PATH="$HOME/ds1214-lab/toolroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/ds1214-lab/toolroot/usr/lib" LC_ALL=C
cmake --preset linux-cpu -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build-linux-cpu --target test-dsv41-candidate test-llama-archs --parallel 4
ctest --test-dir build-linux-cpu -R '^(test-dsv41-candidate|test-llama-archs|test-kv-cache-grow-deepseek41|test-dsv41-engram-layouts)$' --output-on-failure --no-tests=error
```

这一轮只验证全宽代码拆分与原生 CPU 夹具。下一道验收是原版/候选以相同输入比较输出 logits、全状态和后续追加；真实权重的 A/B 与尾段裁剪仍待实测。

### P02-0 · 两个 CPU 库的位级对照

对照夹具（本地记录 `benchmarks/wsl-baseline/p02-owner-parity.cpp`）复用固定快照的 `test-llama-archs.cpp` 内存 GGUF 夹具；小型 DeepSeek 4.1 包含 C2/C1 压缩、共享历史、索引和 Engram。种子 42、单 CPU 线程，固定 `-b` 等效配置 96、上下文 512，两档 `(微批, 已输入位置数)` 为 `(31,135)` 和 `(64,258)`。各档导出末位全词表 logits、完整序列 checkpoint、同一 token 在原上下文追加和在新上下文恢复 checkpoint 后追加的 logits 及追加后状态；共 12 个二进制记录。

`bash /workspace/research/benchmarks/wsl-baseline/run-p02-owner-parity.sh` 串行运行原版→候选→原版。校验归档的 `ldd` 确认每组五个 llama/ggml 库均来自所选构建。三份输出逐字节一致，均为 1,595,920 B，SHA-256 `ce9ccc1338d5f0f7de175febbcf93bbf7eab79e34bd4c4f3b143c5b6d4a21ead`；每组两档中，直接追加和恢复后追加的 logits 与状态也各自逐字节相同。原版数据（本地记录 `benchmarks/wsl-baseline/p02-owner-parity-20261215T154237Z-sTmZmi/base.bin`） / 候选数据（本地记录 `benchmarks/wsl-baseline/p02-owner-parity-20261215T154237Z-sTmZmi/candidate.bin`） / 候选动态库绑定（本地记录 `benchmarks/wsl-baseline/p02-owner-parity-20261215T154237Z-sTmZmi/candidate.ldd`）。首次手工链接漏写库名首个 `l`，已改用具 SONAME 的共享库完整路径，重跑成功。下一步在真实 1214 权重上用短提示、相同 CPU 放置确认全宽候选，再继续依赖裁剪和更长上下文。

### P02-0 · 五片真实权重全宽 A/B

复现启动脚本（本地记录 `benchmarks/wsl-baseline/run-p02-real-cpu.sh`）共用原始 `inferssd-server` 及所有基线依赖，通过单一 SONAME 链接只替换 `libllama.so.0`。每次启动都以 `ldd -r` 验证绑定，归档 加载与构建证据（本地记录 `benchmarks/wsl-baseline/p02-real-cpu-20261215T154428Z-EKzyYo/build.sha256`）。WSL 上 8 CPU 线程、`-c 2048 -b 128 -ub 128`、无专家缓存及预读，使用相同 17→64 Greedy 请求（SHA-256 `79eab0155e659177c10ee471c01d570c8528f73e7980dab37d46e6ba568318df`），两端口依次串行。

| 配置 | PP tok/s | TG tok/s | 请求墙钟 | 生成专家读量 | 每步等盘中位数 | 峰 RSS |
|---|---:|---:|---:|---:|---:|---:|
| 原版（本地记录 `benchmarks/wsl-baseline/cpu-decode64-20261215T154428Z-fVSGSG/completion.json`） | 3.064 | 1.209 | 58.489 s | 113.616 GB | 466.565 ms | 6.354 GiB |
| P02 全宽（本地记录 `benchmarks/wsl-baseline/cpu-decode64-20261215T154531Z-QWMfHI/completion.json`） | 3.046 | 1.236 | 57.385 s | 113.616 GB | 469.848 ms | 6.354 GiB |

两组实际评价 17、零缓存提示、生成 64、相同停止原因。64 个输出 ID、文本以及 63×40 条逐位置逐层的有序 Top-6、请求数和字节逐项相同；生成共 113,615,847,424 B。无换页、进程已退出。墙钟是单次配对观察，归因考察采用逐层工作量；尾部裁剪要另起对照。下一批优先 P01 接入有界逐行观测；P02 开始隔离的闭包执行试验，先验证可恢复状态和绝对位置再跑较长提示。

### P01-0 · 有界路由观测接入 CPU sink

补丁（本地记录 `benchmarks/wsl-baseline/p01-route-audit.patch`） SHA-256 `305f686a7a226e91df85834f2055fb64604715242bbdf27741775b00aa9a30be`，对原树 `git apply --check` 通过。构建日志（本地记录 `benchmarks/wsl-baseline/p01-route-audit-build-20261215T154959Z.log`）：隔离副本 `p01-route-audit` 原生 CPU 服务端和 `test-ssd-route-observation` 编译成功，CTest `ssd_route_observation` 通过；候选服务端 SHA-256 `e8a736332682132a770d953e4c142714f3a129628e33c1a2f36cc3fcb912b3e1`。原版解析器拒绝 `routes`；新解析器验证默认关闭、开启、`profile,routes` 和拒绝未知通道。测试启动器只接受已知基线和 CPU 候选。

`INFERSSD_DEBUG=routes` + `--ssd-telemetry FILE` 在已有 `ssd.prefill.layer` 之后记录 `ssd.prefill.routes`，仅多行成功的 SSD CPU sink，含实际行数、物理层、最多 K 项每行的原序专家 ID 及原始 F32 uint32 权重。预算是 128 KiB/事件、32 MiB/执行器生命周期（负载，JSONL 外层另计）；抵达保守预算上限或负载分配不足时停采并写原因。当前事件通过有序层日志关联同一已知单请求的微批，绝对位置标签仍要独立接入。真实 512→32 CPU 配对，`DS1214_BENCH_VARIANT=p01-route-audit`、逻辑/微批固定 128、端口 18102/18103，依次 `INFERSSD_DEBUG=` 和 `INFERSSD_DEBUG=routes`。

开关对照目录（本地记录 `benchmarks/wsl-baseline/p01-route-ab-20261215T155348Z-uYFiXS/off.stdout`） / 开启档（本地记录 `benchmarks/wsl-baseline/p01-route-ab-20261215T155348Z-uYFiXS/on.stdout`）。用复核脚本（本地记录 `benchmarks/wsl-baseline/verify-p01-route-ab.py`）读取配对目录：两次请求和设置逐字节相同，均走 4 个 128 行微批，按 `n_predict=32` 生成 32 个相同的输出 ID。关闭档事件 0；开启档为 160 个逐层事件、20,480 行、122,880 项有序专家与 F32 权重。每行六位专家唯一合法、权重为正且加总为模型配置的 1.5（浮点容差 1e−5），每层 ID 并集匹配底层读取事件。生成 1,240 条完整有序 Top-6 及读盘计数逐项相同。正式 PP/TG 专家读取两档均为 135.280/55.907 GB，峰 RSS 约 6.451 GiB，进程无换页。关闭/开启 PP 6.370/6.391 tok/s、TG 1.214/1.215 tok/s、请求墙钟 106.737/106.450 s；一组正序同机对照。下一步将观测用于等宽切分；给跨微批消费明确绑定序列、绝对位置、微批与缓存世代。

### P01-1 · 多行路由的绝对位置绑定

累积补丁（本地记录 `benchmarks/wsl-baseline/p01-route-location.patch`） `07e2c471e2a575adb1cd21db512436ddcc5c73f492b8d1752a0c0ca8ad12ab4d`，对原始归档 `git apply --check` 通过。构建／CTest（本地记录 `benchmarks/wsl-baseline/p01-route-location-build-20261215T160125Z.log`） 与 ASan/UBSan 单测通过（间断位置、混合序列、不同调用宽度拒绝）。服务端哈希仍 `e8a73633…`，实际加载候选 `libllama.so.0` 哈希 `6bf17737c7cb0026a32028b2009e9df67035bd7aa982a95e14777697d86cd6e3`。仅在开启观测时同步前一提交并给本次 sink 描述符写入 batch、sequence、首个绝对位置及 KV 布局世代；该世代不是内容版本。记录限单序列连续文本，非适用输入不采。

实机日志（本地记录 `benchmarks/wsl-baseline/cpu-prefill512-20261215T160156Z-ueyD4l/telemetry.jsonl`）：同原 512→32 请求（128 微批），四组 batch ID 1–4、首位置 0/128/256/384、序列 0、KV 布局世代 3，每组 40 层。122,880 项有序专家和 FP32 权重位模式与加标签前逐项相同；32 输出 ID、1240 条生成路由及读计数也相同。请求约 104.16 s、无换页、服务已退出。下一步把该对照用于 P01 等宽切分；跨批共享另加可恢复状态、缓存拥有者与内容版本检查。

### P01-2 · 等宽路由构图拆分

等宽补丁（本地记录 `benchmarks/wsl-baseline/p01-route-builder-split.patch`） `e27005bf12440f60f9e4c1b0f5cff05bec72cfe2f61d60847b7181506cc91e78`。基于 `p01-route-location.patch` 后叠加；只改 `engine/src/llama-graph.cpp`、`llama-graph.h`。`build_moe_routes` 返回有序 `ids` 和最终 `weights`，保留路由计算原文；原调用者同一路径展开权重图、交给既有 SSD sink 或常驻专家图。反向展开静态复原原文件。这个切分提供下一阶段的路由/执行接口，尚无跨批执行。

CPU 构建/CTest（本地记录 `benchmarks/wsl-baseline/p01-route-split-build-20261215T160554Z.log`）：`ssd_route_observation`、`ssd_cpu_prefill_graph`、`test-dsv41-candidate` 3/3 通过；`libllama.so.0` SHA-256 `2c8a157f6c3366587cd36563c45684114fd9f6dd4f377a20a6f24bbe263ef943`。真实 512→32 对照：切分前（本地记录 `benchmarks/wsl-baseline/cpu-prefill512-20261215T160156Z-ueyD4l/telemetry.jsonl`） / 切分后（本地记录 `benchmarks/wsl-baseline/cpu-prefill512-20261215T160655Z-efVnEt/telemetry.jsonl`），同请求、SSD 设置、128 微批、仅端口和文件路径不同。160 条带绝对位置事件、122,880 项专家 ID/权重位模式逐项相同，32 输出 ID、1240 条生成 Top-6 及请求数/字节相同；正式 PP/TG 专家读取 135.28005/55.90661 GB。候选 TTFT 78.471 s、墙钟 105.803 s、无换页，服务已退出。下一段优先验证两微批的专家输入/输出所有权、原切片消费顺序和单层负载驻留，不改变真实路由与数值归并。

### P01-3 · 双微批单层权重并集

夹具补丁（本地记录 `benchmarks/wsl-baseline/p01-two-microbatch-fixture.patch`） `c8f18287c9688c1a30c34d8c31e651881625da7bdf5359de1e883e0100a4e66e`，对固定原树 apply check 通过。扩充 `test-ssd-cpu-prefill.cpp` 的本地生成小权重，两个调用分别 16/11 行、每行 Top-6；相同数据改为一次调用已有的 `ssd_cpu_prefill_run`，比较全部 F32 输出位、真实读取数和字节，同时检查完成队列、未完成请求和缓存状态。无 GPU、无跨请求保留。

| 两微批重叠专家 | 读取次数，分开 → 合并 | 读取字节，分开 → 合并 | 输出 |
|---:|---:|---:|---|
| 6 | 36 → 18 | 1,032,192 → 516,096 | 逐位一致 |
| 3 | 36 → 27 | 1,032,192 → 774,144 | 逐位一致 |
| 0 | 36 → 36 | 1,032,192 → 1,032,192 | 逐位一致 |

同机 Arch 实测日志（本地记录 `benchmarks/wsl-baseline/p01-two-microbatch-20261215T161035Z.log`）：`ssd_cpu_prefill` 与 `ssd_cpu_prefill_registered` 2/2 通过，两个传输档均获同样结论。合并执行可复用现有引擎单层专家并集，实际整模型仍需要改变相邻微批的逐层推进与输入/输出生命周期。下一段优先设计可逐段回退的 FFN 输入／输出展平状态契约；并行可先用地址映射和有界热缓存策略处理长文 I/O 成本。


### P02-1 · 冷提示尾部行域规划器

独立补丁（本地记录 `benchmarks/wsl-baseline/p02-tail-plan.patch`） SHA-256 `7c46d4eb91e94a66fb3c047d0e1ffbad4f2d93a0c2f909d605c80b5566d170b5`，与全宽 owner 拆分同时通过固定原树的 `git apply --check`。`engine/src/models/dsv41-tail-plan.h` 为单序列、冷启动、需要连续末尾 logits 的假设计算后半各层完整输出、原始 KV 投影及共享 owner 的半开行区间。完整输出的起点向左扩展 `SWA−1`，与承诺保留的原始槽范围取并，再作为前一层完整输出域；所有区间收束到同一序列尾端。共享 owner 仍输出全长行域。当前调用方限夹具，现有真实执行图还未消费区间；前缀命中、多序列、非尾段查询等应各自定义并验证观察合同。

在 16K/20 层/SWA=128 的夹具里，终位输出的首次原始投影域从 `N−2541` 开始；若保留末 133/134 个 raw 行，则从 `N−2546`／`N−2547` 开始。末 134 raw 行档合计 24,264 完整行、26,810 raw 行。对照实现逐点遍历小型因果依赖图，覆盖 158,466 个组合；还验证空形状、越界输出、长度小于保留量和 UINT32 边界。 RED（本地记录 `benchmarks/wsl-baseline/p02-tail-plan-red-20261215T170937Z.log`） 为规划接口尚不存在。最终验证（本地记录 `benchmarks/wsl-baseline/p02-tail-plan-verified-20261215T170955Z.log`） 为原生 4/4（尾段计划、候选路径、DeepSeek4.1 KV grow、Engram layout）及独立 ASan/UBSan 成功。

下一步利用这个行域在可控小图中将 owner 全长写入与查询行取数分开，保持每条绝对位置的可见压缩视图、index top-k、raw ring 及状态恢复，与全图比末位 logits 和后续追加。行域规划通过是性能实验的前置。


### P02-2 · 尾部裁剪与追加的小图对照

累计夹具补丁（本地记录 `benchmarks/wsl-baseline/p02-tail-plan-fixture.patch`） SHA-256 `6794cc2d66a801e2a6da7fdda74e15b6ccda68ec1266089ea429f173eed7fb5c`，叠加 `p02-owner-split.patch` 在固定归档的 `git apply --check` 通过；替代上一阶段的 `p02-tail-plan.patch`，二者不同时使用。小图使用确定性的整数状态、全长 owner 历史、按绝对位置可见的历史候选选择、逐层原始滑窗，以及可恢复的原始 KV 后缀。裁剪按 P02-1 行域决定真实执行的输出和投影位置，参考全宽图不使用该规划器。

原生测试比较 189 档形状与回退组合（长度 1–129，深度 1/3/5，窗宽 1/2/7，回退 0–3），各档核对末位输出和可恢复状态，再追加 3 步，合计 567 步逐项对照全图重算输出和提交状态。两项反例分别让最早 raw 投影少一行、错误把共享 owner 也裁成尾部；均在真实读取缺失前驱时被检测。 四项 CTest 与独立 ASan/UBSan（本地记录 `benchmarks/wsl-baseline/p02-tail-restore-20261215T171217Z.log`）通过。

执行夹具用标量对齐位置、滑窗和 owner 契约；真实 DeepSeek4.1 的多头投影、压缩区块/余项、Engram、GPU/CPU 浮点与 KV 环还需独立验证。下一步在真实架构的全宽形状下把 owner 写入与 query 可见域显式传递，先用全宽候选和原图对照，再缩小查询位置。


### P02-3 · 真实图全宽查询侧接口

`compressed_query_view` 将因果掩码与可见计数交给 indexer、共享 top-k 形状校验和 compressed KV 读取。owner 写入仍用原始压缩计划和完整归一化输入，两侧全宽形状保持相同，分离了日后裁剪的接口。累计真实图补丁（本地记录 `benchmarks/wsl-baseline/p02-owner-query-view.patch`） SHA-256 `a83b5f336909f9fc406ebbb6b9e2c3971739c7eafaf102511be9c5111c8cc571`，替代 `p02-owner-split.patch`、可与 `p02-tail-plan-fixture.patch` 一起使用。逆向恢复两个源文件与原 owner 拆分逐字节一致；固定原树 apply check 通过。

原生构建、测试和小架构对照（本地记录 `benchmarks/wsl-baseline/p02-query-view-20261215T171600Z.log`） 4/4；三档小架构输出、保存状态、恢复后追加的二进制记录同 SHA-256 `ce9ccc1338d5f0f7de175febbcf93bbf7eab79e34bd4c4f3b143c5b6d4a21ead`。复用原服务进程只换 `libllama.so.0` 的五片 1214 CPU 17→64 配对：启动日志（本地记录 `benchmarks/wsl-baseline/p02-query-view-real-20261215T171742Z.log`） / 验收 JSON（本地记录 `benchmarks/wsl-baseline/p02-real-cpu-20261215T171742Z-kcB2lN/verified.json`） / 脚本（本地记录 `benchmarks/wsl-baseline/verify-p02-real-parity.py`）。64 输出 ID、正式 Prefill 40 层及 Decode 2520 层路由、读取请求与字节逐项相同；PP/TG 专家读均为 15.255/113.616 GB。原/候选墙钟 58.068/58.222 s，峰 RSS 约 6.353 GiB，无换页，服务已退出。日志的 80 个单行启动探测在正式 Prefill 前排除。

下一段为真正不同查询／全长 owner 的请求验证；最小独立案例应保留原始 query 绝对位置、raw cache 和 C1/C2 读写，先证实安全再加入 P01 逐层推进。


### P01-4 · 下一处真实执行切口：最后路由层的一次交接

独立源码复核选择**最后路由层、一个实际 U、一个在途续段**作为下一项实装。`p01-route-audit/engine/src/models/deepseek41.cpp:1423–1488` 中，在最后一层 FFN 路由之后、专家执行之前交接。前段产出需要拥有的归一化输入、六个有序专家 ID 与 F32 权重、HC 的 `residual/post/comb/pre_mix`、绝对行与输出映射；后段调用原专家执行、共享专家相加、HC post、cvec 和输出选择。这一切口避开将 Reader 顶层候选张量暴露给后续注意力层，仍可验证真实数据生命周期。前段保持完整原始/压缩 KV、索引、压缩余组与 Engram 更新顺序；后段结束前不推进可覆盖的物理状态。

交接票据按 context incarnation、forward、sequence、绝对行域、layer 和阶段匹配，一次性消费。生产 fence 之后复制拥有缓冲，状态 stamp 绑定**实际内容版本**；`kv_generation` 只适合辅助记录布局。首版单在途通过 fence 保护具体映射、槽位与专家缓冲；提交前先检查参与者和预算，可一次退回原路径。进入可写提交后，失败丢弃部分输出，按已经核验的 payload checkpoint 或重放恢复；没有可靠恢复就让序列失效。现行 SSD 图回调失败会 abort，故后提交故障注入要独立建立可回报的夹具，不能假设现有路径可捕获错误。

先用小架构的两个**依次提交**微批穿过 raw ring 回环和压缩边界，对照有序路由/权重、全 logits、状态 payload 和追加；测试票据重放、身份错配、提交前拒绝、提交后失败。该步通过后才允许两个在途切片共同使用同层冷专家读，比较完整/部分/零重叠。保持 Attention `U`；专家执行处同样保持原分派和累加，避免先拼成 `2U` 让现有 `cpu-prefill.cpp:723` 的 GPU 专家累加器按双倍行数分配。追回的真实 32K 分段读量见第 34 章：U 缩小后同层重复读取更值得优先优化。

### P03-0 · 32K 计算图工作区归因

32K 的 `server.log:331–332` 记录自动 Flash Attention 预探测中 layer 0 的分配设备与实际算子设备不同，随后整个上下文关闭 Flash Attention。`engine/src/llama-context.cpp:2499–2537` 确认这一门控。`engine/src/llama-graph.cpp:3374–3422` 的非 Flash 路径先保存全宽 F32 `kq`，再应用掩码及 softmax；每个形状约 `4×(N_raw+N_comp)×U×64` 字节，32K 的两次触限附近单个 score 张量约 1.4 GiB。softmax 能否复用具体缓冲取决于 tensor 生命周期和后端 placement，不能由两个 tensor 名直接相加。失败附近此前成功的批次分别记 `kqv-20` CUDA pool 1392/1428 MiB（`server.log:10765,16226`），与失败的 gallocr 请求分别计。`k_all` 的拼接和后端 copy 会增加流量，但单个 F16 历史拼接量约 11–15 MiB，只有历史长度因子。

**复现实验顺序：**先用同 U、同历史、同混合放置、同 dense mask 和现有 `k_all` 做支持条件下 Flash off/on 的 reserve-only 对照，使用 `ggml_backend_sched_reserve_size()` 和 `GGML_SCHED_DEBUG=3` 观察 `kq/kq_soft_max/kqv/k_all` 及分割副本。先定位成功 off/on 各自分配到哪一后端，并比对 arena、CUDA scratch 两个数。然后单测 I32 稀疏选择，再单测免拼接访问，确保保留相同位置掩码、sinks、索引顺序和完整 MoE Top-6。Flash 与原路径的数值变化须以全词表 logits、近 tie 路由、状态与追加衡量；压缩可见行超过 16384 后的候选区域策略单独冻结。当前直接证据是自动 Flash 状态和 `kqv-20` CUDA scratch；尚未得到各张量对 arena 峰值的完整分解。


### P01-5 · 单在途交接票据与持有验证

隔离源码 `engine/src/ssd/prefill-handoff.h` 增加一个由图所有者串行调用的交接槽。票据检查 context、严格递增的 forward、内容 epoch、序列、连续位置范围和层；负值、越界、重放及跨请求标签拒绝。提交移交一份只读、可移动的消费者 lease；持有时拒绝回收和接收下一份 payload。未提交可丢弃，丢弃的 forward 不复用；提交后只有消费者放开 lease 且身份完全一致才能回收。消费者必须将 lease 持有至 Backend fence；该组件没有接管 KV payload 内容版本生成、设备同步或引擎内存预算。

可复现补丁（本地记录 `benchmarks/wsl-baseline/p01-prefill-handoff.patch`），SHA-256 `161d4eaa38afdbf9126f20da9cbb4de33943f13c5073cceb2b087b6aaa40e0c7`。在固定原文件的隔离副本上依次应用 `p01-route-location.patch`、`p01-route-builder-split.patch`、`p01-two-microbatch-fixture.patch` 和本补丁，结果与工作树中 3 个文件逐字节相同，逆向检查通过。RED（本地记录 `benchmarks/wsl-baseline/p01-handoff-red-20261215T175001Z.log`） 为接口不存在；最终日志（本地记录 `benchmarks/wsl-baseline/p01-handoff-verify-20261215T175018Z.log`） 为原生目标构建成功、CTest 2/2 与单独 ASan/UBSan 成功。下一段在最后路由层的小架构图接入拥有数据和真实 fence，再测未提交回退、状态与追加对照。


### P01-6 · 真实 GGML CPU 图之间的数据交接

新增 `engine/src/ssd/prefill-handoff-tensors.h`：依次核对导出的连续 F32/I32 张量、累计载荷字节、完成实际 producer scheduler 同步，再拷贝至带类型/四维形状的拥有缓冲。消费者为独立分配的图，写入前验证所有目的张量和签名，拒绝时此前目的保持原值。读取端要求使用真实生产者 scheduler，导出值必须生存至 copy；生产接入仍需把此契约绑定到 `llama_context` 与实际 DSV4.1 图。

CPU 图夹具与补丁（本地记录 `benchmarks/wsl-baseline/p01-prefill-handoff-graph.patch`） SHA-256 `8c1e97439c7ba045c786e326222b24a681668433b0f55b7e5aa2b446136b649d`，接在 P01-5 之后，五片在固定原文件副本中全部应用，3 个文件逐字节相同，逆向检查通过。夹具用真实 GGML CPU 分配和执行，分别测试 3、2 行的连续请求切片；销毁生产图后验证同一有序 Top-6、权重位模式和最终输出位模式；拒绝差一字节的预算、未导出张量、错误目标形状，消费者 fence 后释放。夹具模拟 FFN 边界，不使用实际模型或 SSD 权重。开始时误将 `ggml_top_k` 当作已按分数排序的 API；`ggml.h:2478–2483` 明确无此承诺，验收改为与原图的实际顺序逐项比较，再独立核对集合。

RED（本地记录 `benchmarks/wsl-baseline/p01-handoff-graph-red-20261215T175316Z.log`） / GREEN（本地记录 `benchmarks/wsl-baseline/p01-handoff-graph-green-20261215T175407Z.log`）：CTest 3/3，严格警告编译检查通过。下一步接入最后路由层的真实 DSV4.1 张量与状态恢复，用本组件检查输出、真实绝对位置和缓存状态；只在长文基线空闲时进行大构建或实机负载。


### P01-7 · 真实 DSV4.1 最后一层观察基线

`test-dsv41-handoff-boundary` 新增于架构测试。内存模型保留真实 DSV4.1/Engram/压缩图，固定六层、8 选 6、CPU 单线程，走前向 `[0,9)` 和 `[9,17)` 两个批次，观察最后层的 Top-6、归一化权重、FFN 输入、残差及两组 HC pre/post/comb。按张量实际 stride 读取 route IDs；每行六个互异 ID。原始权重事件 `ffn_moe_weights_norm` 的尺寸是 `[6,U,1,1]`，`llama-graph.cpp:2302–2315` 的后续 reshape 才是执行器使用的 `[1,6,U,1]`。初次把后者当事件形状导致的失败已保留。

打开回调和原路径的两次末位 logits 与序列状态内容相同；将观察路径的完整状态恢复到新 context 后，位置 17 的追加 logits 与状态也相同。此处确立真实架构观察可普遍复用的对照，计算图仍按原顺序执行；实际 prefix/suffix 的启动、捕获和提交归入下一段。预算口径须按实际 stride 将路由标量材料化，权重在最终 reshape 后送回执行器；两组 HC 同名事件后续用切口处的直接指针消除歧义。

补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-handoff-boundary.patch`） SHA-256 `f4f19027e4d61f67c27489dcc7bc195670e2eb89c560dfa60aebd55b1ef98f1e`，接在 P01-6 后，六片补丁在固定源副本顺序应用后两个文件逐字节匹配，逆向检查通过。首次形状失败（本地记录 `benchmarks/wsl-baseline/p01-real-boundary-20261215T175701Z.log`） / 最终实测（本地记录 `benchmarks/wsl-baseline/p01-real-boundary-20261215T175753Z.log`）：CTest 3/3，新架构夹具 1.27 s。图测试与构建均以低优先级单并发运行。


### P01-8 · DSV4.1 专家输出之后的公共 FFN 收尾

在 `engine/src/models/deepseek41.cpp` 把共享专家支路、与路由专家相加、HC residual/post/comb 合并和 cvec 收拢到 `finish_ffn`。输入集显式化为归一化输入、原残差、两组 HC 混合系数和上游路由专家输出。原构图调用顺序不变，后续分段执行将复用这个消费端计算；下一片再拆路由构图与实际专家核的 `moe_routes` 传递，保持 SSD 选择和原数值归约顺序。

可复现补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-ffn-tail.patch`），SHA-256 `0b153ce023f01ddf1f5bb8641ad28bf2bfb46186c32bf973f579e6898224f3f9`，接在 P01-7 之后，七片顺序应用并逐字节同一，逆向检查通过。用结构相同的改动前（本地记录 `benchmarks/wsl-baseline/p01-ffn-base-20261215T180016Z.log`）与改动后（本地记录 `benchmarks/wsl-baseline/p01-ffn-tail-20261215T180058Z.log`）夹具覆盖两批 Top-6 路由、logits、逐批状态和恢复后追加；原始字节的 FNV-1a 校验同为 `c6d53b3f623ee9f8`，候选 CTest 3/3。生产路径仍以完整单图执行，之后在小模型中开启真实前后两段并进行同输入结果对照。


### P01-9 · 路由结果与专家执行的独立入口

隔离树新增 `llm_graph_context::build_moe_ffn_from_routes`，直接接收已计算的 `moe_routes {ids, weights}`。通用构图入口仍先处理空行，再用原路由计算；DSV4.1 最后一层显式计算路由后把两张张量送入同一执行器。原执行主体从第一次图扩展到最终归并逐字节相同；保留专家张量匹配、激活、硬件放置与归约的既有逻辑。后续把路由结果转为独立图输入，复用 P01-6 的同步和拥有缓冲，并切换为真正分阶段计算。

补丁（本地记录 `benchmarks/wsl-baseline/p01-moe-expert-consumer.patch`） SHA-256 `b93c1ddb24273c923459e3db3007c4e85fca4740524316f020760098eccc7dc6`。在固定源副本按顺序应用八片，与隔离树中三处文件逐字节相同，逆向检查通过。配置同源的编译语法检查（本地记录 `benchmarks/wsl-baseline/p01-expert-consumer-syntax-20261215T180241Z.log`） 验证两处变更翻译单元。Ninja 依赖表有 174 个已构建 C++ 对象依赖 `llama-graph.h`；完整构建须与 64K 性能采样串行。待运行 `cmake --build build-linux-cpu --target test-llama-archs --parallel <受控并发>`、三个 P01 夹具与相应模型单测，和第 58 检查点的 `c6d53b3f623ee9f8` 真架构指纹配对。本段只有源级和语法证据。


### P03-1 · CUDA 注意力临时池的形状证据

32K 和 64K 的 `kqv-20` 高水位曲线逐点相同：U=512 的 41 个样本中，在第一个启动步之后的 39 个差分全部为每前进 512 行再增 **32 MiB**。即 `Δpool = 128 × U × ΔN` 字节，与 64 头每元素 2 字节的整张注意力平面一致。U=384 的两个后期样本分别为位置 28800/29184、1416/1428 MiB，按同一系数反推有效历史跨度为 30208/30464 行，增量 256 行，与历史形状按块取整相符。CUDA `ggml_cuda_mul_mat_batched_cublas_pool_size`（`ggml-cuda.cu:3444–3467`）估算把 `src1` 转为 `src0` 类型的缓冲，F32 score 转 F16 时给出该 128 B 系数；同函数还可能计输出临时区、批指针表，`ggml_backend_cuda_graph_reserve` 另计复用 slab。真实分派及每项加和待 reserve-only 图输出来判定。

因此 P03 的最小对照保留现行历史/K/V、mask、Top-k 与普通 CUDA 层放置：先比较密集 FA off/on 的 `kq/kq_soft_max` 图有无，以及独立的 arena 和 CUDA pool reserve；随后比较稀疏索引及免拼接。暂先判定能否消除随 `U × N` 增长的两处容量成本，再独立验证浮点路径与路由稳定性。

### P03-2 · 同形状 dense / Flash 工作区隔离测量

测量程序（本地记录 `benchmarks/wsl-baseline/p03-attn-reserve.cpp`） / 三项验收（本地记录 `benchmarks/wsl-baseline/test-p03-attn-reserve.py`） / CPU 日志（本地记录 `benchmarks/wsl-baseline/p03-reserve-small-cpu-20261215T180700Z.log`）。使用固定版本原版 GGML CPU 库，D=512、64 query heads、1 KV head、Q=F32、K/V 和 dense mask=F16、同 attention sinks。两张图的算子要求后端显式支持并记录其实际 placement。调度器 `reserve_size` 测计算区需求；可选 `--reserve-small` 实际预留小图并记录分配字节，限制 `N≤8192、U≤64` 和最多 256 MiB arena。该模式会调后端 scratch reserve；默认档与 `--reserve-small` 均只做预留。第一轮实机只使用 CPU，CUDA 夹具待 64K 后用已安装 CUDA 库、独占锁和显存检查执行。

| CPU 同形状 | 密集估算 arena | Flash 估算 arena | 密集 score |
|---|---:|---:|---:|
| 1024×16 | 9,470,208 B | 6,324,480 B | 4 MiB |
| 4096×16 | 31,588,608 B | 12,714,240 B | 16 MiB |
| 4096×32 | 50,594,048 B | 17,039,616 B | 32 MiB |
| 65536×256 | 4,563,403,008 B | 234,881,280 B | 4 GiB |

4096×32 的两边实际 arena 分配与估算逐字节相同。64K 档仅 `reserve_size`，具体数值为隔离算子图的 CPU 计算区。所有夹具 Flash 图无显式 `kq`；3/3 验收包含大小边界回退和实际分配核对。SHA-256：程序 `c1781b2401e1a47e87ec9d622a410a8faa42ca47709ef833f846bb5e6b88bb52`，测试 `56da063ddbe359395bdf6de4d1b6ec4943ddebbeb4dc1898d9d5f2518b03edd2`。

复现：对程序执行 `g++ -std=c++17 -O2 -I "$base/engine/ggml/include" -L "$base/build-linux-cpu/bin" -Wl,-rpath,"$base/build-linux-cpu/bin" p03-attn-reserve.cpp -lggml -lggml-base -o "$tmp/p03-attn-reserve"`，再执行 `python -B test-p03-attn-reserve.py "$tmp/p03-attn-reserve" -v`。CUDA 使用同源 `build-linux-cuda/bin` 链接和已固定 CUDA 运行库，先小图 `CUDA0 4096 32 --reserve-small` 核对 kernel pool，随后长形状只估算，再进入实际混合放置小模型和数值对照。

### P03-3 · Flash / dense 同掩码小图的数值对照

测量夹具继续支持已有的两种预留档，新增 `--compare-small`（最多 512 行历史、8 行查询）。用同一可复现的 Q/K/V、非连续因果可见位置、局部窗口、不同的 head sink，实际运行两张 GGML CPU 图，对照输出最大绝对差和 RMS。两个形状的全元素均为有限值。

| 历史 × 查询 | 输出元素 | 密集路径峰值幅度 | 最大绝对差 | RMS |
|---|---:|---:|---:|---:|
| 256×4 | 131,072 | 0.186569 | 0.000317827 | 0.0000395792 |
| 512×8 | 262,144 | 0.165234 | 0.000375748 | 0.0000384536 |

RED（本地记录 `benchmarks/wsl-baseline/p03-compare-small-red-20261215T180759Z.log`）；分配故障定位（本地记录 `benchmarks/wsl-baseline/p03-compare-small-backtrace-20261215T181521Z.log`） 显示 `reserve_size` 仅建立大小规划后直接做 `alloc_graph` 触及未创建的 buffer，真实执行路径需要先 `ggml_backend_sched_reserve` 再绑定输入；最终输出和 4/4 测试（本地记录 `benchmarks/wsl-baseline/p03-compare-small-cpu-20261215T181543Z.log`）。这组 CPU 小图下两路径存在非零舍入差，生产评估须观察整模型 logits、Top-6 和边界候选，而非使用本夹具的误差作部署门槛。当前源码／测试 SHA-256（取代前段的初版哈希）：`3f1d69da8a174761bc39ceed1066be0e9e98d5cadd09f916937a479a19810b34`／`d9724a3b5df85beefe611335930f75950d288db17ce79029f098edc872fc89a2`。

### P03-4 · CUDA 隔离夹具执行入口

独占启动器（本地记录 `benchmarks/wsl-baseline/run-p03-attn-cuda.sh`） 固定原源码版本、已有 CUDA 12.9.1 与 CUDA0，启动前检查可用 RAM≥12 GiB、空闲显存≥6400 MiB、共享锁和无存活模型服务。依次执行 4096×32 小图实际 reserve（记录 `GGML_SCHED_DEBUG=3` 的节点放置与 scratch 日志）、256×4 同输入小图实算、64K×256 和 128K×128 纯 arena 估算。记录 GPU 初末状态、实际库与二进制哈希，每个图的 JSON 和调度日志；若设备明确不支持任一臂，保留该阶段已取得的日志供定位。

离线准备日志（本地记录 `benchmarks/wsl-baseline/p03-cuda-runner-offline-20261215T181812Z.log`） 已通过 shell 语法、非法参数、64K 持锁拒绝以及严格编译链接；`ldd` 确认 CUDA ggml 和 cuBLAS 取固定本地库，驱动取 `/usr/lib/wsl/lib`。启动器 SHA-256 `f0ff2cf73927eda972e35bfec2316d161157e3022683e80d750d174315257c13`。实际 CUDA 图测量等当前 64K 结束后执行，命令为 `bash /workspace/research/benchmarks/wsl-baseline/run-p03-attn-cuda.sh`。

### P03-5 · 五片固定 token Flash 对照入口

固定 token 启动器（本地记录 `benchmarks/wsl-baseline/run-d02-forced-logits.sh`） 新增 `--flash-pair`，顺序 `off/on/on/off` 各用新进程、同 CUDA0 混合放置、同 8 普通层、同 12288 MiB 主机预算。两级专家缓存及预取均关闭以减少执行位置漂移；`GGML_FA_SPARSE_IDX=0` 统一使用浮点掩码；CUDA 仍可按 `n_kv_max` 自动在核内压缩（见 P03-6）。真实模型请求复用 17 行 Prefill 加 8 个固定生成输入；逐位置保存全词表原始 float、argmax 及有序完整 Top-6。采用原独占锁和内存／显存门槛。该对照同时检查各档自身复测和跨档比较。

验收器（本地记录 `benchmarks/wsl-baseline/verify-p03-model-flash.py`） 要求日志明确记录相应启停状态、四档同一 SSD 设置，报告九份 logits 的位相同／差异大小、首处路由差异与专家读量。离线验证（本地记录 `benchmarks/wsl-baseline/p03-model-flash-offline-20261215T182446Z.log`） 2/2；已归档相同输入的 00/10 观察仍复算 320 条路由完全一致，原固定 token 复核结果逐字节一致。现行 64K 运行占锁，程序按预期拒绝启动。取得 P03 CUDA 隔离证据后调用 `bash /workspace/research/benchmarks/wsl-baseline/run-d02-forced-logits.sh --flash-pair`。


### P03-6 · 浮点掩码与 CUDA 稀疏核是两个独立维度

固定版本 `7da63328` 中，`GGML_FA_SPARSE_IDX=0` 关闭的是 I32 索引构图（`engine/src/llama-graph.cpp:830–835,3181–3218`）。压缩层的浮点掩码分支仍把 `min(raw_mask->ne[0], n_swa) + n_top_k` 传给注意力（`engine/src/models/deepseek41.cpp:1275–1297`），Flash 路径将它存入 `n_kv_max`（`engine/src/llama-graph.cpp:3322–3333`）。CUDA `engine/ggml/src/ggml-cuda/fattn-sparse.cuh:9–51` 对 F16 浮点掩码也可返回非零上限，随后 `fattn.cu:717–742` 分派稀疏核；对这种掩码，`fattn-sparse.cu:279–303` 先扫描全宽浮点掩码并压紧索引及偏置。显式 I32 输入走另一种压缩核，此外还可能启用 `deepseek41.cpp:967–1001` 的 fused indexer 选择，因此两档可能同时改变注意力输入表示和上游的候选选择路径。

带索引选择的压缩层，在滑窗 128 和检索 512 已满时，`m = n_kv_max = 640`；浮点掩码稀疏分派要求有效拼接历史 `N >= max(64, 2m) = 1280` 行，且压缩缓冲不超过 256 MiB（`engine/ggml/src/ggml-attn-sparse.h:5–8` 和 `fattn-sparse.cuh:32–50`）。短固定输入用于核对数值路径；长文的压缩层可能跨过阈值。单流 `U=512, m=640` 时，令 `s=pad128(m)`、`c=pad32(U)`，索引/计数 `4(c+Us)=1,312,768 B`、浮点掩码偏置 `2Us=655,360 B`，浮点路径两项合计 `1,968,128 B`。这只覆盖该算子的压缩辅助区；在 `N=16384` 时其 F16 全宽输入掩码本身另有 `2UN=16,777,216 B`，K/V 拼接、类型转换和工作区另计。两种掩码均保留当前的 raw/comp K 拼接（`deepseek41.cpp:1257–1297`）；是否进入 GPU 稀疏核还取决于真实层放置和形状。

正式比较分三档：FA off；FA on＋浮点掩码（允许现有 CUDA 自动压缩）；FA on＋原生 I32 索引允许。前两档复用已归档的四进程固定 token 启动器。比较后两档时要求记录每层实际掩码类型、`N,U,m`、FA 后端与分派、索引器选行以及 attention/logits/专家路由的首处差异；同任务计工作区与分项时间。必要时另用 `n_kv_max=0` 或无稀疏上限的隔离图测纯 dense Flash，保留现有模型默认配置。上述是源码与字节核算，运行结果由独占实测补充。


### P03-7 · 同一可见集合的三路 Flash 夹具

p03-attn-reserve.cpp 新增 `--compare-sparse`，限定历史 ≤512 行、查询 ≤8 行；同一 Q/K/V 和每头 sink，使用同一因果规则生成不连续可见集合。三张独立图分别使用 F16 掩码且无稀疏提示、F16 掩码且设置 `n_kv_max=48`、I32 升序索引且同样设置 48；索引空槽为 `-1`，遇到超出上限的行停止比较。三张图通过指定设备的实际调度、预留、分配及计算，保存掩码字节、arena 与三组全元素误差；原工作区入口不变。

新增用例的 RED（本地记录 `benchmarks/wsl-baseline/p03-sparse-red-20261215T182852Z.log`） 为缺少 `--compare-sparse`；严格编译、完整 5/5 CPU 测试及 512×8 实算（本地记录 `benchmarks/wsl-baseline/p03-sparse-cpu-20261215T182935Z.log`）。512×8 的三组各含 262,144 元素，最大绝对差及 RMS 均为 0，掩码为 8192/8192/1536 B。该结果确认 CPU 夹具的可见集合语义；CUDA 核内压缩和实际临时池仍需在资源释放后用同启动条件测量。CUDA 对照使用 `CUDA0 256 4 --compare-sparse`；启动器按 P03-8 的可选档运行，沿用同锁及显存门槛。

源码／测试 SHA-256（取代 P03-3 的旧版）：`e64b60b5fa02018a1b5e97796c7662da1d57cb99cce2517d18afcb7ae282992d`／`80e700d4842567507f50962611318f3ea3c678bfab405e1c40b97e899c9aed09`。


### P03-8 · CUDA 三路对照的可选启动档

启动器（本地记录 `benchmarks/wsl-baseline/run-p03-attn-cuda.sh`） 接受 `--with-sparse`。相同独占锁及资源门槛下先执行标准四项、写完 `verified.json`，再在同一次运行用 `GGML_SCHED_DEBUG=3` 做 256×4 三路实算。额外保存 `compare-sparse.jsonl`、调度日志、GPU 结束快照和 `verified-sparse.json`；验收检查实际后端、形状、掩码字节、三组输出及误差统计，误差数值留待CUDA实测判断。

离线启动器核验（本地记录 `benchmarks/wsl-baseline/p03-sparse-launcher-offline-20261215T183158Z.log`）：含参无参占锁均返回 75，非法参数返回 2；结果解析器以构造记录验证，接受完整输出、拒绝缺少比较／CPU 后端／无穷误差。启动器 SHA-256 `a9067cc359d8b49eb239a77e06849d986624c14068d8871470557665e2e178f9`。锁释放后执行 `bash /workspace/research/benchmarks/wsl-baseline/run-p03-attn-cuda.sh --with-sparse`。


### P01-10 · 两段图的调度所有权、提交点与交接预算

隔离树 `p01-route-audit` 的 `engine/src/llama-context.cpp:7368–7381` 用 `gf_res_prev->get_gf() == gf` 和 `cpu_sink_nodes` 判定图是否需要 SSD sink 的 `prepare_graph`、线程和作用域。单独构建一个 consumer 后直接调用现行 `graph_compute` 会绕过这段判定。切图需要传递真实 `llm_graph_result` 给分派（或在正确的 scheduler 生命周期中切换当前图所有者），两个阶段均按各自结果注册 SSD 节点；测试至少将无专家节点和具有专家节点的 consumer 分别纳入。`llama-context.cpp:4732–4748` 会遍历已注册图输入，即使删掉使用它的下游运算；生产图不注册只给后段用的 `out_ids`（原创建 `deepseek41.cpp:1312`、消费 `1493–1497`）。后段使用原微批输出标记重新填选择行，仍走 `llm_graph_input_out_ids::set_input`（`llama-graph.cpp:311–336`），在夹具覆盖零、末行和多行输出；前段状态更新都必须有独立根。

唯一 KV 提交发生在 producer 的 `graph_compute` 紧邻异步分派前（`llama-context.cpp:7422–7428`）。保留一次原 `apply_precompute` 和一次 `submit_precompute`；consumer 只使用前段已完成的激活、路由以及自己的输出行，不携带新的 KV 事务。两段先按真实输出形状规划容量，在 producer 提交前尝试获得两段所需额度。提交前的失败沿用同步后的 `cancel_precompute`（`4521–4536,5519–5530`）；提交后禁止将同一 ubatch 按普通原图重试。`llama-kv-cache-dsv4.cpp:1289–1338` 的 `seq_rm` 受回退长度与已有回退约束；`inferssd/state-dsv4.cpp:375–406` 表明带 overlap 的压缩器不支持事后导出任意较早点。故障测试先保存当前前缀的全量 sequence checkpoint，注入 producer 提交后、consumer 分派前的返回失败，用恢复后追加与参考对照；没有该副本时使序列失效。`PARTIAL_ONLY` 会省略压缩历史（`state-dsv4.cpp:419–462`），不作为独立恢复点。

按生产 GGUF 的 `E=5120, H=4, K=6` 和 `deepseek41.cpp:355–407,1433–1509`，交接保有 norm `E`、residual `HE`、pre/post `2H`、comb `H²`、route ID/权重 `2K`（均 4 B），即 **102,544 B/行**；`U=512` 为 **52,502,528 B（50.07 MiB）**，`U=128` 为 **13,125,632 B（12.52 MiB）**。输出行由宿主重填，索引另计 ≤`4U` B。如直接使用当前拥有副本夹具，producer export、宿主 payload 和 consumer input 分开核记，不能把任一单副本当作全链峰值。保持当前单在途；待同图/两段小架构的 Top-6、权重、全 logits、状态和追加对照通过，再进一步测流水和复用。该节点是源码复核与预算估算，尚未切换运行图。


### P03-9 · 首次 CUDA 夹具分派故障

CUDA 启动结果（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184816Z-m5qw8S/reserve-small.log`） 确认设备 RTX 4070 Laptop/sm89，起跑侧 `gpu-before.csv` 空闲 7005 MiB。首项 4096×32 的密集图进入 CPU split，夹具后端断言退出 3，Flash 和后三项尚未运行。源码交叉核对：`ggml_backend_sched_set_tensor_backend` 写用户 placement 并令 `is_reset=false`（`engine/ggml/src/ggml-backend.cpp:6685–6692`）；随后 `ggml_backend_sched_reserve_size` 先 reset，清空显式节点 backend ID 后重新 split（`6150–6186`）。因此单 CPU 夹具正常，而 CUDA+CPU 夹具的显式分派会被覆盖。下一步改用保留显式 placement 的 `ggml_backend_sched_prepare_graph` 工作流（`6235–6260`），以同一 CUDA 调用复现前后及隔离 CPU 回归。记录 reserve/compute 两阶段实际后端和工作区。


### P03-10 · CUDA 原生小图工作区与三路 Flash 数值

夹具从 `reserve_size/reserve/alloc_graph` 改为同一规划的 `prepare_graph/reserve_prepared/alloc_prepared`，在规划和分配后校验 attention 节点设备。单改规划后，中间诊断（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184857Z-deT3aK/reserve-small.log`） 已证明 CUDA 工作区分配成功，同时暴露真实执行问题：small compare（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184857Z-deT3aK/compare-small.log`） 报非法设备访问；密集图将转置节点标为 CUDA、其 V 源叶保留在 CPU 且未列入复制输入。最终将输入和计算一起分配至指定设备，使视图和实体同域。此变更仅在隔离夹具，报告使用设备驻留输入。

CUDA 原生运行（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184923Z-4pqaS4/verified.json`） / 三路 Flash 对照（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184923Z-4pqaS4/verified-sparse.json`） / CPU 5/5 回归（本地记录 `benchmarks/wsl-baseline/p03-placement-cpu-20261215T184936Z.log`）。同一 CUDA0、512 head dim、64 个 Q heads、1 个 KV head：

| 同形状 | dense arena | Flash arena | 证据 |
|---|---:|---:|---|
| 4096×32 | 48.25 MiB | 16.25 MiB | 实际分配，各与估算逐字节相同 |
| 65536×256 | 4.25 GiB | 224 MiB | 已规划 CUDA 图；只估算 arena |
| 131072×128 | 4.42 GiB | 320 MiB | 已规划 CUDA 图；只估算 arena |

4096×32 的密集图 `fixture_kqv` 另外报告 CUDA scratch 需求 18.00 MiB；切换至 Flash 时，pool 回收 14.00 MiB、保留 6.00 MiB（分派与 scratch 日志（本地记录 `benchmarks/wsl-baseline/p03-attn-cuda-20261215T184923Z-4pqaS4/reserve-small.log`））。256×4 实算 dense 对无稀疏提示的 Flash，131,072 个值最大绝对差 `9.3691e-5`、RMS `1.9399e-5`；后者分别对浮点提示压缩和显式 I32 索引，两组最大差同为 `1.3043e-4`、RMS `1.9974e-5`。两种压缩路径在此夹具最大差和 RMS 均为 0。CUDA 原生标准四项和可选稀疏项退出 0，CPU 5/5 通过。源 SHA-256 `3d5ee5f70fae0d075b10719924d48a64078345d2540318316f24cc936edeff3b`，复现实验 `bash run-p03-attn-cuda.sh --with-sparse`（在 WSL2 实验目录）。生产混合放置与全模型数值由下一步 `run-d02-forced-logits.sh --flash-pair` 核对。


### P03-11 · 真五片权重的 Flash 固定 token A/B

验收 JSON（本地记录 `benchmarks/wsl-baseline/p03-model-flash-fixed-20261215T185003Z-u4K6G7/verified.json`） / 逐层和前五复核（本地记录 `benchmarks/wsl-baseline/p03-model-flash-fixed-20261215T185003Z-u4K6G7/verified-cross-summary.json`）。固定 D02 CUDA 构建、8 个常规 GPU 层、12288 MiB 软件预算、专家 RAM／VRAM 池和预取均关，`GGML_FA_SPARSE_IDX=0`。四路新进程顺序 off/on/on/off，输入 17 行再喂同一组八个 token。每路实测 40 个 Prefill 层和 320 个 Decode 层，专家读取均完成，没有 guard 报警。四路对 129,280×9 份原始 float 检查均为有限值，进程已退出。

| 对比 | 同 argmax 位置 | 同有序 Top-6 | 同专家集合 | 全 logits 最大绝对差 |
|---|---:|---:|---:|---:|
| off / off 复跑 | 9/9 | 320/320 | 320/320 | 0（位级一致） |
| on / on 复跑 | 9/9 | 320/320 | 320/320 | 0（位级一致） |
| off / on（正反两组一致） | 9/9 | 78/320 | 185/320 | 5.79523 |

跨档首个 Prefill 路由并集差异在层 4（54／53，交集 53），首个 Decode 差异在绝对位置 17 层 2，同时改变集合。九个位置的 top-5 集合有五个相同；Prefill 末位全词表最大差 3.24381。Prefill 专家读取 15.372／15.419 GB，Decode 14.4271／14.4273 GB。模型端开关各自稳定，属于独立数值路径。保留原版 `native`＋延时档作为下一次完整 64K 基线；Flash 再用同输入检索测任务质量和实际性能，若继续定位差异优先比较层 0–4 的 Q/K/V、attention 输出和门控分数。现有端到端质量门保持完整 Top-6 和长期状态验证。


### P03-12 · 首处数值差异的可控捕获边界

D02 固定构建的诊断入口是 `engine/src/llama-ext.h:142–146` 的 `llama_set_eval_callback`，已用 `nm -D -C --defined-only` 核对 `libllama.so.0` 导出 C++ 符号；`llama-context.cpp:4278–4283` 同时更新 context 参数和现有 scheduler。适合在现有固定 token 夹具完成 preload 后挂载，取第一批 Prefill 后解除。直接使用 `common/debug.cpp` 的文本打印只能提供抽样值和总和；本试验使用同源回调接口记录准确的 typed tensor 内容、形状和 stride，同时记录调度图里的执行后端。

首要分段：`deepseek41.cpp:1087–1116,626–709` 提供第 0–1 层 `q/kv → attn_raw → attn_out`，两层均为 raw window。随后用第 2–4 层 `attn_out_raw/attn_out → ffn_norm → ffn_moe_logits[_biased] → ffn_moe_topk`；原 17 行样本的首个路由并集变化在第 4 层。阶段用相同绝对行和张量语义配对：输入先变时检查放置和投影；输入相同、注意力结果先变时检查 kernel、K/V 类型和可见性；进入压缩层后再看索引器选行。`llama-graph.cpp:978–991` 表明 FA 同时改变部分浮点掩码类型，LID 仍为 F32；新一轮原版日志也重现层 0 的模型设备 CPU 与 auto 探测出的 FA 设备 CUDA0 不同，随后关闭全图 Flash。因此显式开关同时影响算子和分派，需要对各层记录实际执行设备。

回调控制：`engine/ggml/src/ggml-backend.cpp:5955–5994` 会在被请求的节点处切图并同步。每个 FA 档用已归档的无回调结果作锚，比较空选择回调和仅采样首批的回调；再次核对全 logits 与有序 Top-6、比对同档捕获前后。每个 `[512,64,17]` F32 张量为 2.125 MiB，首轮仅取第 0–1 层的 Q、KV 和注意力输出，并避免将同名多次出现的节点覆盖。由保留原路径的同档验证决定捕获证据归因范围。当前为接口和边界复核；完整模型捕获安排在 64K 独占实验释放之后。


### P03-13 · 有界张量采样组件的 CPU 实证

采样组件（本地记录 `benchmarks/wsl-baseline/p03-tensor-capture.h`） 按精确名称选择求值节点。每次读取得到有序、独立的字节快照，保存名称、实际缓冲区名、类型、形状和步长，允许同名节点多次出现。控制总载荷和最多 128 个记录；超限或缺少存储标记为采样失败，回调继续运行图，调用端以 `good()` 检查完整性。缓冲区名用于标注数据存放设备；后续实际算子后端仍以调度日志为准。

RED（本地记录 `benchmarks/wsl-baseline/p03-tensor-capture-red-20261215T185632Z.log`） / 严格构建与在位小图（本地记录 `benchmarks/wsl-baseline/p03-tensor-capture-green-20261215T185651Z.log`）。CPU 验收夹具（本地记录 `benchmarks/wsl-baseline/test-p03-tensor-capture.cpp`） 通过真实 scheduler 回调捕获两个同名节点，在图销毁后按出现顺序复核形状、步长及 F32 数据；48 B 完整档、47 B 限额与无匹配的控制档比较相同图输出。SHA-256 组件 `001fc3cab8a030dcbf95405e5995480ba1ac929b144865644ad25ba9bb778e10`、夹具 `222648ebec3590bd7bff3780a3e38421fa2959ba2bb039468f2f0a3c736bfee5`。下一片接入固定输入夹具，在真实 Prefill 后保存捕获并解除回调，再按 P03-12 对照两路后端与模型输出。


### P03-14 · 固定输入夹具接入与导出格式

固定输入程序（本地记录 `benchmarks/wsl-baseline/d02-forced-logits.cpp`） 接受 `DS1214_P03_CAPTURE=control|capture`；默认空值沿原直接执行。`control` 走空选择回调，`capture` 在提交 17 行 Prefill 前只订阅第 0–1 层 `q/kv/attn_raw`，16 MiB 上限。拿到该次 logits 后解除回调，保存 `<OUTPUT_BIN>.capture.tsv`（名称、类型、缓冲、形状、stride、offset、长度）和 `<OUTPUT_BIN>.capture.raw`，释放临时记录，再执行正常固定 Decode。控制档写空载荷和表头；未知档在输入和模型加载前退出。

导出 RED（本地记录 `benchmarks/wsl-baseline/p03-tensor-export-red-20261215T185747Z.log`） / CPU 小图导出验证（本地记录 `benchmarks/wsl-baseline/p03-tensor-export-green-20261215T185831Z.log`） / 真实 CUDA 库链接与参数验证（本地记录 `benchmarks/wsl-baseline/p03-forced-capture-link-20261215T185833Z.log`）。同名记录的偏移 0/24 和载荷逐字节通过；候选链接到固定 CUDA D02 库，非法档拒绝，旧四路验收结果重算逐字节相同、2/2。组件／夹具 SHA `97dcf49d26b98a132782d0412f0800e40cd0f9c6a90dd35624a7ee8d04cc6748`／`d2e7e1f71ad455815adc71227ba5982896ddae7122a320ccbf4d9f13f5e613d9`。五片模型采样和跨档归因待 64K 释放资源；先以此前无回调 logits／路线作同档对照。


### P03-15 · 张量采样的离线数值对照

对照工具（本地记录 `benchmarks/wsl-baseline/compare-p03-captures.py`） 读取固定输入程序导出的 `<OUTPUT_BIN>.capture.tsv/raw`，验证连续偏移、张量跨度、成对名称／出现顺序和形状，按各自步长逐元素读取 F16/F32。报告实际缓冲名、逻辑值是否位级相同、最大绝对差、RMS 及第一处有数值差异的节点 (`name, occurrence`)；不会把步长空隙中的字节计入误差。空控制样本允许空表，截断、布局错误或序列错配返回失败。固定复现方式 `python -B compare-p03-captures.py <off-output.bin> <on-output.bin>`。

RED（本地记录 `benchmarks/wsl-baseline/p03-capture-compare-red-20261215T185918Z.log`） / 整组测试（本地记录 `benchmarks/wsl-baseline/p03-capture-compare-green-20261215T185934Z.log`）：5/5（3 项新对照、2 项固定 token 已存证据回归），覆盖带填充与连续布局的逻辑等价、重复名称、首差定位、坏步长、截断和空控制。工具／测试 SHA-256 `f68a6a2440b4cdd0f2ca9e42fd9cb6cf85c289e3ea58eaf8e68f73c389e142e5`／`dbdde37ec14dc0f48fec24db8e825249afa1c44af65fa365bb2bd98f8f34505e`。等 64K 实测释放设备后，先比较同档空回调/真实捕获相对无回调的 logits 和路由，再使用此工具定位两档首差。


### P03-16 · 独占 Flash 回调对照启动档

启动器（本地记录 `benchmarks/wsl-baseline/run-d02-forced-logits.sh`） 新增 `--flash-capture`，执行 `off-control → on-control → on-capture → off-capture` 四个新进程。资料固定为 P03-11 的 17 行提示和八个强制 token；启动前逐字节确认输入及各档 SSD 文件，并保存 `anchor.txt` 与每一档 `*.command.sh`。沿用 `GGML_FA_SPARSE_IDX=0`、固定 CUDA0、8 常规层、无两级专家池和预取、12 GiB 来宾启动门槛、6400 MiB 显存门槛、共享锁。四路结束调用张量对照工具写 `capture-comparison.json`，各自仍保存完整 logits 和路由。将归档同档无回调结果加入解释之前，需复核 logits／路由是否受回调影响。

运行入口核验（本地记录 `benchmarks/wsl-baseline/p03-capture-launch-gate-20261215T190036Z.log`） 包含 bash 语法、占锁下四种合法模式拒入、非法模式提前拒绝。离线回归 5/5，P03-11 的 `verified.json` 重算逐字节相同。启动器 SHA-256 `163406e1f5a2f2e47aca200a2cf238c91e31b5af465025696a0a39c1b3ab44bb`；长任务结束后执行 `bash run-d02-forced-logits.sh --flash-capture`。当前 64K 独占保持开启，四组回调负载待实测。


### P03-17 · 回调归因的自动验收

验收器（本地记录 `benchmarks/wsl-baseline/verify-p03-model-flash.py`） 的 `--capture-anchor` 模式检查同请求和同一有效设置，按两种 FA 开关各自比较无回调、空回调、实际采样。它复核 TSV/RAW 及运行日志的载荷大小，要求采样档覆盖第 0–1 层六个观测名，空回调输出为空。只有六对同档比较的全 logits 位级、全部 320 条有序 Top-6 都一致时，`attribution_allowed=true`。启动器将验收写到 `verified-capture.json`，保留张量差值单独输出供分析。

离线 6/6（本地记录 `benchmarks/wsl-baseline/p03-observation-gate-green-20261215T190159Z.log`） 中故意改变采样档的一项真实格式 logits，验收将归因标为 false；旧档实测验收重算逐字节相同，当前独占锁拒绝启动新 CUDA 进程。脚本 SHA-256 `42c04a784eb3be313ab0b3e0b14e9e834e8b23940f44e60829fe8b53f7d6711c`，启动器 `712c16046416d916c0cccb63ee1d9a61d73fef2c8cd8f3ba5a60f81f783b4c3b`。待实测四臂。


### P01-11 · 以两次 64K 模型轨迹交叉复核专家复用

4 KiB 复算结果（本地记录 `benchmarks/wsl-baseline/p01-64k-repeat-prefix19968-replay.json`） 取两份原版请求开头的 39 个完整 U=512 批（共 19968 行／1560 层事件每次），输入与 SSD 配置一致，保持原路由与命中标签。将五片元数据中每位专家的 gate/up/down 各按实际偏移向 4 KiB 扩边，两个独立计算方法逐层重建的字节均与运行记录一致。相同 `U=512` 下变化专家权重跨批复用跨度 `G`，对每层组内读取做并集去重；旧 `fixed()` 与逐组插入式求和得到相同总量和峰值。

| 复用跨度 G | 首轮读量 GB | 延时轮读量 GB | 两轮读量降幅 |
|---:|---:|---:|---:|
| 512 | 1462.53 | 1467.01 | 0% |
| 1024 | 876.26 | 878.47 | 40.09%／40.12% |
| 2048 | 495.51 | 496.40 | 66.12%／66.16% |
| 4096 | 273.19 | 273.33 | 81.32%／81.37% |
| 8192 | 175.78 | 176.05 | 87.98%／88.00% |

G=2048 的单层并集峰值约 2.11／2.08 GiB，G=8192 约 2.37／2.35 GiB。两轮虽有逐层路由集合差异，固定分组的读取降幅绝对差均小于 0.05 个百分点。这个回放测量固定路由下的理想 I/O，工程验收继续按 U 不变、原归约下的逐层正确性、实际驻留与端到端时长；按既定次序先做单层和 G=1024，再测 G=2048。研究记录包含固定输入前缀与五片元数据哈希。


### P01-12 · 64K 长段的 U=128 路由复用复算

冻结回放结果（本地记录 `benchmarks/wsl-baseline/p01-64k-u128-tail-replay.json`） 取首轮回退至 U=128 后的 `[43648,64256)`，161 个完整微批、6440 个层事件；起点之前两个 128 行短余批和退出时未满 40 层的微批均排除。两个 4 KiB 计算实现逐条重建到原日志的真实 SSD 字节，固定分组也用两种并集实现复算。原 G=128 的读量为 4326.63 GB，209.95 MB/输入。

| 复用跨度 G，U 固定 128 | 回放读量 GB | 降幅 | 单层权重并集峰值 GiB |
|---:|---:|---:|---:|
| 256 | 2550.65 | 41.05% | 1.32 |
| 512 | 1498.39 | 65.37% | 1.49 |
| 1024 | 882.16 | 79.61% | 1.62 |
| 2048 | 499.10 | 88.46% | 1.73 |
| 4096 | 281.89 | 93.48% | 1.86 |

U=128、G=512 的回放读量降至 72.71 MB/输入，接近两轮短历史 U=512、G=512 前缀的 73.24／73.47 MB/输入。两个历史段的输入和路由不同；用于选择测点。对该长历史压力段，优先试 U=128/G=256 和 G=512，在相同放置、真实形状和 Top-6 归约下度量跨度加倍的净耗时及驻留，再试 G=1024／2048。表中容量仅专家权重并集；长文阶段的激活、注意力、缓存、搬运等待与读盘吞吐需另计。


### P01-13 · 双图分派和单次预留的实源码契约

在隔离树 `p01-route-audit`，对第 P01-10 节补充如下源码约束：

- `engine/src/llama-context.cpp:4675–4681,4720–4729` 只在 `cpu_prefill_reserve_pending` 时以有效行数为 Prefill pass 预留；当前图入场后即令其为 false、调用 `cpu_prefill_refit.admitted()` 及 `phase_complete(false)`。如果照搬原单图顺序，消费段在生产段后进入时会拿到 `pass_tokens=0`。而 `6411–6413,6624–6643` 又以真实 `pass_graph->cpu_sink_nodes` 和 `pass_tokens>1` 决定是否需要 GPU pass 与 CPU workspace。首个拆图用例必须有“生产段无 sink、消费段有 sink”的反例，并在 KV `submit_precompute()` 前预留后段专家工作区；仅迁移 `graph_compute` 的参数无法覆盖此准入。
- `engine/src/ssd/cpu-runtime.h:624–646` 的现有 CPU 专家工作区按 executor 归约：`layers`、激活类型需求和 `post_exp_norm` 取逻辑或，`slots` 取最大值。串行且等 U 的首个拆图可按两个描述符集合在每个 executor 上归约一次，保留每个 executor 的工作区预算；图 arena、交接副本和 GPU 专家 pass 另算。真实分派仍以当次图持有的描述符为准：`llama-graph.cpp:2655–2662` 的 `ggml_custom_4d` 将 `descriptor.get()` 作为 userdata，后端 fence 之前不得 reset 任何仍有在途节点的 owner。预算汇总与运行图 descriptor 归属是两个接口职责。
- `graph_compute` 的另一处调用在 `engine/src/llama-kv-cache.cpp:5002–5019`：K-shift 实际由 `gf_res_reserve` 建图，且调用不携带内存提交事务。未来显式 owner 接口同时回归正常全图与 K-shift。`llama-context.cpp:9251–9259` 的失败清理只同步并重置当前 scheduler、两份既有结果与缓存；若实验另加 owner，应在同步后纳入销毁次序。
- 在同一逻辑微批仍由 producer 提交 KV 一次。测试边界区分：①专家工作区拒绝时发生在提交前，旧回退可走 `cancel_precompute()`；②producer 已提交后的消费段分配／执行失败，由完整 checkpoint 复原后追加，或使序列失效。最小模型先核对路径中的预留次数、`prepare_graph` 次数、各段使用的结果指针、KV 世代、路由与 logits；覆盖无 sink／只消费有 sink／两段都有 sink，以及 0／1／多输出行。之后才量化可跨批摊薄的专家读取。

本节为读取隔离源码确认的接口约束，接入前先完成累计 P01 补丁的完整构建。当前 64K 使用独占资源。


### P01-14 · U128 长尾的读量与时间预算同窗对齐

原始统计（本地记录 `benchmarks/wsl-baseline/p01-u128-timing-budget-46720-55680.json`） 使用首轮 64K 的 `[46720,55680)`（70×128、2800 层）。由 `compare-prefill-window.py:collect` 对齐同一窗口的 `ssd.place.layer`，用 `replay-prefill-asymmetric.py:tensor_geometry/fixed` 按五片元数据重建 4 KiB 冷读；独立按组逐层集合推导验证候选字节精确相同。基准 1.875632 TB 与资源采样窗口一致。实测墙钟 **821.160 s**（10.911 tok/s），专家阶段累计 **605.990 s**，其中等盘 **226.234 s**、专家计算 **376.470 s**、其余 **3.286 s**。墙钟与专家分项差 **215.170 s**，包含其他模型运算、调度及采样边界，当前不细分为注意力时间。

设 `s_G=1−bytes_G/bytes_128`，在其他成本不变且等盘与读取字节成比例的单因素情景中，`T_G=821.160−226.234×s_G+H_G`，`H_G` 是额外激活复制和切图同步等成本。由同窗真实路由得到：

| G | 理想少读 | `H_G=0` 的条件吞吐 | 新增开销打平点（ms/输入） |
|---:|---:|---:|---:|
| 256 | 41.34% | 12.31 tok/s | 10.44 |
| 512 | 65.16% | 13.30 tok/s | 16.45 |
| 1024 | 79.73% | 13.98 tok/s | 20.13 |
| 2048 | 87.83% | 14.39 tok/s | 22.18 |

该窗口的所有已记录等盘都消除且其他成本不变时，预测 15.06 tok/s。这是 U128 原配置上单独减少该记录分项的情景：实际切图可同时改变路由、I/O 重叠与算时；测试以真实墙钟和各开销的同窗差为准。G=512→1024 的附加等盘余量仅约 **3.68 ms/输入**，可作为扩大跨度时的实测门槛。要明显超出纯减已测等盘的收益，进一步测 D05 专家计算、P03 宽度／注意力和 P02 有效行数。当期 T 与分项不具备跨位置固定性；联合消融按同 U、同任务和可比后端对齐。统计 JSON SHA `e1c1e26854718496b579a2932e372aad7bd3b294d8814114cac4525750d692a8`。


### P01-15 · 最后一层原型和多层扩展的收益尺度

逐层结果（本地记录 `benchmarks/wsl-baseline/p01-u128-layer-scaling-46720-55680.json`） 仍取 P01-14 的 70×128 微批，固定 `G=512`（18 组，末组 256）。逐层检查 GGUF 页计算与每条冷读事件、各层合计与 P01-14 的两档字节相等。每层用 `wait_l × (1−read'_l/read_l)` 估计可节省等待，固定其他成本。

| 采用 P01 的层 | 理想少读（GB） | 估计少等盘（s） | 条件吞吐（tok/s） |
|---|---:|---:|---:|
| 最后一层 | 42.67 | 4.876 | 10.977 |
| 最后四层 | 138.61 | 15.945 | 11.127 |
| 最后八层 | 278.09 | 32.066 | 11.355 |
| 最后二十层 | 659.47 | 79.757 | 12.085 |
| 全部四十层 | 1222.22 | 147.327 | 13.297 |

最后一层读量 61.98→19.31 GB，但该段端到端预计只提升约 **0.60%**。在 70 个原微批上每批新增开销预算约 **69.7 ms**（18 个复用组每组 270.9 ms）。因此该层 MVP 先用专家字节、等盘、跨图耗时、逐行 Top-6／logits／可续接状态验收；全程墙钟用于记录，并与 64K 同配置复跑的阶段波动比较。忽略任何执行依赖、事后按单层估计排序时，最高四层为 31/25/27/39，少等盘 21.06 s；只能作为选择对照的理想参照，实机扩展先选连续尾部以简化状态和图生命周期。这里的连续层数是独立回放的覆盖项，第 38 章非对称分组仍按独立论证管理。JSON SHA `9416e8175ad8ce189909f35353e738510f87baaa9aaf12b495b142214e426f5a`。


### P01-16 · 保持整网微批顺序时的跨批驻留容量

数据（本地记录 `benchmarks/wsl-baseline/p01-u128-retention-cuts-46720-55680.json`） 与 P01-14 共用原始 70×128 长尾窗口、真实冷专家标签和五片 4 KiB 页大小。固定一组中的第 `j` 个整网微批边界，对每层取“边界前已读专家并集 ∩ 边界后仍需要专家并集”。若保留整网微批先后次序、每项沿用原表示且组内重复冷读全部去除，这些权重须同时跨过该边界；按层累加是该边界的驻留下界，未计 staging、激活与其他缓冲。

| 复用跨度 G | 整网顺序跨批驻留下界（峰值／中位，GiB） | 逐层执行的单层并集峰值（GiB） | 整网顺序 8 GiB 所能覆盖的组内理想省量上界 |
|---:|---:|---:|---:|
| 256 | 21.46 / 20.58 | 1.319 | 38.77% |
| 512 | 25.28 / 23.01 | 1.463 | 36.55% |
| 1024 | 29.04 / 26.86 | 1.574 | 35.04% |

若跨批冷专家载荷上限为 `C`，每次消去重复读取至少要求该专家跨过自上次用量以来的第一个边界。因而组内可省字节 ≤ `Σ_j min(C,L_j)`，其中 `L_j` 是上述整网同时驻留量；跨更远间隔会消耗多个边界，所以上界是宽松的。两批组中 `Σ_j L_j` 与独立组并集法的总少读量 **775.410 GB** 精确相等；四批、八批按间隔可被多个边界覆盖而大于实际理想省量。在 `G=512` 该窗口，整网的 8 GiB 载荷最多覆盖相同组内去重机会的 36.55%，相对基线读量至多约 23.8%。这一比较固定组边界和原 VRAM 标签；允许额外跨组复用、改变放置或权重表示时重新求界。建议实测把同预算的整网 RAM 缓存作为强对照，并继续逐层执行的 P01 原型。JSON SHA `4fdd5c8ac7679f27991d614dbd6d0d61bedb49f32d76ba410b135636bf85acf3`。


### P03-18 · 五片模型真实采样：第 0 层注意力输出为首个观测差异

同档回调归因验收（本地记录 `benchmarks/wsl-baseline/p03-model-flash-capture-20261215T195827Z-NcfaQu/verified-capture.json`）／跨档张量对照（本地记录 `benchmarks/wsl-baseline/p03-model-flash-capture-20261215T195827Z-NcfaQu/capture-comparison.json`）。固定同 17 行输入和八个强制 token，串行四臂用时 70.983 s、退出 0。每档连接五片 D02 CUDA 构建，RAM/VRAM 专家池与预取均关。两档空回调为 0 载荷，真实回调各 6 份、8,982,528 B；六对同档比较均为九个完整词表 logits 位级一致、320/320 有序 Top-6，`attribution_allowed=true`。退出后共享锁可取，服务进程不存在。

| 跨 FA 档张量 | 比较结果 | 最大绝对偏差 | RMS |
|---|---|---:|---:|
| `q-0` | 位级一致 | 0 | 0 |
| `kv-0` | 位级一致 | 0 | 0 |
| `attn_raw-0` | 首个观测差异 | 0.00356460 | 0.00007213 |
| `q-1` | 差异 | 0.26764011 | 0.01603806 |
| `kv-1` | 差异 | 0.00909469 | 0.00165216 |
| `attn_raw-1` | 差异 | 0.02227509 | 0.00074033 |

第 0 层 Q/KV 投影采样一致；在实际 CUDA `attn_raw-0` 输出发生首个已测偏移，进入第 1 层投影时已传播。`engine/src/models/deepseek41.cpp:635–667` 的这一段还有 raw K 写入/视图、掩码选取及可选 Hadamard；`engine/src/llama-graph.cpp:3289–3333` 的 Flash 路径可转换 F32 K/V 到 F16，并改用融合 kernel。进一步区分存储／掩码／融合计算影响，需在同输入、同掩码和实际算子 K/V 上单独消融；现有固定输入已定位到该 raw-window 子图，长文质量与容量另按 8K 入口验证。验收 JSON SHA `1b1c0854ea615d241ebb06161944500310d984668422ffc1899187f8937f3b4b`，比较 JSON SHA `f66c8d8af944269235f3bd426a1aaee4306fe3a68160417a416af5a8286d1b9a`。


### P01-17 · 累计八片 CPU 构建与五片模型行为等价

固定工具链的累计构建（本地记录 `benchmarks/wsl-baseline/p01-cumulative-build-20261215T200526Z.log`） 在 `p01-route-audit` 正常退出：Ninja 179 步，`ssd_prefill_handoff`、`ssd_prefill_handoff_graph`、`ssd_cpu_prefill`、`ssd_cpu_prefill_registered`、`test-dsv41-handoff-boundary` 共 5/5。六层架构的小模型覆盖 `[0,9)`／`[9,17)`，观测与原路径的 logits、状态和加载后追加一致，指纹 `c6d53b3f623ee9f8`。编译日志的 `ssd_cpu_sink_activation` 省略字段初始化包含原版同一初始化写法的警告。

五片 CPU 17→64 基线/候选（本地记录 `benchmarks/wsl-baseline/p01-cumulative-real-20261215T200710Z-3iuB2u/verified.json`） 两臂 119.769 s（含构建与启动），共用固定请求、8 线程、`B=U=128`、无专家缓存/预取、关闭逐行调试。64 个输出 ID 与文本相同，正式 Prefill 40 层、Decode 2520 层的专家顺序、读字节及请求逐条相同。专家读取 PP 15.254966 GB、TG 113.615847 GB，两臂请求墙钟 55.853／55.928 s，未观测到换页。`ldd -r` 无缺失或未定义符号，服务与库 SHA 分别为 `e8a736332682132a770d953e4c142714f3a129628e33c1a2f36cc3fcb912b3e1`、`661943df8b24b8af5053db5302b9e4625f3589ced9866ac6e414bed45eeb9f6e`。下一片保持同一参考，接入最后层 producer/consumer 的实际图执行及工作区准入。


### P03-19 · 长 Decode 的低扰动计时入口

原版 `engine/ggml/src/ggml-ssd/telemetry/debug.cpp:19–31` 确认 `INFERSSD_DEBUG=profile`；`engine/src/ssd/telemetry.h:14–22,68–82` 要求现有 writer，输出 `ssd.context.graph_submit` 和 `ssd.context.graph_sync`。后者带 `tokens`，前者仅带 `elapsed_us/status`。`llama-context.cpp:7382–7419` 覆盖异步图分派及提交前后的局部开销；`2835–2846,2884–2886` 覆盖后端同步、适用的 SSD KV 收尾及中间控制。先在同请求的少量 Decode 前向里，以正式 Prefill 图、逐位置专家事件和终态分隔阶段，按事件配对并保留空同步；将专家计时、graph_submit/sync 和端到端作为独立观测，避免把已在提交中执行的 CPU 专家阶段再次相加。

本机已有 `/usr/local/bin/nsys`（Nsight Systems `2026.6.1.251`），本机帮助确认 `--capture-range=cudaProfilerApi`，以及 CUDA API、kernel、memory 报表，未开启采样。独占资源空闲后短档验证 CUDA trace 可用性。在可控固定 token 夹具中限定 Prefill 结束后的 4–8 次 Decode，关闭 CPU sampling/ctx-switch 采集，记录 GPU Kernel 时间线、拷贝与 CUDA API 等待；并用同输入、同放置的无采样对照核对 logits/Top-6。CPU 独占时间可在确认必要后用阶段分组或已有 evaluator 回调量，但回调可能拆分并同步图；只用对照证实扰动范围之后的样本解释分项。GPU 同名矩阵乘不一定属于注意力，用同一档实际图节点归属或受控标记分类。现有 `ggml-cuda.cu:6234–6293` CUDA event 专项是 backend event wait，不能当成逐 kernel 计时。128K 继续使用无诊断的冻结设置。


### P01-18 · 第九片：按实际图所有者提交

独立补丁（本地记录 `benchmarks/wsl-baseline/p01-graph-owner.patch`） SHA-256 `117970509ce14d847e026b5fc3aaadeb1c65aaa6df4254702943804683bb39b5`。`graph_compute` 接受 `const llm_graph_result &`，从该对象取得计算图、CPU 专家 sink 和 SSD／pinned 注意力的计数及字节。普通微批传原所有者和原内存事务；K-shift 传 reserve 图本身的所有者，无 KV 提交事务。计算图提交与内存事务的时序沿用原实现。这为末层生产图与消费图使用各自元数据提供接口。

接口断言（本地记录 `benchmarks/wsl-baseline/test-p01-graph-owner.cpp`） 对旧裸图接口 RED（本地记录 `benchmarks/wsl-baseline/p01-graph-owner-red.log`）；使用累计树真实 CPU 构建参数对接口、`llama-context.cpp`、`llama-kv-cache.cpp` 的语法检查 GREEN（本地记录 `benchmarks/wsl-baseline/p01-graph-owner-green.log`），继承原聚合初始化警告。固定源码的临时三文件树先回放第一片对应两文件，随后第九片可前向应用，三文件与隔离开发树逐字节一致；隔离树反向 `git apply -R --check` 通过。完整构建和五片行为验收等 128K 独占结束后串行；P01-17 的既有端到端证据覆盖前八片。

下一片先做单在途末层夹具：两图独立 owner，消费图保留自己的输入及输出行映射，生产图前为两段联合准入且只提交一次内存事务。测试只消费图有 sink、两段均有 sink、零／一／多输出行及提交失败边界；生产图资料保留到后端 fence，提交后失败走完整恢复或序列失效。


### P01-19 · 第十片：顺序子图共享 CPU 专家工作区

独立补丁（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-plan.patch`） SHA-256 `85ede617d786a46128e9f57461b7cef3ecb18155dcbbb12e77c31fd255fdd04c`。`llama_ssd_prefill_pass::from_nodes` 按执行器过滤 Prefill sink，对生产图和消费图合并最大路由槽与可选缓冲需求；`reserve_workspace` 对各执行器仍只提交一次申请。已有单图调用沿用同一选择规则，任一执行器申请失败仍释放已申请的工作区。两图顺序使用同一份缓冲；若最大槽和 post-norm 来自不同的节点，这个组合可能保守多留空间。后续若需更细的预算，可按实际层与缓冲类型逐分量取峰值。

夹具（本地记录 `benchmarks/wsl-baseline/test-p01-prefill-workspace-plan.cpp`） 覆盖空图、旧单图、仅消费图有 sink、两图最大值与逻辑或、两图反序、独立执行器和过滤外部执行器。旧接口的 RED（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-plan-red.log`） 只报七处缺少入口。独立程序的链接验证补上现有 `libggml-base.so`（提供头文件所引用的 `ggml_abort`）；复跑脚本（本地记录 `benchmarks/wsl-baseline/check-p01-prefill-workspace-plan.py`） 从原 `compile_commands.json` 获取真实参数，7/7 夹具检查和 `llama-context.cpp` 语法检查均通过，GREEN（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-plan-green.log`）；在 WSL 设置固定工具链路径后运行 `nice -n 15 python -B check-p01-prefill-workspace-plan.py /home/user/ds1214-lab/p01-route-audit/build-linux-cpu`。第十片前向重放产物与隔离树字节相同，反向检查通过。

下一片把双图描述接到 `reserve_compute_graph` 的共同预算决策，覆盖生产图无 sink 时的消费图准入和失败回收；图缓冲、跨图激活交接和 KV 状态事务仍需各自验证。实际双图执行、完整构建和五片回归列入独占运行释放后的串行验收。


### P01-20 · 第十一片：上下文按双图预留专家执行资源

独立补丁（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-admission.patch`） SHA-256 `4da722fdc28f390bf679018c183447cbc21ac28950b143124ca144c5cd931eff`。`reserve_compute_graph` 可接收同一顺序 Prefill pass 的下一图所有者。双图都不含 CPU sink 时跳过专家执行资源；单图和双图中只要有效的多行 Prefill pass 含 sink，就统一经过原主机票据、设备 pass、CPU 工作区和 rollback 路径。生产图无 sink、消费图有 sink 时，消费图的需求被纳入首次预留，避免生产图提交后才发现专家工作区不足。单图旧调用使用默认参数；缺少首图 owner 的多行管理调用在预算副作用之前被断言拦下。

RED（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-admission-red.log`） 精确报旧签名和缺失的共用谓词；GREEN（本地记录 `benchmarks/wsl-baseline/p01-prefill-workspace-admission-green.log`） 同时通过新准入夹具 10/10、前片工作区 7/7 和实际 `llama-context.cpp` 语法检查。第十一片在临时三文件树回放相关前片后可正向应用，产物与隔离树字节相同，现树反向检查通过。复跑使用原脚本 `check-p01-prefill-workspace-plan.py <build> --fixture test-p01-prefill-workspace-admission.cpp`。

该接口预留两图共用的专家执行资源，只测量本次所传 `graph` 的图缓冲。下一步在提交生产图前完成消费图的缓冲准入和跨图传递，验证真实执行的分配失败、回收和 KV 提交边界。完整构建和五片回归排在 128K 独占运行之后。


### P01-21 · 单调度器双图预检：容量复用与有副作用的尺寸查询

CPU 夹具（本地记录 `benchmarks/wsl-baseline/test-p01-scheduler-preflight.cpp`）／日志（本地记录 `benchmarks/wsl-baseline/p01-scheduler-preflight.log`）。固定单 CPU backend、一个真实 GGML scheduler，关闭自动预留。先在第一张图还处于 prepared 的状态尝试准备第二张：第二次调用拒绝，第一张图的 prepared 状态也被清除。随后通过 `prepare_graph`／`reserve_prepared` 预先持有消费图容量，依序重新准备、绑定并执行两张新图，中间 fence 后把输出捕获到独立载荷，再复位、恢复到消费图。生产图需求 32 B、消费图 16448 B，保留 16448 B，正式两图均无重分配，8 个输出精确相等。最后对更大图调用旧 `reserve_size`，它报告 32832 B，已保留缓冲同步从 16448 B 变为 0。夹具 SHA `ae9949237f1846d1225b831eeed2b645eb29eb57bcd3a934c074b17fc8e90d4a`。

源码证据：`engine/ggml/src/ggml-backend.cpp:6150–6185,6235–6259,6277–6316` 的 prepared 槽只有一个。`engine/ggml/src/ggml-alloc.c:1678–1693,1712–1730,1753–1792` 的 `prepare_graph` 使用 probe 并按 chunk 比较；旧 `reserve_size` 则进入 `commit_buffers(no_alloc=true)`，在目标 chunk 不适配时释放缓冲。即使字节总量相等也不能互换：需求向量 `(8,2)` 和 `(5,5)` 的和相同，逐 chunk 保留至少需要 `(8,5)`。真实组合必须在执行前逐 backend 检查 `prepared_needs_realloc`，并同样覆盖专用 KV rings 与 CUDA scratch；CUDA 预留可缩回 pool，已有 `dense_pool_hold` 只在对应阶段策略开启时防止该收缩（`llama-context.cpp:1164–1183`、`ggml-cuda.cu:6590–6648`）。

首版建议用同调度器的**有界预热＋严格无增长检查**，先跑 CPU 末层夹具：测两图、在首次状态提交前预留桥接载荷和专家工作区；两图须在稳定放置下分别通过预检，必要时重新建图保护图元数据。增长或布局不兼容发生在提交前时，走原整图或缩批。双调度器可并存两张 prepared 图，但两份 COMPUTE arena 同时驻留，共用 CUDA backend 的 scratch 仍须单独治理；放到后续可选方案。逐 chunk 显式容量上包络可消除顺序敏感性，需扩展 GGML allocator，留作通用化方案。当前 CPU 数据已验证单调度器小图的可行路径；真实轨迹、CUDA scratch、KV 回滚及预算拒绝仍需后续专项验收。

复跑：在隔离树构建目录已有 CPU 共享库时，`c++ -std=c++17 -O0 -Wall -Wextra -Werror -I"$src/engine/src" -I"$src/engine/ggml/include" test-p01-scheduler-preflight.cpp -L"$lib" -lggml-cpu -lggml-base -Wl,-rpath,"$lib" -o <临时程序>`；`$lib` 为 `build-linux-cpu/bin`。固定工具链路径同 P01-19。


### P01-22 · 第十二片：提交前准备跨图激活载荷

独立补丁（本地记录 `benchmarks/wsl-baseline/p01-prefill-payload-preflight.patch`） SHA-256 `efdccbbd91e0fb65d571a6e6fcad25663e61e59d4a1b041425073735e770384b`。`prepare` 只读取生产图的输出元数据，逐张量核对类型、布局、非空和总载荷字节上限；成功后实际分配并初始化载荷内存。上限只覆盖张量数据，调用方统一准入时另计描述符、容器和分配器开销。生产图执行后用 `read_from` 核对所有输出的类型、维度、字节和后端存储，等待 fence 后写入既有空间。载荷只允许成功填充一次，填充前不可恢复到消费图。原 `capture` 将两步组合，保留单步入口和拒绝未分配输入的行为。

新 CPU 夹具（本地记录 `benchmarks/wsl-baseline/test-p01-prefill-payload-preflight.cpp`） 的预算恰足／差一字节、未分配输出、未填充恢复、错误第二输出与重复填充均覆盖。实际图产物中的 F32 激活和 I32 完整有序 Top-6 精确交接。RED（本地记录 `benchmarks/wsl-baseline/p01-prefill-payload-preflight-red.log`） 精确报三处缺 `prepare`；GREEN（本地记录 `benchmarks/wsl-baseline/p01-prefill-payload-preflight-green.log`） 使用 P01-21 的低优先级独立编译方式，同时通过新夹具、单调度器夹具和已有 `test-ssd-prefill-handoff-graph.cpp`。第十二片在临时树从 `p01-prefill-handoff-graph.patch` 回放后与实际头文件字节相同，反向 `git apply --check` 通过。

下一步将载荷预分配接入 DSV4.1 末层小模型的提交边界，验证预算拒绝前后的 KV、索引和可续接输出。累计项目构建和五片回归排在 128K 独占测试后。


### P01-23 · 第十三片：DSV4.1 小模型载荷拒绝后原位重试

测试补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-payload-boundary.patch`） SHA-256 `cc1b0dfa4220946545850eaf76df87ba37ad678dacdb0e68c39fc4fdf3f7f0b3`，加到已有 `test-dsv41-handoff-boundary`。六层 CPU 小模型先实际处理 `[0,9)`。对同一活序列准备 `[9,17)` 的真实 DSV4 内存上下文，`apply_precompute` 后 `seq_pos_max=16`，表明测试经过了元数据写入。用末层 FFN 激活相同类型和尺寸的输出元数据请求载荷，预算设为有效载荷减一字节，`prepare` 拒绝；生产图未提交。调用原事务取消接口后，位置回到 8，完整序列状态与拒绝前逐字节相同。随后同位置请求走正常路径，逐行六路由、logits、序列状态和保存后追加检查全部通过，摘要仍是 `c6d53b3f623ee9f8`。

运行日志（本地记录 `benchmarks/wsl-baseline/p01-dsv41-payload-boundary.log`） SHA-256 `0edf0af670d674754fbeaef6604c34bdfd6ce66e34351690708cda80de60a23b`。128K 占用测试时段，使用 `compile_commands.json` 的原目标编译参数、末尾加 `-O0`，低优先级编译单测试翻译单元到临时目录，按 Ninja 原链接参数和现存八片 CPU 参考库生成独立二进制，实际执行 `--dsv41-handoff-boundary -s 42`。第十三片前向应用产物与实际测试源逐字节相同，反向检查通过。累计构建后用 CTest 同名测试复验。下一片验证生产图真正提交之后的失败边界，明确该路径需要恢复哪些缓冲及拒绝发布的输出。


### P01-24 · 第十四片：真实图写入后清序列并恢复完整检查点

测试补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-postsubmit-restore.patch`） SHA-256 `22e49ed59ef91feddbbacaade16fe8f3dff2a10fa72c46cf2ca9bc024a7c4535`。六层 DSV4.1 CPU 模型对 `[0,17)` 保存完整状态，`n_rs_seq=0`。在同一活上下文实际执行不同的 `[17,25)` 输入并丢弃输出，位置推进到 24，序列化状态已变。尝试 `seq_rm(17,-1)` 遭拒，状态仍保持在已经更新后的内容。随后整序列失效，回读完整检查点，序列回到 16，重新序列化与检查点逐字节一致；再追加原位置 17，所得 logits 和状态与从未执行丢弃批次的参考及新上下文恢复支路均一致，指纹 `c6d53b3f623ee9f8`。

这是提交后状态恢复实验：生产效果由实际的原版 DSV4.1 图写入重现，调用侧故意丢弃输出。`engine/src/inferssd/state-dsv4.cpp:419–462,490–502` 的完整保存含原始 SWA 活跃窗与位置元数据、CSA/HCA/索引缓存及各压缩状态。`PARTIAL_ONLY` 会跳过原始 base 元数据和三类压缩缓存块；当前方案使用完整状态。第一版在极端预算下优先确保错误时失效并允许上层恢复或重放；逐批保存长全量检查点单独计入预算与延迟。

日志（本地记录 `benchmarks/wsl-baseline/p01-dsv41-postsubmit-restore.log`） SHA-256 `ff0da03e668c46626a12ca845867c5c1ef9e908d9fa87ad7902d8aea30448a6f`。同 P01-23 低优先级单测试翻译单元重编、现存隔离 CPU 库实际运行。补丁在前序三片之上正向逐字节重放与现树反向检查均通过，累计标准构建及双图实际失败注入仍排在独占实验之后。


### P01-25 · 第十五片：DSV4.1 末层生产图切点

补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-producer-cut.patch`） SHA-256 `a20b46750db7e976d08bd0cf61e8d05c1ff7a59a2f6d892c005d63553e08f4eb`。独立构图入口在最后一层路由生成后导出七个连续张量：FFN norm、残差、HC pre/post/comb、专家 ID 和权重。完整 Top-6 路由沿用现有 `build_moe_routes`，未改变槽位顺序和归一化。末层专家 FFN、共享 FFN、用户输出行索引和最终 logits 归入后续消费图。默认构造入口保持整图。

六层 CPU 小模型用相同的 `[9,17)` 事务元数据构建整图和生产图。验证七个导出根均连续且有 OUTPUT 标记，实际六槽 ID 的形状为 `[6,8]`；生产图和整图的 **22 个对已分配外部状态张量写入节点**逐个匹配（算子、目标、顺序），并核对末层专家输出节点和用户输出行输入的边界。RED（本地记录 `benchmarks/wsl-baseline/p01-dsv41-producer-red.log`） 报预期缺少导出接口，GREEN（本地记录 `benchmarks/wsl-baseline/p01-dsv41-producer-green.log`） 重新编译 `deepseek41.cpp` 和 `test-llama-archs.cpp`，按仓库链接参数接现有隔离 CPU 参考库，实际运行 `--dsv41-handoff-boundary -s 42`。既有整图恢复、续接指纹仍为 `c6d53b3f623ee9f8`。第十五片落地四文件正向重放与当前隔离树字节相同，反向检查通过。

下一片让消费图接入相同的最后一层 FFN／HC 收尾和输出选择，随后做生产图、消费图分别实际执行以及完整状态／logits 对照。此次验证了真实构图切点、外部状态写入清单及原整图运行；标准累计构建在长任务空闲后补齐。


### P01-26 · 第十六片：两张 DSV4.1 末层图实际执行

补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-consumer-cut.patch`） SHA-256 `280a78f56e3f5656dc4e71d229e190546a63917f176bb7d0707831e455f70501`。消费图按七个导出张量的元数据创建独立输入，将专家 FFN 接到原完整路由执行器，并与整图共享共享专家 FFN、HC 收尾、输出选行和 logits 路径；通过自己的 `out_ids` 与正常 `set_inputs` 选择输出行。消费图不持有 KV 事务；真实构图验证无外部状态写入。

六层 CPU 小模型在 `[9,17)` 实际运行两张图：预先分好两图缓冲和七张量载荷，只在生产图执行前提交一次 KV 元数据；生产完成后捕获并恢复数据，再执行消费图。夹具用两个独立的 CPU 调度器提供清晰的生命周期对照。与原整图相比，**完整 logits 逐字节一致、完整序列状态逐字节一致、48 个末层路由槽顺序一致**。同一夹具还以真实七张量联合预算减一字节触发提交前拒绝和状态取消。所有既有恢复／追加断言通过，固定指纹 `c6d53b3f623ee9f8`。

RED（本地记录 `benchmarks/wsl-baseline/p01-dsv41-consumer-red.log`） 仅报缺消费图构造入口；GREEN（本地记录 `benchmarks/wsl-baseline/p01-dsv41-consumer-green.log`） SHA-256 `7ec68bdf3b391156bf6a53baaa600702154e068cca7d4741cf3f7e104fedb11f`。以仓库参数对两个翻译单元低优先级重编，与现存隔离 CPU 库联接运行该 CTest 对应夹具；逐字节前向重放及现树反向检查通过。下一步将此执行过程接入上下文，完成同调度器生产配置的预检、输出行覆盖和消费失败注入，随后累计标准构建与五片权重消融。


### P01-27 · 第十七片：同一 GGML 调度器的真实双图执行

测试补丁（本地记录 `benchmarks/wsl-baseline/p01-dsv41-shared-sched.patch`） SHA-256 `c76b2433504c89e0726f3d656afe65b52ad8a7bb5aca9a7d139c057eb2ee1d4d`。在同一调度器顺序预留两图，用现有 `ggml_backend_sched_plan_detach` 保留消费图元数据，用 `plan_swap` 在共同计算缓冲中切换。两图绑定均先查逐块额外增长；KV 提交前实测计划往返换位成功。生产图执行后 fence、提取载荷和有序路由，切图后才写消费图自己的输入。切换只保留调度与地址元数据，生产与消费各自的张量内容通过显式载荷传递。

六层 CPU 小模型、`[9,17)`：生产图缓冲需求 **771488 B**，消费图 **672928 B**，共同驻留 **771488 B**，两图绑定和执行期间容量保持。在该夹具中，相对两份计算缓冲容量求和少 672928 B（46.6%）；这个计量不含计划元数据、后端 scratch 和交接载荷。完整 logits、序列状态逐字节同整图，48 个路由槽顺序、既有回退和追加指纹也一致。日志（本地记录 `benchmarks/wsl-baseline/p01-dsv41-shared-sched.log`） SHA-256 `2234907f234193ed8d5f0b7980fb982e04e96183f34890d5e1027be8e4389817`；复跑脚本（本地记录 `benchmarks/wsl-baseline/check-p01-dsv41-boundary.py`） 在固定工具链和现存 CPU 参考库上，使用两个相关翻译单元的原 `compile_commands.json` 与原 Ninja 链接参数执行固定种子；补丁前向逐字节重放及反向检查通过。

接入条件：`engine/ggml/src/ggml-backend.cpp:6538–6549,6620–6627` 要求调度器单 copy、没有活动的权重流与 KV 流计划、计算缓冲无状态，交换时 allocator epoch 相同。CUDA 普通 `COMPUTE` 缓冲会关闭 `init_tensor`（`ggml-cuda.cu:1273–1291`），这是可复用计划的一个源码条件。真实 CUDA 放置、权重流、专用 KV ring 以及上下文现有输出处理仍需按配置实测。下一片以默认关闭的上下文入口验证受支持放置，先在 KV 提交前完成计划、专家执行资源和载荷的预算与检查。


### P01-28 · 第十八片：无副作用的双图计划预检

补丁（本地记录 `benchmarks/wsl-baseline/p01-plan-exchange-check.patch`） SHA-256 `490019cc9950eb4573809a7b04568c1773bf5cb84abc525850b9e6920b87faf6`。新增 `ggml_backend_sched_plan_can_exchange`，对同一调度器的现有绑定与 detached 计划检查双方均已分配、支持换位、allocator epoch 相同。检查和现有 `plan_swap` 共用兼容规则，允许 P01 在提交前检查切换资格而不来回切换计划。实际切换仍在生产图 fence 后执行。

六层 DSV4.1 模型夹具实证：消费图分离、尚未绑定生产图时检查为 false；绑定生产图后为 true。随后直接运行生产图，再切换消费图，计算缓冲仍为 771488 B；完整 logits、序列状态、48 个有序路由槽及后续恢复附加继续通过。RED（本地记录 `benchmarks/wsl-baseline/p01-plan-exchange-red.log`） 为缺少查询接口，GREEN（本地记录 `benchmarks/wsl-baseline/p01-plan-exchange-green.log`） SHA-256 `505d415468002d22201497acc8c0bdaa5ff34fe7cefe143daa667b0134c18088`。现有低优先级 脚本（本地记录 `benchmarks/wsl-baseline/check-p01-dsv41-boundary.py`） 加 `--compile-backend`，重编 `ggml-backend.cpp` 和两条已有翻译单元，并与固定 CPU 参考库联接。第十八片在前序之上正向重放产物逐字节同当前树，现树反向检查通过。下一片接入上下文的容量准入和提交后维护路径。


### P01-29 · 第十九片：`llama_decode` 双图实验入口

补丁（本地记录 `benchmarks/wsl-baseline/p01-context-resident-split.patch`） SHA-256 `8e0aa4cbc645e3d466a9a3f926e8d9911bcfe0e9bad49cab08571aa5394496f2`。`INFERSSD_P01_SPLIT=1` 启用隔离实验路径；范围为 DSV4.1 单序列、多行 token Prefill、单输出行、CPU/主机加速后端及驻留模型。按实际后端逐一核对已保留计算缓冲和 chunk 重分配标记；在原 KV 提交点之前预分配跨图载荷、绑定两图并检查计划兼容性。提交前不满足容量/计划条件时由同一事务继续整图；提交后执行或切换失败经现有图清理、序列失效与恢复边界处理。消费图结果仅用于本次返回，普通图缓存不会将其误作整图复用。

固定六层 DSV4.1 CPU 小模型跑真实 `llama_decode` 开关对照。初始 RED（本地记录 `benchmarks/wsl-baseline/p01-context-split-red.log`） 两臂指纹相同但没有切图事件；门槛诊断（本地记录 `benchmarks/wsl-baseline/p01-context-split-gates.log`） 证实本机 CPU 上下文含两个后端，先前单后端条件拒绝所有测试批。按主机缓冲及 CPU/ACCEL 类型检查后，GREEN（本地记录 `benchmarks/wsl-baseline/p01-context-split-green.log`） 关档 0 次、开启档提交 5 次（9、9、8、8、8 token），两档状态／logits／逐行路由／恢复后追加的指纹均为 `c6d53b3f623ee9f8`。日志 SHA-256 `4af27eaa0036e07469707cd31bcd30b78d90060b1c13268128013cb26cf37c70`。复跑（本地记录 `benchmarks/wsl-baseline/check-p01-dsv41-boundary.py`） 用 `--context-split`，低优先级按原参数重编 backend/context/model/test 四单元并使用现存隔离 CPU 库。前向补丁与当前源逐字节一致，反向检查通过。

下一片将提交后失败注入接到该上下文入口，并向管理式 SSD 专家路径扩展：先按实际放置核对双图工作区、路由遥测、主机预算票据和输出行数。累计标准构建、CUDA、五片权重 A/B 和性能尚待其后验证。


### P01-30 · 第二十片：`llama_decode` 消费图真实取消与恢复

测试与诊断补丁（本地记录 `benchmarks/wsl-baseline/p01-context-consumer-abort.patch`） SHA-256 `29a6842807b55b6d7834f850811725a182382695a0306bd58c3c933a35b00e88`。在六层 CPU 小模型中恢复位置 16 的完整检查点，向 `[17,25)` 加入 8 个替代 token。用实际 GGML eval 回调在末层专家节点已经执行、输出 logits 节点尚未开始时返回取消。回调读到位置 24；上下文日志确认实际在消费图中断。`llama_decode` 返回 2，原序列被清除。复载完整检查点后，状态逐字节精确，再追加与参考相同的 token，logits 和状态均匹配。

RED（本地记录 `benchmarks/wsl-baseline/p01-context-consumer-abort-red.log`） 行为断言已通过但缺少可判定的消费阶段诊断；GREEN（本地记录 `benchmarks/wsl-baseline/p01-context-consumer-abort-green.log`） 对照确认只在开启档出现一次 `consumer aborted rows=8`，正常提交仍为 5 次，关档无该事件，两档固化指纹 `c6d53b3f623ee9f8`。GREEN SHA-256 `70ced2c3968631175a0142e9e565783120d8dd5e2e2233cc486dea1ea96ae087`。沿用 `check-p01-dsv41-boundary.py <build> --context-split` 实跑真实入口；补丁正向字节比对与反向检查通过。下一步接入受管理的 SSD 资源预算和实际路由遥测，再做五片权重对照。


### P01-31 · 第二十一片：SSD 管理式预算前的共享缓冲检查

补丁（本地记录 `benchmarks/wsl-baseline/p01-managed-arena-guard.patch`） SHA-256 `2a0a7a9ebb8dd5ccc49cc29ecb2b489d4c3ee8ce79703baa47b79e671c8f2847`。新增 `ggml_backend_sched_prepared_can_share_arena`，核对 prepared 图身份、各 backend 无 chunk 重新分配、单 copy、计算缓冲无状态，以及当前没有活动权重流/KV 计划。计算缓冲条件与计划分离/切换共用源码检查。管理式 `reserve_compute_graph` 收到后续消费图描述时，在主机预算票据和专家工作区申请之前调用该检查；拒绝时复位准备状态。驻留端到端入口同步使用该检查。

实际六层小模型新增断言：未准备、首次需要分配、传另一图的 prepared 检查均拒绝；预热后两图均可共用原缓冲。固定真实 `llama_decode` 开关对照依然 0/5 次正常提交，消费图取消和完整恢复通过，指纹 `c6d53b3f623ee9f8`。RED（本地记录 `benchmarks/wsl-baseline/p01-managed-arena-guard-red.log`） 为缺少接口，GREEN（本地记录 `benchmarks/wsl-baseline/p01-managed-arena-guard-green.log`） SHA-256 `d9ae717b9249aebab79474aa08eeb814b1d54c498b7860ab04ea38a248a55961`。用现有 `--context-split` 脚本低优先级重编并运行，五文件前向字节比对与反向检查通过。下一片让 SSD 受管理调用方携带消费图描述实际申请工作区，并用合成 GGUF 核对真实专家运行事件；五片模型另做串行验收。


### P01-32 · 第二十二片：真实受管理 SSD 专家的小型 GGUF 基线

测试补丁（本地记录 `benchmarks/wsl-baseline/p01-managed-fixture-baseline.patch`） SHA-256 `a9fbfa6e481b40250f8336b4b889d0de639d9295e9d50877831a3084bc72de0e`。固定六层八专家 DSV4.1、seed 42，使用仓库量化器生成临时 Q8_0 GGUF，同一文件作为映射模型与 CPU 专家来源，延迟加载专家，VRAM/预取/前瞻关闭。`llama_ssd_prefill_phase` 以 `(17,17)` 开始，实际跑 9＋8 个 Prefill token，结束阶段后再追加一个 token。正式层事件逐层、逐批完整核对；每行六个合法且互异的路由 ID、相应权重位、位置 0/9 及末态均检查。

实测（本地记录 `benchmarks/wsl-baseline/p01-managed-fixture-baseline.log`）：**12** 条 Prefill 层事件、**612** 个完整 Top-6 槽、**6** 条成功 Decode 层事件，Prefill 专家读 **134676480 B**；首次 `workspace` 为 9 行×6 槽、162144 B，结束释放。Q8_0 基线指纹 `156efa744cca40ca` 来自三个输出 logits、完整状态及有序路由 ID/权重位；驻留 F32 旧指纹为 `c6d53b3f623ee9f8`。日志 SHA-256 `04215d62235d19188a28adda67997b108b1b9ff7b840024b1cac0b00467560f1`。

初次 F32（本地记录 `benchmarks/wsl-baseline/p01-managed-fixture-f32-red.log`） 被运行时格式检查拒绝；Q8_0 批宽诊断（本地记录 `benchmarks/wsl-baseline/p01-managed-fixture-width-red.log`） 核实阶段接口末参数是实际需 Prefill 的 token 数，误填 `1` 使选宽为 1。正确复跑环境 `INFERSSD_P01_SSD_FIXTURE=1 INFERSSD_P01_SPLIT=0 INFERSSD_DEBUG=routes`，现有 `check-p01-dsv41-boundary.py <build> --compile-backend`。临时模型与遥测由夹具清理，源码补丁正向逐字节重放和反向检查通过。下一片在同夹具内接入受管理双图，并以这份基线逐位验收。

### P01-33 · 受管理 CPU SSD 路径实际提交生产图与消费图（第 23 片）

补丁 `benchmarks/wsl-baseline/p01-context-managed-split.patch`，SHA-256 `4573c693664ab51079abc0c7b6b77d04deb1617696364f7941b126a6646ba19e`。只修改 `engine/src/llama-context.cpp`（+82/−11）。从固定版本同时依次回放前 22 片和本片，前向应用产物与现树逐字节相同，反向 `git apply -R --check` 通过。

- 实际路径：`process_dsv41_prefill_split` 在 `INFERSSD_P01_SPLIT=1`、受管理 CPU/ACCEL 主机工作区、decoder 单序列、多行、单位置维、恰好一行输出时启用。预热原生生产图，分别准入/绑定生产图和消费图，比较逐 chunk 兼容性；同一组内共用 route stamp，生产图提交真实状态，消费图从持有载荷读回并保留输出所有者。桥接载荷记入 `primary().take_room`；保留阶段回调；两个图的主机 gather 字节采用保守和。
- 红测 `p01-managed-split-red.log`：两档最终指纹都为 `156efa744cca40ca`，但 `expected managed commits for both fixture batches: [[], []]`，证实仅比较结果会把走同一原生路径误判为通过。
- 绿测 `p01-managed-split-green.log`（SHA-256 `0628460c5727154f34590e1efbed731fb49f6a82e739926b05991e60d2dfca8d`，退出 0）：开启档实际提交 `rows=9 managed=1` 和 `rows=8 managed=1`，关闭档无切图提交。两档均为 12 条 Prefill 层事件、612 个 Top-6 路由槽、6 条 Decode 层事件、134676480 B Prefill 专家读取；首批工作区 162144 B 并释放。三个完整 logits、完整状态及逐层路由 ID 和权重位的合并指纹相同：`156efa744cca40ca`。驻留 CPU 对照仍为 `c6d53b3f623ee9f8`；驻留消费取消（`rows=8`）、清序列、检查点恢复和追加验证通过。
- 口径：seed 42 六层八专家 DSV4.1，小型 Q8_0 GGUF 使用仓库量化器，实际延迟专家 SSD 路径，两批 9+8 后追加 1 token；预取、前瞻、VRAM 缓存关闭。使用隔离 CPU 参考库加四个翻译单元 `-O0` 局部重编。复跑复用 `check-p01-dsv41-boundary.py <build-linux-cpu> --context-split`，环境含 `INFERSSD_P01_SSD_FIXTURE=1 INFERSSD_DEBUG=routes`。
- 范围：本片落地单微批末层双图执行。跨微批聚合、多/零输出、真实 SSD 取消、CUDA 工作区、累计标准构建和五片 IQ1_S 实机对照均另设门槛。下一片优先做长文中间微批的零输出路径，必须确认路由及后续状态与原生整图一致。

### P01-34 · 受管理 CPU SSD 双图支持零输出微批（第 24 片）

`benchmarks/wsl-baseline/p01-context-zero-output.patch`，SHA-256 `e83013a2ab7a0246c845193f71c0d6eaeda811d47232e094ff2fa97d71ad68a9`（2 文件 +22/−8）。从固定源码重放前 23 片涉及两文件的改动，通过本片前向检查/应用，结果与现树逐字节一致，现树反向检查通过。复跑脚本 `check-p01-dsv41-boundary.py` SHA-256 `c20fc31daef32b5afef4b3c37fd3759930c482670647e624146966ea54b20198`。

- 依赖：`build_inp_out_ids()` 按 `n_outputs` 创建行索引张量；当批内无输出标志时 `set_input` 不写索引。DSV4.1 的 `finish_logits` 在完整末层 FFN 之后筛输出行。上下文仍构造并提交零输出图。本片只把同一实验入口放宽至 0 或 1 个输出，沿用整批路由、位置信息及消费图拓扑，不把零输出等价为跳过末层。
- 红测 `p01-zero-output-red.log`（SHA-256 `e17115a747ff72434fe341ef785ae2d61b233b4ed580e942ed95988e2d69bd20`，退出 1）：关闭档和原开启档摘要 `b654d7bef645e3f9` 相同，但开启档仅实际切分第二批（`[[], ['8']]`）。红测同时确证原版在零输出首批仍执行全六层专家。
- 绿测 `p01-zero-output-green.log`（SHA-256 `9f381e855417ebfc4485940757437ee5cb2c452a8d7b6d946b0bd498b5a9b9b7`，退出 0）：开档实际提交 `(rows,outputs)=(9,0),(8,1)`，关档无提交。首批位置 8 检查点 24,700 B；它与后续两次完整 logits、最终序列状态和逐层 Top-6 路由 ID/权重位合并指纹均为 `b654d7bef645e3f9`。两档同为 12 条 Prefill 专家层事件、612 个路由槽、6 条 Decode 层事件及 134676480 B Prefill 专家读。
- 单输出回归 `p01-single-output-green.log`（SHA-256 `318aab1fbb7caf20cf6e13bea6b070d60d55adc561812706e297e7b123174708`，退出 0）：开档实际提交 `(9,1),(8,1)`，受管理档原指纹 `156efa744cca40ca`，驻留 CPU 原指纹 `c6d53b3f623ee9f8`。驻留消费取消和恢复验证同样通过。
- 复跑：沿用上一节 seed 42、六层八专家、Q8_0 实际 CPU SSD 夹具及四翻译单元局部编译；在 `--context-split` 后加 `--zero-output`，单输出回归省略。下一门槛：多输出采用非连续行标记，比较每行和输出索引映射；累计标准构建、真实 IQ1_S 和多批复用性能待验。

### P01-35 · 受管理 CPU SSD 双图支持非连续多输出（第 25 片）

补丁 `benchmarks/wsl-baseline/p01-context-multi-output.patch`，SHA-256 `9839c7947152e4a92e7c59175afd7262d43e9a28ff6fa581e84e4397a674b5be`（2 文件 +35/−3）。以固定源码回放前 24 片相关文件，应用本片后与现树逐字节相同，反向检查通过。复跑 `check-p01-dsv41-boundary.py` SHA-256 `0adab33d01ea5bd518178d5478e91c7a9d8c75e63c2482ad0efb05df3b68b945`。

- `process_dsv41_prefill_split` 将原 `n_outputs <= 1` 的限制改为 `n_outputs <= ubatch.n_tokens`。沿用消费图的原生 `build_inp_out_ids`、`set_input` 和上下文输出拷贝/索引路径。首个 9 行微批只选局部位置 1、4、7；每行 128 个 logits，三行内容互异。逐行断言原位置、连续缓冲偏移、负索引 `-3/-2/-1` 指向同一行；将三行完整数据、首批检查点、第二批/追加 token 的完整 logits、末尾完整状态和逐层路由 ID/权重位纳入同一个摘要。
- 红测 `p01-multi-output-red.log`（SHA-256 `df97b0bbb916cde667939000592065cb604f1eb7c519c34791ad7dbe5b4e2960`）：两档能通过行映射和跨档摘要，原开启档只切分 8 行单输出批次（`[[], ['8']]`），故测试按预期退出 1。
- 绿测 `p01-nonconsecutive-multi-output-green.log`（SHA-256 `db2d62d89acabb3e06eac10de1f7b9415a25b07ec34c587f9aeac5e60790ed7e`，退出 0）：开启档确实提交 `(rows,outputs)=(9,3),(8,1)`，关闭档无提交，两档摘要同为 `9c1f2b3558d86036`。两档同为 12 条 Prefill 层事件、612 个 Top-6 路由槽、6 条 Decode 层事件、134676480 B Prefill 专家读取。
- 同版 0/1 输出复验退出 0，摘要保持 `b654d7bef645e3f9` / `156efa744cca40ca`，日志 `p01-nonconsecutive-zero-output-green.log` / `p01-nonconsecutive-single-output-green.log`。三次驻留 CPU 指纹均为 `c6d53b3f623ee9f8`，驻留取消恢复继续通过。
- 复跑环境同 P01-33，调用 `--context-split --multi-output`；证据为 seed 42 Q8_0 实际 CPU SSD 路径、四翻译单元局部重编。满行输出、更宽规模、真实 SSD 消费取消、累计标准构建和五片 IQ1_S 仍各需验证。下一项先明确 SSD 消费取消后的状态/额度清理和可重放行为，然后进入累计验收。

### P01-36 · 受管理 SSD 消费图取消与同阶段重放（第 26 片）

补丁 `benchmarks/wsl-baseline/p01-context-managed-consumer-abort.patch`，SHA-256 `9cea947ab0ee610dc28cf5261cd63f70e668f1cd43e39eeeea61d34ce5b12bf0`（两文件 +77/−14）。固定版回放前 25 片相关文件，前向应用产物与隔离现树逐字节相同，反向检查通过。复跑脚本 SHA-256 `2a82387f9376335fad8b669e4b0ca1b7b16a167e70f24e44d7d47ad8c05c796c`。

- 夹具：seed 42，六层八专家 Q8_0、实际 SSD 延迟专家、预取/前瞻/VRAM 缓存关闭。提交 9 行并保存序列；第二批 `[9,17)` 在末层 `l_last` 完成回调返回 false（已经写到位置 16、尚未执行输出头）。断言返回 2、序列失效；在同一上下文恢复完整检查点并确认序列化字节相同，原 Prefill 阶段重放同批，再转 Decode 追加一行。取消批各层路由 ID 和权重位与重放直接逐位比较，取消读量与正常路径读量分开。
- 红测 `p01-managed-consumer-abort-red.log`（SHA-256 `f899149c40ecf4a026531009750d591bbe60de78726c270331ac17316f135ef9`）：取消和恢复可执行，但测试明确报 `managed consumer did not release workspace before returning: []`。旧逻辑在阶段准入后解除了失败清理标志，使 CPU 专家工作区一直保留到阶段关闭。
- 修正：受管理双图一旦进入执行，失败清理 guard 同步/重置 scheduler 后归还专家工作区和 pass；成功保留阶段工作区。实际形状 Prefill 遇到双图执行失败时重新设置准入标志，让后续批或重放重新申请。桥接 payload 按局部对象生命周期释放，pending allocation ticket 的 `commit` 语义保持不变。
- 绿测 `p01-managed-consumer-abort-green.log`（SHA-256 `7907290f02ee8b7fa2a748370f4b39f343d45b01ce375f04ecb2da4321d303b1`，退出 0）：取消返回前释放 **162144 B** 专家工作区，同阶段重放重新准入 **144128 B**；六层取消路由与重放位同。有效两批和原生对照同为 612 个 Top-6 槽、134676480 B 专家读、六条 Decode 层事件；检查点、logits、状态和有效路由合并摘要 `5930a39dff5a9ca8`。非连续多输出回归 `p01-managed-multi-output-green.log`（退出 0）保持 `9c1f2b3558d86036`，驻留 CPU 取消恢复继续通过。
- 复验沿用 P01-33 局部构建方式，脚本调用 `--context-split --consumer-abort`。当前覆盖 CPU 专家工作区实测；后续累计标准构建、真实五片 IQ1_S 和 GPU 相关额度另行核验。

### P01-37 · 第 26 片累计标准交付验收

补丁清单 `benchmarks/wsl-baseline/p01-26-patch-manifest.json`（SHA-256 `70890a22d4ae665016f4ed37cd0a23bcfacf8130c051156b28f85ea18e541e1a`）固定基线 `7da63328aa6d46462cc29ca2a6101402dca167dc`、26 片的顺序及 SHA-256、累计涉及的 25 个文件的最终 SHA-256。在 WSL ext4 临时树逐片 `git apply --check` 后应用，涉及的 25 个文件与开发树完全一致；倒序反向应用后与固定原版逐字节一致。校验范围为补丁涉及的路径。

Release 验收在隔离树 `p01-route-audit/build-linux-cpu` 启动，已有配置 `CMAKE_BUILD_TYPE=Release GGML_CUDA=OFF LLAMA_SSD_STORE=ON`，WSL `MemAvailable` 约 24.93 GB，启动时零换页。活跃长请求保持运行；构建 `nice -n 18`、`--parallel 1`。日志 `benchmarks/wsl-baseline/p01-26-standard-release.log`，初次观察编译进度为 44/259，完整退出和 CTest 结果另行归档。

```bash
w=/home/user/ds1214-lab
l=/workspace/research/benchmarks/wsl-baseline
b="$w/p01-route-audit/build-linux-cpu"
export PATH="$w/toolroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$w/toolroot/usr/lib"
ulimit -c 0
nice -n 18 cmake --build "$b" --target test-llama-archs test-ssd-prefill-handoff test-ssd-prefill-handoff-graph test-ssd-cpu-prefill --parallel 1
export LD_LIBRARY_PATH="$b/bin:$w/toolroot/usr/lib"
nice -n 18 ctest --test-dir "$b" -V -R '^(test-dsv41-handoff-boundary|ssd_prefill_handoff(_graph)?|ssd_cpu_prefill(_registered)?)$'
export INFERSSD_P01_SSD_FIXTURE=1 INFERSSD_DEBUG=routes
nice -n 18 python -B "$l/check-p01-dsv41-boundary.py" "$b" --built-test --context-split --consumer-abort
```

最后一个命令使用 CMake 标准产物，不重编替换翻译单元；同样可替换成 `--zero-output`、`--multi-output` 或省略变体参数验证单输出。脚本 SHA-256 `355bda9d63d2e6ea36f62cbe033718bfd31431a870d7b833a5b753612f601dd3`。

### P01-38 · 五片 17→64 严格对照的离线验收器

新增 `benchmarks/wsl-baseline/verify-p01-real-split.py`（SHA-256 `a1fbd7e20e6e95145762acf5ea1182b9efd193586c33c3ae4cd4c2ae81d62baf`）。固定已验证的完整权重 17→64 请求及请求 SHA，复用 `verify-p02-real-parity.py` 对 40 Prefill 层和 2520 Decode 层的输出/专家请求/读量检查。额外门槛：两臂同二进制、设置和 `INFERSSD_DEBUG=trace,routes`；关闭臂零条切图提交，开启臂恰好一条 `rows=17 managed=1 outputs=1`；40 层的位置、序列、批次世代一致、4080 个合法 Top-6 项；每一步输出对应一行完整 F32 logits 并比较原始字节 SHA-256；`/slots/0?action=save` 的序列检查点比较完整文件 SHA-256。槽位文件预期含 17 个输入和已经执行的 63 个生成 token，保存回执要报告真实写入字节。

已用真实历史配对核查：旧验收器通过；新验收器正确拒绝缺少启动取证配置和实际切图提交的历史文件。临时合成夹具验证了 40 层路由、64 行完整 logits、切图事件及状态文件的正例，并拒绝末行缺失、重复专家 ID 和跨层 KV 世代不一致。验收器目前处于离线验证阶段。五片运行须等待当前 128K 独占完成，并用累计标准产物单独建立串行配对；带 trace 的两臂用于正确性比较。

### P01-39 · 五片同二进制串行验收启动器

`benchmarks/wsl-baseline/run-p01-real-split.sh`（SHA-256 `2e39c6b8aa147f56cc65219a70d176197f0265a1b47967880be84e62959c41bf`）。`--check` 仅核对固定请求/专家设置和五个本地分片路径，展示 CPU 参数。正式执行先取得与 128K 共用的推理锁，再检查没有在跑的服务、WSL `MemAvailable >= 12 GiB`、D 盘可用 `>= 8 GiB` 和本地二进制依赖。两臂同一 Release 二进制和 8 CPU 线程，B=U=128，无缓存/预取；串行重启，唯一变更为 `INFERSSD_P01_SPLIT=0/1`。只绑定本地回环地址 18197，记录请求响应、进程资源和无代理槽位保存回执；输出根目录 `p01-split-real-*` 自动交给 P01-38 验收。3 GiB 来宾内存安全线作用于本次启动的服务。

已实查 `bash -n`、`--check`（请求/设置 SHA 完整匹配、精准解析五分片绝对路径）。现有 128K 独占运行时正式入口实测返回 73、无新运行目录。真实两臂待锁释放；CPU Release 正在构建，标准 5 项 CTest 后单独完成 `cmake --build ... --target inferssd-server --parallel 1`，再运行启动器。

### P01-40 · 128K 真路由留出复验：U128/G512 的节省与单层门槛

使用首轮 64K `cuda-retrieval65536-20261215T174551Z-BGXDHC` 和目前的 128K `cuda-retrieval131072-20261215T201912Z-SoqyAn`。设置文件哈希相同、各自固定原路由和 VRAM 命中；不同长度请求只按相同绝对位置和实际 U128 对照。两个窗口 `[46720,55680)`（70×128）和 `[55680,61824)`（48×128），每臂共 4720 条已完成层事件。五片 GGUF 4 KiB 对齐读量逐层逐批严格恢复到日志，候选由 Python 集合和整数位图两种实现独立算并集并逐档核对。配对事件和五片元数据分别固化 SHA。

| 窗口 | 原 128K 冷读 | G256 节省 | G512 节省 | G1024 节省 | G2048 节省 | G512 单层峰值 |
|---|---:|---:|---:|---:|---:|---:|
| 46,720–55,680 | 1864.13 GB | 41.44% | 65.14% | 79.71% | 87.80% | 1.446 GiB |
| 55,680–61,824 | 1278.53 GB | 41.66% | 66.04% | 80.35% | 89.12% | 1.429 GiB |

对应 64K 的 G512 是 65.16% 和 65.91%（分别相差 −0.02 与 +0.13 个百分点）。128K 两窗 G512 合计由 3.143 TB 降至 1.084 TB；单层峰值是冷权重读量对应的暂存规模，预算另外纳入已驻留权重、双缓冲、激活和执行工作区。该回放不改变各层宽度，未启用非对称裁剪。

时间口径：128K 两窗专家计时等盘 224.242／153.814 s，计算 376.706／258.198 s。以每层 `原等盘 × 本层读字节降幅` 作条件模型，G512 可抵扣 146.002／101.550 s 的专家等盘；若只改末层，分别为 **4.847／3.385 s**，第一阶段末层原型优先验证读量和数值，而非用整网投影要求其吞吐。G256→512 的条件收益增量约 53.14／37.52 s；512→1024 约 32.70／22.03 s。性能验收仍要实测额外激活搬运、同步与批内计算，因为等盘不一定与字节线性，且此表没有捕捉跨层关键路径或请求全程墙钟。

归档：`benchmarks/wsl-baseline/replay-p01-u128-holdout.py`（`4f0f3d229387120c4fa7f5ff55e1dde4a67b8041c5f728e72e6c6579ddb4c496`）；结果 `p01-u128-holdout-46720-55680.json`（`eed82163727b171cd8b3d8ac73aacd179d2270c86f1e6d0b35b001529bb83606`）及 `p01-u128-holdout-55680-61824.json`（`9710221e1f575a3bda7df3c4cea01ff9c95b34afc2e892efac0d73c44cfa3615`）。复跑参数为研究根目录、64K 运行目录、128K 运行目录、窗口起止位置。

### P03-续 · Decode 区间的免改源码 Nsight 控制已验证

固定原生 7da63328 的源码中未找到 `cudaProfilerStart/Stop` 调用。改从工具会话边界控制采集：`nsys launch --session-new=<唯一会话> --trace=<通道> <进程>` 先启动进程；从另一命令 `nsys start --session=<会话> --capture-range=none --sample=none --cpuctxsw=none --discard-environment=true --export=sqlite --output=<前缀>`；结束窗口后 `nsys stop --session=<会话>` 生成报告，再用 `nsys shutdown --session=<会话> --kill=none` 关闭采集会话。需给目标自己的正常退出路径。`--capture-range=cudaProfilerApi` 留给将来确有进程内标记的专用夹具。

本机 Nsight Systems 2026.6.1.251 已用 CPU-only `--trace=osrt` 夹具实测。目标以临时文件握手：启动后等待采集开始，再执行两个短睡眠；采集停止后目标退出。`.nsys-rep` 和 `.sqlite` 导出成功，SQLite `quick_check=ok`、`OSRT_API` 实测 **23 条**。日志 `benchmarks/wsl-baseline/p03-nsys-interactive-control-smoke.log`，SHA-256 `8e69196e7b7df078d2f908891991b6a3309f8a8f67d87e85b13e24ce581353de`；会话和临时报告已清理。此证据覆盖本机外部命令启动/截断/导出链；CUDA 核采集仍待独占窗口。

模型下一门槛：复用 P04 同槽增量路径，先在 8K 冷算一次直至首输出，并验证后续相同前缀实际命中；外部 start/stop 包裹同槽短续写（或固定 token 对照），把首个可能重算的提示行与随后实际 Decode 分开报，逐步核对位置、输出和路由。三档独立归档：无诊断、`INFERSSD_DEBUG=profile`、同 profile 加 `--trace=cuda`；比较附加干扰与资源状态后才使用 GPU 时间线。计算活跃时间取 GPU 区间并集；跨流并行不相加；按 kernel 名只给可靠类别，矩阵乘和索引的歧义用明确图节点或额外标记再分。目标是拆分已测长历史非专家增量，先验证工具链与口径，再扩大到 32K/64K。

### P01-41 · 第 26 片累计 Release 与四档真实 SSD 小模型对照通过

标准 CMake/Ninja CPU Release 累计构建 **259 步**，低优先级单编译进程任务耗时 590.645 s、退出 0。标准 CTest **5/5**：`ssd_prefill_handoff`、`ssd_prefill_handoff_graph`、`ssd_cpu_prefill`、`ssd_cpu_prefill_registered`、`test-dsv41-handoff-boundary`；实际 CTest 墙钟 4.88 s。日志 `benchmarks/wsl-baseline/p01-26-standard-release.log`（SHA-256 `0478b1beb5d17e305d6b8d8c2eb02fdf7f048b21686454e3afcf24c18727d884`）。

对同一标准 `bin/test-llama-archs` 顺序跑 `--built-test --context-split` 的四个 seed 42 Q8_0 实际 CPU SSD 变体，全部退出 0。开关对照每档均保留 12 Prefill 层、612 个 Top-6 槽、6 Decode 层和 134676480 B 有效 Prefill 专家读取。

| 变体 | 开启档实际提交 `(行数, 输出数)` | 开关一致摘要 | 日志后缀（`p01-26-standard-*`） |
|---|---|---|---|
| 单输出 | `(9,1),(8,1)` | `156efa744cca40ca` | `single-output.log` |
| 零输出 | `(9,0),(8,1)` | `b654d7bef645e3f9` | `zero-output.log` |
| 非连续三输出 | `(9,3),(8,1)` | `9c1f2b3558d86036` | `multi-output.log` |
| 取消后恢复 | `(9,1),(8,1)`，另有一次中止 | `5930a39dff5a9ca8` | `consumer-abort.log` |

受管理取消的 CPU 工作区归还 **162144 B**，重放重新准入 **144128 B**；驻留 CPU 原摘要 `c6d53b3f623ee9f8`。产物 SHA-256：`test-llama-archs` `7707ad3ba22f3b59b78e49f435d7d3ed5d4bce42421b34c0f76f9c14890311f8`；`libllama.so.0` `995517469baed5bd1adc5529708e6ca219f228fcd8812226d8fc0c17f64a55d5`；`libggml.so.0` `dbda3fb08bf50c5dfc38b5e641b0e7d0fba6222661f1b8a9b71df8cc7612b4c5`。下一阶段构建累计服务目标 `inferssd-server`，再按 P01-39 等待共享锁空闲跑真五片。

### P01-42 · 累计标准服务二进制和运行依赖已固定

隔离 CPU Release 的 `cmake --build ... --target inferssd-server --parallel 1` 任务 214.568 s、退出 0。已复验 `libllama.so.0` / `libggml.so.0` 与 P01-41 四档夹具产物 SHA 相同。`ldd -r` 核验六个 llama/ggml/mtmd 推理动态库来自同一个 `build-linux-cpu/bin`，无缺失或未定义符号；`--version` 正常返回 GNU 16.2.1 / Linux x86_64。服务可执行文件 SHA-256 `e8a736332682132a770d953e4c142714f3a129628e33c1a2f36cc3fcb912b3e1` 与早期服务相同，累计改动的真实身份以库和补丁一起认定。

证据文件均在 `benchmarks/wsl-baseline/`：`p01-26-standard-server-build.log`（`f70c40b6cb835fa0309590a38217f788b54e36f46b62c3a5f0ead25ad55ff726`）、`p01-26-standard-server.ldd`（`a1451b01e85f5dfe5983a4fa3995fd9418ff662dd1040cf7e070e8bdfc24eb97`）、`p01-26-standard-server.sha256`（`aa2c167b2833fe6aa6af5d44ca06de74d73f22c97820393df4a7d092591f53c1`）。启动器 `run-p01-real-split.sh` 新 SHA `f1a25466dd7f798d83588cc14867e90f196d92276ec6f96b8b2f17a1535b3d85`；`--check-build` 只读验证七个文件哈希和实际链接，正式配对启动前固定此清单、两臂退出后重新校验。已实测正向预检 6 库均找到；临时副本改错清单第一位即退出 1；持锁正式入口仍退出 73 且无新运行目录。真五片对照等待到途 128K 结束。

### P01-43 · 真五片对照已排入同一硬件独占队列

启动器 `run-p01-real-split.sh` 新 SHA-256 `c69c6e50d08d64f225522e17a662b238ccfc7e824539f3f23f2d13e9e987c017`。显式 `--wait-lock` 在同一个 `d02-cuda-factorial.lock` 句柄上等待至多 10,800 s，再做标准二进制、可用内存和空间校验。默认入口仍即时拒绝占用锁。实际持锁时测试：默认退出 73；排队入口保持等待，被隔离测试的 3 s 外层期限结束（预期 124）；两者均未创建模型运行目录。

真实接力任务 `本地作业` 已启动，队列日志 `benchmarks/wsl-baseline/p01-split-queued-20261215T212830Z.log`。共享锁释放后顺序运行关闭/开启档、再验收并写入 `p01-split-real-*/verified.json`。若超时或校验不通过，以退出码和档案为准。等待期间可继续轻量源码研究和离线实验。

### P01-44 · 末层跨微批交接的布局与精确内存准入

固定 P01-26 没有改变：`models/deepseek41.cpp:1455–1466` 现有生产图输出 `norm / residual / pre / post / comb / ids / weights`，非连续视图先 `ggml_cont`，然后固定为图输出；`ssd/prefill-handoff-tensors.h:36–81` 在同步后复制完整字节，恢复要求形状相同、输入非 view 且不复用目标地址，因此目前不能直接把多个 U 写入同一更宽消费图。1214 元数据采用 `deepseek41.hyper_connection.count`（4），对应 `D=5120, K=6`；`deepseek41.hc_mult` 是另一路布局的别名。

| 张量 | GGML 形状（第一维连续） | 类型 | B/行 |
|---|---|---|---:|
| norm | `[D,U]` | F32 | 20480 |
| residual | `[D,H,U]` | F32 | 81920 |
| pre、post | `[H,U]` | 各 F32 | 各 16 |
| comb | `[H,H,U]` | F32 | 64 |
| ids | `[K,U]` | I32 | 24 |
| weights | `[1,K,U]` | F32 | 24 |

布局：在 GGML `ne[0]` 最快的前提下，token 是唯一下标增长的末主轴，因此每张量可用 `base[t] + prefix_rows·row_bytes[t]` 分段直写，没有必要先分配整份 U 的独立主机载荷再拼。byte 粒度只复制，不做浮点运算或重排。输出位置用 `prefix_rows + local_output_index` 积累，零输出微批仍要记录 KV 写入及 Top-6；恢复位置和输出 ID 要绑定源块。合成 `5+7+3` 的标记测试对七种 shape 用两种索引构造逐字节对照，映射 `[∅,(0,2,6),(1)] → [5,7,11,13]` 全部通过。

每行满载 `4[D(1+H)+2H+H²+2K]=102544 B`。G512 共 **52,502,528 B（50.070 MiB）**，其中 residual 占约 79.89%；G1024/2048 为 100.141/200.281 MiB。路由专家子图只需 `norm+ids+weights`，G512 是 **10,510,336 B（10.023 MiB）**，加该子图的全行 F32 结果 **10 MiB**。其余 HC/共享专家数据若保持逐微批 epilogue 仍需各自持有；20.023 MiB 不是完整方案预算。一次保留七张量主机缓冲加一份同形消费输入是约 100.14 MiB，额外 GPU/CPU scratch、量化内核、在途 I/O、专家权重和调度均另算。

下一片最小实现建议：独立 CPU 图夹具验证 `U1+U2` 变宽载荷直写和逐块索引，先用一份全七张量接力；KV 历史依原 U 顺序提交，所有 producer 完成前预检整组额度。消费分片路由跟踪应保留每个源块的位置戳。首轮保留原算子执行顺序；以后比较固定 `B=U`、纯权重复用 `G` 与宽 `B` 专家内核，后者需重新验收量化输入、低位内核归约、全部输出位和未来状态。G512 暂存建议使用 P01-40 真实冷专家峰值再叠加上述工作集，禁止在已提交 producer 后把失败当作未写入而盲目整图重试。

模型元数据+合成布局工具 `benchmarks/wsl-baseline/check-p01-grouped-layout.py`（SHA-256 `71ea7c75b17b25d758c0106a165f2331657f5c91b740ac952678dcb14712be12`），结果 `p01-grouped-layout-1214.json`（`e780d889af5bd313eacf3459ebf0c20acf9aaab579e0cc8e249c6a0cee488729`）；命令只需传入 `cpu-facts-20261215T132634Z.json`。

### P01-45 · 隔离 GGML CPU 图的七张量异宽接力通过

原型 `benchmarks/wsl-baseline/p01-grouped-payload-prototype.h`（SHA-256 `b40496b33843d23132c83ca6afd893d238f420490411c6d66eb3bdfe961c1f7f`）和夹具 `test-p01-grouped-payload.cpp`（`8187a38bbcf18c18ffdaf2d70da000498b92e85f7e8843b9ebb211b8ae2913d9`）。排队的 P01-26 使用的 `inferssd-server` / `libllama.so.0` 两个哈希复验正常；原型只在外部科研目录，临时可执行文件在独立 WSL ext4 目录。

原型先按整组上限预分配并核对图元数据；0～U 各块按连续 offset 填入，必须逐块同步 producer 后直接捕获到整组对应区间。消费入口只有填满全组后才开放，写入任何目标前先整体检查形状、类型和后端存储。正常执行两张真正的 GGML CPU 生产图 `5+7`，第一张捕获后重置同一 producer scheduler，第二张捕获后恢复七份 12 行缓冲；消费图用 `ggml_get_rows` 读取组位置 `[5,7,11]`。4,848 B 完整缓冲（含不返回行的首块）、全部选中 F32 字节和 I32 Top-6 行均与两批原图捕获一致。I32 ID 由真实 CPU `ggml_top_k` 产生；这里是小型图布局夹具，模型 FFN 和状态写入另测。

负例覆盖预算差 1 B、异常宽度 `INT64_MAX`、非末主轴、未分配源、插入空洞、重复块、错误最后一字段、未填满恢复；错误目标被拒绝后第一目的张量仍保持哨兵字节。测试先因缺少原型头文件红，后在标准共享 CPU 库上 `-O2 -Wall -Wextra -Werror` 绿。日志 `p01-grouped-payload-red.log`（`2ce7ec11b675f5dc6e0c581420ce9c6eb44363a254d63553458d5f7cd6878e44`）、`p01-grouped-payload-green.log`（`ad15288c71203d3a0eef900c4c19207e468f7cb1da28a04247ae6a499a8fe8d1`）。复跑以 `c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$src/engine/ggml/include" "$logs/test-p01-grouped-payload.cpp" -L"$bin" -lggml-cpu -lggml-base -o "$tmp/test"` 链接 P01-41 的标准共享 CPU 库，运行时 `LD_LIBRARY_PATH="$bin:$w/toolroot/usr/lib"`。

下一门槛：隔离的 DSV4.1 实图依次执行两个真实 producer 的 KV 提交，再跑宽消费（或固定小核宽度、仅组化专家读取的消费者），比对两个 native 微批的 logits、路由和完整后续序列。首版优先做真正图的多批边界，之后再测 SSD 读量与 1214 端到端吞吐。

### P01-46 · DSV4.1 双 producer 的顺序 KV 提交通过

新增外部六层 seed 42 夹具 `benchmarks/wsl-baseline/p01-dsv41-grouped-producer-fixture.inl`（SHA-256 `ad2053c9f71c8fb41017f25be74056b22b579afe033033d93339b77e59ed992b`）与复跑 `check-p01-dsv41-grouped-producers.py`（`d5a8ad922d10a1aaac937513494e787911d517d0e5e91ceefc496d2222cfbe1d`）。只在临时 WSL 文件夹生成并编译单个 `test-llama-archs.cpp` 影子翻译单元，调用冻结的 P01-26 CPU Release 图构造器和库。二进制、原源码和排队五片实验保持固定。

- 受控两臂均为同一六层 DSV4.1 小模型、Top-6、一 CPU 线程、固定 9+8 行。对照走标准完整图，回调读取末层原路由与最终权重位。实验臂对每个小批分别 `init_batch → apply_precompute → build_producer → submit_precompute → execute → append`，同步后捕获完整七份张量到 17 行组；每批后重置同一 producer scheduler。producer 无 logits，整组载荷预检并占 **176528 B**。
- 两个 KV 边界的完整序列化状态分别与完整图相同；两个 producer 的 **102** 个末层专家 ID 和对应 F32 权重位逐项相同。之后两臂各用原生路径追加同一个 token，完整 logits 与末尾序列状态均逐字节一致，原有单批交接回归指纹 `c6d53b3f623ee9f8` 保持。
- 红：冻结原测试本身成功，但无双 producer 证据，`p01-dsv41-grouped-producers-red.log`（`b3cd753a43cd653a801f94e1f40f2d5e4fada4c91d455a8c0af5db3911de1a6c`）验收退出 1。绿：`p01-dsv41-grouped-producers-green.log`（`638d1059d59507084af8dd7158f4a0f1a0088a3b7a381e9ba91a073dfbe68537`）退出 0。复跑 `python -B check-p01-dsv41-grouped-producers.py <P01-26 build-linux-cpu>` 配用冻结 CPU 库与固定 PATH，`--reference` 验证红。

下一门槛：把实际 17 行合并载荷接到宽 DSV4.1 consumer，比较非连续输出和逐批输出，并保持 17→18 的状态对照。之后做 Q8_0 延迟 SSD 的逐层去重、路由分段证据和幅度测量。

### P01-47 · DSV4.1 实图 17 行宽消费和四个非连续输出通过

在 P01-46 外部影子夹具加入 `--wide-consumer`。测试仍链接已固定的 P01-26 CPU Release 库。原生整图以 9+8 逐批请求位置 `[1,7]` 与 `[12,16]` 的 logits；实验臂仍按 U=9/8 顺序提交生产图，捕获七个 tensor 共 **176528 B**，另建仅扩大 token 轴的元数据，交给现有 `llm_build_deepseek41` 消费构造器。用 `llama_batch_allocr` 构造无 memory context、真实 17 行输出掩码；在消费图计算前核对恢复的 102 个 ID 和权重位。输出阶段使用原 `finish_ffn` 和 `finish_logits`。

宽图实际执行，四行横跨两个源微批（词表 128，完整 **512 个 F32 值**）逐字节等同原生两批。消费前后完整 KV 状态相同；两臂各追加同一 token 后完整 logits、序列状态等同；生产阶段两次 KV 检查及路由全等。首轮红测在旧 producer 仍成功时准确报 `unexpected number of width-17 consumer validation markers`，退出 1；绿测与仅生产变体复验退出 0，旧边界指纹 `c6d53b3f623ee9f8` 保持。标准服务和 `libllama` 的已固定哈希复验通过。

日志 `benchmarks/wsl-baseline/p01-dsv41-wide-consumer-red.log`（SHA-256 `46e877c05b832c3c3e437fd5afc13cf3a4990fadb9509a1066df104b6369712a`）、`p01-dsv41-wide-consumer-green.log`（`145a33cff1fb12849d8a9be2489657c40ad133f372c978b59fc54594f71c0349`）；producer 回归 `p01-dsv41-wide-consumer-producer-regression.log`（`2496c047be16a2376d6811ae41bd53c4d1826a543de1de3276921cdad483c72c`）。当前夹具 `p01-dsv41-grouped-producer-fixture.inl`（`3a2477a973c82574fe8d446623c59865af38da5505c762a9690451a3c8a1ee79`）；按上一节 `check-p01-dsv41-grouped-producers.py <build>` 加 `--wide-consumer` 复跑。

下一门槛是 Q8_0 延迟专家配置：构建同一层的受管理 SSD 宽消费，做固定路由/输出对照，并要求被重复访问的专家实际只读一次。测试需要明确两段位置戳、合并专家字节和首次采用量化的输出差异。

### P01-48 · Q8_0 单层真实 SSD 读：9+8→17 去重与数值通过

冻结 P01-26 `libggml-cpu` 上，编译标准 `test-ssd-cpu-prefill.cpp` 的隔离影子单元；原夹具可选量化类型，新增变体实际生成 Q8_0 `GGMLMOEPACKv1` 小文件并走测试 `open_direct`。四线程、两环槽、已注册直读，RAM/VRAM 命中均为 0，使用 DSV4 对应的 `SWIGLU_CLAMP(limit=10)`。latent/hidden 均 256；固定 9+8 的 Top-6 顺序和每项权重，两批各覆盖 8 个专家、重叠 4、并集 12。每个专家三投影、每投影 69632 B 对齐记录。

| 执行 | 专家投影直读请求/完成 | 读量 | Top-6 路由槽 |
|---|---:|---:|---:|
| 分批 9+8 | 48/48 | 3342336 B | 102 |
| 合批 17 | 36/36 | 2506752 B | 102 |

两轴统计同步核查：运行时 `ssd_experts`、`ssd_bytes` 与根据每批路由 ID 独立重建的专家并集和对齐读取一致；每个请求都走已注册的读取路径，无 pending、read error 或 fallback。读量及请求均减少 **25%**。两臂所有 4352 个 F32 结果逐字节相同，并通过有限且存在非零检查。

调试：冻结老测试通过但缺少新增对照标记，红日志 `p01-ssd-q8-group-red.log`（`17204fc2e5b78927ce519e96419fb8e9c3080ccbddea53249c08621fda06fa5c`）。初版独立低层测试虽已读到正确字节，但没有通过有限非零检查（`p01-ssd-q8-group-uninitialized.log`）。直接调用 sink 时补上 `ggml_cpu_init()`；源码 `ggml-cpu.c:3631` 显示正常 CPU 图入口会调用它，该函数也初始化 FP16→F32 查表等；补上后同一夹具通过。绿日志 `p01-ssd-q8-group-green.log`（`a1fc2dc9e3f498ee1347243649eee602e6ff33c16b0733beef7974545c2b69c4`）。

复跑：固定 WSL PATH、`LD_LIBRARY_PATH="$build/bin:$w/toolroot/usr/lib"`，`python -B <logs>/check-p01-ssd-q8-group.py <build-linux-cpu>`；脚本 SHA-256 `d91a4bd9245a8176bec28f4a4c970ca48fe619b555e678ccf9490e9e2b137329`，夹具 `p01-ssd-q8-group-fixture.inl` SHA-256 `3334c1f0598dbcca19cf48fa37543fa61088cf6f8ad7b992e1542a8951f79b03`。下一步把此 CPU SSD 层执行与 P01-47 的真实 DSV4.1 图交接结合，显式验收两个源批的位置绑定、完整 logits/状态及末层读量。

### P01-49 · 合批保留每个真实源微批的位置与路由权重

`p01-group-route-segments.h`（SHA-256 `d9ad7367eb40a0b32f2526a670bc332f029510ab8d21bf68a2fa9282d3c82138`）在接入 Q8_0 宽消费前固定路由观察接口。一个宽调用的物理 `ssd.prefill.layer` 读量是整个组的，不按行拆账；每个逻辑微批的路由 ID、权重位和 `(batch, sequence, position, kv_generation)` 可沿原位置拆成确切连续切片，调用原 `llama_ssd_route_observation_json` 序列器。未来事件应明确区分合并物理读量与分段逻辑路由；不能把合并组的统计复制给各原批。

两段共享序列、世代一致、绝对位置连续、batch ID 严格递增、完整 Top-K 存储量精确匹配后才发布切片。`test-p01-group-route-segments.cpp` 绿测覆盖 9+8 的 `[0,54)` / `[54,102)` 切片、权重 `−0.0` 位保持，12 个缺口/重叠/重排/世代/范围/缓冲异常均拒绝；`p01-group-route-segments-red.log` 原型缺失预期失败，`p01-group-route-segments-green.log` 退出 0。当前选择在组内世代变化时回退到独立小批，此政策便于首版验证。现有 JSON 逐事件容量按 `23 × K × rows` 做上界，G512 的 K6 路由最坏约 70,656 B 加封套，G1024 为 141,312 B 加封套，超过 128 KiB 单事件上限；按源微批拆分能继续使用固定上限（仍须遵守整个执行器总字节预算）。

同一 helper 接入 P01-47 外部 DSV4.1 `--wide-consumer` 影子夹具。两次真实 producer 的 `ubatch.pos/seq_id`、执行后的真实 KV 世代验证得到位置 0、9，世代 0；消费输入恢复后用原序列器拆出 54+48 槽，逐项比对整组的原始 ID 和权重位。四个非连续 logits、两段 KV、追加结果继续逐字节一致。实图日志 `p01-dsv41-wide-route-segments.log`（`098092a43ad3b6af5865c9679f8849f20eeddbb556ee6418ec377b9c820e3ca7`）。本节在外部影子夹具验证观察和归因，下一步在 Q8_0 延迟专家环境经原 `graph_params()`/`graph_compute()` 准入实际宽消费，并同时核对聚合物理读字节。


### P01-50 · 完整 DSV4.1 Q8_0 图接入实际 SSD 宽消费；末层直读减半

隔离影子测试使用原 `check_dsv41_managed_fixture` 的六层 8 专家/Top-6 小模型量化、GGUF 直读和 `defer_experts` 设置。两臂复用相同小模型，使用独立诊断文件；关闭 VRAM 专家池、预取和前瞻，RAM 缓存实测为 0。GCC `-fno-access-control` 只用于影子测试 TU；冻结库导出 `llama_context::graph_params`，因此可直接取得实际 CPU-sink、调度器、图回调和专家放置参数，所有引擎类定义、服务和库保持固定。临时 ext4 工作区自动回收。

控制臂以 9+8 跑全图，候选臂以同样顺序运行两片真实生产图，按原语义提交 KV；`reserve_compute_graph` 按真实图预留 SSD 执行器工作区，宽消费 `graph_compute` 实跑末层唯一的 SSD 节点。源批 0/9 位置的 54+48 末层路由按原顺序恢复，和控制臂诊断 ID、F32 权重位逐项相同；前五层每批的诊断字节、位置、序列、KV 世代及路由逐项相同。总共 **612 个有序 Top-6 路由槽**；末层并集 `6+6→6`。

| 证据 | 原生 9+8 | 两片生产图 + 17 行末层消费 |
|---|---:|---:|
| 前五层专家直读 | 114475008 B | 114475008 B |
| 末层已完成直读 | 36 次 | 18 次 |
| 末层专家直读 | 20201472 B | 10100736 B |
| 六层专家直读 | 134676480 B | 124575744 B |

末层少读 **50%**，六层少读 **7.5%**。`ssd.prefill.layer`、同一 sink 的累计字节差、`ring_read_requests/read_completions` 以及从控制路由重建的专家集合相互校验；该夹具的末层读操作无 pending、read error 或 fallback。保留 `[1,7,12,16]` 的 **512 个完整 F32 logits**，候选均有限且逐字节一致；两个生产边界的序列状态、消费前后状态、17→18 的追加 logits 和状态也一致。夹具仅对这 17 行执行，后续应用还须独立重建 GGUF 对齐范围、覆盖不完全重叠的跨批路由，并验证更宽的真实 IQ1_S。

复跑：在原 WSL 工具链环境，`python -B <logs>/check-p01-dsv41-managed-wide.py <build-linux-cpu>`。验收器 `12655045913deb7b939c37603f883f3fb77dad1532c6778a9600d03442ebdb5c`，夹具 `d62ed36a5a7ef247e895f0d4378c65403178ec94289a636cc4d0450a6d1a5bc8`，绿日志 `p01-dsv41-managed-wide-telemetry.log` SHA-256 `14996911741728a8f7298258ac95c86d6cc5567fb21bf86d14120182168b2c9b`。旧二进制通过原基线但缺少新标记，`p01-dsv41-managed-wide-red.log` 预期退出 1；首个影子编译缺少 SSD 私有头文件搜索路径，从原 `llama-context.cpp` 的编译清单提取后通过。首次运行因诊断文件独占创建拒绝第二个同名 context；为两臂各建同配置 options 和独立诊断后通过。服务清单中二进制及六个库逐项 SHA-256 复验通过。下一步：独立对齐读取模型与部分重叠夹具，随后在生产分支实施 group 准入、预算票据和提交前回退，进入五片短测。


### P01-51 · 独立用 GGUF 偏移重建六层 SSD 专家直读

用已有 `gguf_header.py` 只读小模型 GGUF 元数据，提取六层的 18 个专家张量绝对偏移。实际 GGUF 张量对齐 32 B、数据区起点 21536 B、文件大小 94679552 B；SSD 请求对齐为 4096 B。每个 Q8_0 专家投影根据维度另算有效载荷 `34 × (ne0 / 32) × ne1`。对第 `e` 个专家，从 `张量偏移 + e × 投影载荷` 向下对齐请求起点，向上对齐有效数据末端；每一层、每一批按唯一专家和投影逐请求求和。独立 Python 核算与真实 CPU-sink 的原生 12 条及候选 11 条物理事件逐条相等。核算从原生路由重建末层两个批次及其并集，候选前五层两段诊断路由逐位同；原 P01-50 完整数值检验复验通过。

| 执行 | 由路由和偏移重建的总请求数 | 专家读取 B | 每事件内部对页取并集后求和 B |
|---|---:|---:|---:|
| 原生 9+8 | 240 | 134676480 | 134012928 |
| 候选末层 17 | 222 | 124575744 | 123949056 |

这里请求求和用于预测当前引擎的实际读取字节；同一层的多个投影/专家请求可以覆盖同一个 4 KiB 页。例如末层宽消费 18 个请求为 10100736 B，页并集只有 10063872 B，差 **36864 B**。因此后续 D06 若真正合并请求，必须另列已发请求和实际完成字节，不能把页并集当成 P01 的实际读取量。单测 4/4，覆盖非对齐、重合页、两批专家部分重叠的合成范围、坏坐标和截断文件。实际小模型末层依然为 `6+6→6`；下一个独立变体应寻找真实 `A∩B` 非空且双方均有专属专家的路由。

复跑：`python -B <logs>/test-p01-gguf-direct-read-audit.py -v`，然后在原工具链环境用 `python -B <logs>/check-p01-dsv41-managed-wide.py <build-linux-cpu> --gguf-audit <新审计文件>.json`。`benchmarks/wsl-baseline/p01-dsv41-managed-wide-gguf-audit.json` SHA-256 `a0747ce97eb80a943595ee751803f7b5f8e54cc2ae4bb9f69ec692054ec9bec9`；对应 `.log` 为 `b253d6a966a8adca7a1aeca259417b063f3adb8245af2bd442bca56f90a07e42`。核算器 `p01-gguf-direct-read-audit.py` 为 `87924a72a7498d69f71507d5dcefbd336a36e0d2ae51a4875aeff8698114179c`；新启动脚本 `fe5838b8de4d1b8be4ff2dc8079d3f5b6a16aca6a28b6bdeff23d081a16fad3c`。已有 GGUF 头读取器在 `agents/wave-01/deploy/source/framework/tests/fixtures/adaptive/gguf_header.py`，SHA-256 `e9c43933db91ce48cbe5f9f09cdbb11f74bfa14ae6c779ea0f5f3198405bb1af`。本轮结束后七个已固定服务/库哈希通过，独立测试临时目录已清理。


### P01-52 · 两批各有独占专家的完整 Q8_0 实图通过

新增可选 `--partial-tokens FIRST SECOND`，只在隔离六层小模型夹具上工作。导出供量化的小模型时暂把其末层路由偏置置零，随后恢复内存中的原始 F32 小模型，使其普通回归指纹不变。Q8_0 控制和候选使用完全相同的这份 GGUF；输入为词表 ID `0×9`、`127×8`，外加原夹具的追加 token。完整前向真实产生 Top-6，没有注入或替换路由。 末层第一批独占 `{1}`、第二批独占 `{7}`、共享 `{0,2,4,5,6}`，并集 `6+6→7`。夹具明确要求三个集合都非空。

| 证据 | 原生 9+8 | 末层 17 行 |
|---|---:|---:|
| 末层实际已完成专家投影读取 | 36 | 21 |
| 末层实际专家字节 | 20201472 B | 11784192 B |
| 六层专家字节 | 121208832 B | 112791552 B |

末层少读 **41.67%**、六层少读 **6.94%**。实际完成读取的日志为 18+18→21，零 pending、read error、fallback。P01-51 独立核算重建 23 条物理事件均吻合；完整六层的 612 个有序 Top-6 ID 与 F32 权重位、四处完整 logits 和 KV/追加 token 逐字节一致。复跑不加新开关时，旧相同专家集夹具审计除新增集合字段外逐字段一致，独立核算单测 4/4。已冻结的标准服务和六个库哈希复验通过，实验临时目录为零。

复跑：同前，在 `check-p01-dsv41-managed-wide.py <build-linux-cpu> --gguf-audit <新文件>.json` 后加 `--partial-tokens 0 127`。`p01-dsv41-managed-wide-partial-0-127.log` SHA-256 `1cbd2ee0a7b55bd2fb89feefd9bd874ba369dd9ddd7b0d8c7046b443510fed0e`；`.json` 为 `45139de8bec298f0a3a58f42667a395f0aa4c73dfa2d31c59e0384503439b17e`。启动脚本 `78fb6c65617660eee49b51574d9a65f84792b2caf6dfb5b2dea9e53b1ffa6785`，夹具 `4409fca4db00021ef57825c1dcb92406d58cb1aa177070781d11c6d4c1f5f246`，独立审计 `4e38bb6757f3c9d0df76db9e3132c9afd0016c7e214fcb258f027e04f33ef54f`。下一步转向聚合正式准入：在首片生产提交前锁定宽消费所需预算和输出映射，先用失败注入验证提交前回退及提交后错误处理，再将同策略接入独立推理分支。


### P01-53 · 首批未提交时，载荷预算不足可撤销并原样回退

`--budget-refusal` 独立 Q8_0 实图夹具：两臂先实际填充位置 0–1，保存非空序列状态。候选对下一片 9 行执行 `apply_precompute()`，确认逻辑最大位置暂进到 10；用原 `graph_params()` 构建未提交的生产图，按七个输出几何算得 17 行需要 **176528 B**。向 `p01_grouped_payload::prepare()` 传入 **176527 B**，其在任何载荷向量分配之前拒绝。同步后调用 DSV4.1 原 `cancel_precompute()`，位置、KV 世代、序列全部字节、物理读取/执行调用计数及路由事件序号均恢复或保持为检查点值。两臂随后走 9+8 的普通 Prefill：四处完整 logits、每批状态及结束后实际追加的 logits/状态逐字节一致。独立 Python 验收两臂每层三批物理事件与逻辑路由，**18 条读量及 684 个有序 Top-6 ID/F32 权重位**一致。

边界：原 `llama_memory_context_i::submit_precompute()` 丢弃元数据撤销记录，生产图一旦提交便不能沿上述逻辑退回原批。该实验验证的是载荷容量的强制拒绝及提交前回退；实际 RSS/host arbiter 预留、先建立宽消费调度计划、以及提交后的错误/序列失效另设后续验收。

复跑：`check-p01-dsv41-managed-wide.py <build-linux-cpu> --budget-refusal`。冻结旧二进制仍通过原边界指纹，但按预期没有新拒绝证据（`p01-dsv41-managed-wide-budget-red.log`，`1a70bb778ff9c14e3741a10ab70aaf2ed324d26278b95dd23ad11142f9813243`）。绿日志 `p01-dsv41-managed-wide-budget-first.log`，SHA-256 `b74512feca4bedc96d9b14e86191d7ea159fee5d9fdcffc0cc52404ea68606e7`。部分重叠的正向回归退出 0，审计 JSON 与 P01-52 逐字节一致（回归日志 `b409bdff0196f60ddcee7c51c7f8dd1d764da20939d6ebf07ff430f119b16dbb`）。启动器 SHA `da1d35639bf1b800a37e857ffe76b5e1997e44e0f9b1f5416a64c01e9d6b75a5`；夹具 SHA `0dacce059d50dd85a54e99f8554d8793190dea77aa45e920053c72ae17bfd3bd`；已固定标准服务与六个库哈希全过，临时影子目录已清理。


### P01-54 · 首次提交前核准主机载荷并留住真实宽消费计划

隔离 Q8_0 实图 `--early-plan` 变体在第一片 9 行生产图提交前，用现有 CPU sink 的 `take_room(176528)` 取得真实主机分配票据。实查仲裁器 `pending_bytes` 增加 **176528 B**；分配并完成载荷初始化后 `commit()`，待记账值回到原水平。先用第一张生产图预留计算缓冲，再分配 17 行消费图及专家工作区，脱离消费计划。两个生产微批分别在同一 **453472 B** 计算 arena 上通过 `prepared_can_share_arena` 和 `plan_can_exchange`；两次提交前核对 **306272 B** 宽专家工作区都保持。完成 9+8 捕获后交换回原 17 行计划，随后恢复载荷并执行，进入 Decode 时宽工作区释放到 0。测试是 CPU 单后端的顺序共享，候选继续受可交换计划的 arena 世代和 KV 放置限制。

部分重叠 `6+6→7` 变体复验全部 612 个路由槽、四处 logits 和追加状态逐字节一致；独立 GGUF 审计 JSON 与 P01-52 完全相同（23 个物理层事件，末层 20201472→11784192 B）。上一门槛的少一字节预算拒绝回归通过；已固定标准服务及六个库逐项 SHA-256 通过，影子工作目录已清理。

复跑：同前，`check-p01-dsv41-managed-wide.py <build-linux-cpu> --early-plan --partial-tokens 0 127 --gguf-audit <新文件>.json`。绿日志 `p01-dsv41-managed-wide-early-plan-first.log` SHA-256 `3551b8b3b6991dbda7ee0d5d23622ac93b75d0ee888334f09b59b0dbb9b7ff34`，审计 `45139de8bec298f0a3a58f42667a395f0aa4c73dfa2d31c59e0384503439b17e`；旧程序红日志 `2fd305364986911c2088e75104e424850cb8a53aa1095bed6d1bcb75a1ecf21d`，拒绝回归 `9dd5b1449840dc74ff6895b5adaa9807daae8439c92301e0f142fa0b1e0d553d`。启动器 `c045059ef5b31af2ef5a9fd390f97dbab6d2df4b90db58bc97c7f8e4586afa43`，夹具 `c68ac9de363d1edfebe2fe7bf1aa9ec5051b08ba94956b7ff426b674a0b48978`。下一门槛：首片已提交后遇到消费取消或第二片无法保持 arena 时，验证整组失效、资源释放及从已保存状态的原生重放；随后转生产分支的最小双批入口。


### P01-55 · 两批提交后的消费取消：失效、释放、原生重放通过

新夹具 `--early-plan --cancel-after-submit` 在真实六层 Q8_0 DSV4.1 的非空两 token 检查点上执行。两片 9+8 生产图均经 `graph_compute` 提交 KV，位置推进至 18，使用先前脱离的 17 行消费计划。原 GGML 评估回调在消费图 `l_last-5` 截断：已经完成末层 SSD 专家执行，实际返回 `GGML_STATUS_ABORTED`，且回调未到 `result_output`。在固定 `n_rs_seq=0` 的 DSV4.1 路径，尝试后缀 `seq_rm(0,2,-1)` 被拒；清除整条失效序列后旧位置不可见，重置调度器、销毁载荷并释放 **306272 B** 宽专家工作区。随后装回原两 token 的完整序列检查点，原生重放两批，Prefill 四行完整 F32 logits、重放后状态和追加一 token 的 logits/状态逐字节等同原生控制。

独立日志核对：控制 18 条物理/18 条路由，候选 29 条物理/28 条路由（含最初两 token、两批的前五层、一条已执行的宽末层物理事件，以及 12 条原生重放事件）。重放的 **612 个有序 Top-6 槽**的 ID 与 F32 权重位、12 条物理读量均与控制一致。回归开启正常提前消费和部分重叠路由，审计 JSON 与 P01-52 逐字节相同。此夹具验证 GGML 实际失败状态及检查点恢复机制；生产入口需把失败状态传回上层，完成整组序列失效和取消检查。第二片生产图预算或 arena 失败时也要进入同一个失效分支。

复跑：`check-p01-dsv41-managed-wide.py <build-linux-cpu> --early-plan --cancel-after-submit`。绿日志 `p01-dsv41-managed-wide-post-submit-first.log` SHA-256 `dd2c7961d46dfd7af8c166a948f2cec4550e1810aa574ef4902b510041419d36`；原二进制红日志 `11ebfe5bd6e24f9ffcb033a1dce24d83a7bbd18cfc6917163c9976bdf0661bbb`；正向回归 `e26d2ed74f632735da073e55822fc6ba799c40167636c906ad37b7a1cae8aad0`。启动器 `48e96432d3a2fb13e432961af9a326189b82f05f139ab86a7335e196c8bf3d97`，夹具 `1faab7f53f3dec122356a542baec8e84746f01b5d011f5aa017cb4a1689744e0`。标准服务及六个库 SHA 验证通过，临时目录已清理。下一步从 `decode` 的 ubatch/output 循环收敛最小双批入口：单序列、同世代、单 CPU 后端、显式 opt-in，保持 P01-26 队列所用源树和二进制的隔离。


### P01-56 · 双批生产入口第一片：DSV4.1 只读微批预览

冻结 P01-26 的 WSL 源码为已物化快照，无 Git 元数据。建立独立 ext4 源码副本 `/home/user/ds1214-lab/p01-dual-entry`，排除构建产物、缓存和敏感文件；原 `p01-route-audit` 的受影响测试 1/1 通过。新 patch `p01-27-dsv41-ubatch-lookahead.patch` 在冻结树 dry-run 可应用，SHA-256 `8588c90c7c9b8c423929d741ea32715ca496a2eac9d0f66433e5cc9872a9e9c0`。

`llama_kv_cache_dsv4_context::peek_next_ubatch() const noexcept` 返回容器内下一批的借用视图。不存在、当前已耗尽或 context 失败均返回 null。`next()` 原本会推进 raw、CSA、HCA、LID 四个子游标；此接口只查看 token/位置/序列和 output 掩码，其中任何指针在当前 memory context 生命周期结束前使用。该能力将在 `llama_context::decode()` 的 native 微批循环里为双批入口提供前置形状、输出掩码与序列验证。

加入标准 `test-dsv41-handoff-boundary` 的回归测试：实际 DSV4.1 cache 初始化 17 行并按 9+8 切分，检查四个稀疏输出、重复预览、预览不改 KV 字节/位置/世代、`apply_precompute/cancel_precompute`、`next()` 对象标识、末尾/失败情形。先用冻结库运行新增测试（测试期缺能力探针），预期报告 `DSV4.1 next ubatch lookahead unavailable`；红日志 `p01-dual-lookahead-red.log` SHA-256 `ce919d3a39bee6ea8ca7c46b4c7dfef3488e2b748825266a6b26693d276e20a8`。最终源码测试直接调用真实接口。隔离 CPU Release 标准构建和 CTest 已安排到 `p01-dual-lookahead-build.log`，后台任务 `本地作业`，此检查点状态待标准验证。

后续执行入口要复用原输出结算：`balloc.get_out_ids()` 已按微批本来的掩码生成完整映射，宽消费只应以两批的拼接顺序产生所需行，不重排或修改原 allocator。成功分支一次推进 `n_outputs_prev` 和 `n_tokens_prev` 的组内合计；拒绝分支在推进 `next()` 前原样回退；首片已提交的失败分支必须以首片位置为整个组失效起点。首版只允许单序列、连续位置、同世代、纯 CPU、显式联调配置；拒绝 embeddings、后端采样和中间态导出等路径。实际运行验证仍需完成。


### P01-57 · 双批输入、原始输出索引及持有期

隔离 `p01-dual-entry` 增加 `engine/src/ssd/prefill-pair.h`，构造内存自持有的 `llama_ubatch` 视图。只接收各至少两行、单位置轴、同一个序列、连续位置与连续原始输入索引的 token 批；先验证总行预算及 signed 32-bit 上界，再分配和复制。输出掩码精确保留，设置为原生 `split_simple` 的单轴序列布局。该辅助组件不访问 KV，不调用原始 allocator，不修改它的 `out_ids`。接 `decode()` 前还需在其 runtime gate 检查阶段、后端、世代、输出类型，并遵守 P01-55 的提交边界。

`ssd_prefill_pair` 包含 9+8 四处稀疏输出、零输出、第二批全输出、源数据与原 optional 释放后的视图寿命，以及行数预算、倒序、单行、位置轴不符、位置缺口、重复输入索引、坏序列指针、embedding 输入和多序列拒绝。原本缺接口的红探针按预期失败；已去掉红探针。标准 CPU Release CMake / CTest **1/1**，另 `-Wall -Wextra -Werror` 加 ASan/UBSan 运行退出 0。补丁 `p01-28-dsv41-prefill-pair.patch`（SHA-256 `efefb2f0999c4c17e75aa3c9e90a9e7ecafc973c9a55a726f6f6d7429bae6115`）对 P01-26 的三个路径 dry-run 成功。标准日志 `p01-dual-pair-standard.log`（`f0e111d38142185757419b3886a80f20a12953d0b20fa6b4d958477bc09da563`），ASan/UBSan `p01-dual-pair-sanitized.log`（`91956751f54875072ef934db9303aabdc1009ed23f24cf8fd661f45a998c6f67`）。临时 build 和 test 工作区已清理。P01-56 的真实 DSV4.1 cache lookahead 标准构建仍在后台进行。

### 128K 只读旁证 · 约 86.4K 的放置回退

本轮两次最新快照记录 86403→86428 个完整输入位置（约 73.13 s、25 token，即这一段约 0.342 tok/s），其中 36 个单行批，合计 64921239552 B 专家直读。`cuda-retrieval131072-20261215T201912Z-SoqyAn/server.log:113144–113162` 显示 120 行最后一批完成后，目标剩余 8 行的图因 3 个 Decode/GPU 节点在 Prefill 落到 CPU 被 `reserve_compute_graph` 拒绝，首个 `idx_weights-20`；4 行探测同样拒绝，`n_ctx_reserve=86528` 的单行试图成功，`requested_tokens=44800 target_ubatch=8 selected_ubatch=1`。这是直接观测到的放置保护；尚未定位该 SCALE 节点为什么落到 CPU，也尚未测清单行模式是否会在后续段恢复。若按当前片段速率一直保持，剩余 44644 行约需 36.3 小时（条件估算），超出现有 4 小时时限；保持长测配置，后续独立采样区分算子支持形状、显存分配与分图调度来源。优先用同样权重和锚定状态做短窗口，而不是盲跑另一遍 128K。


### P03 · 128K 两级回退的日志对齐与源码分界

将 `cuda-retrieval131072-20261215T201912Z-SoqyAn/server.log` 的 11 条关键记录按原顺序提取到 `benchmarks/wsl-baseline/p03-128k-refit-transition.json`（SHA-256 `f3838d2be6b075b5baf1e18ecb8d4ae9f0fc982e4b28a4a6eb87b43450b6ea2a`）。第一阶段，完成 86272 个位置后，128 行批申请 `3327166976 B`（3173.03 MiB）GPU arena。日志显示 4162 MiB free、须保留 1024 MiB，账面可分配约 3138 MiB，申请高出约 **35.03 MiB**（日志 free 以 MiB 舍入）。同一上下文预留 `n_ctx_reserve=86528` 的 120 行替代图成功，arena 2991.98 MiB，随后实际提交并填充到 86392。第二阶段，该原始 128 行段的剩余 8 行触发放置保护，4 行探图也拒绝，首个 CPU 落点均为 `idx_weights-20`，最后选 1 行。其后的单行批持续到目前完整快照 86459（67 个单行批，共 120825552896 B）；累计完整批读量 13103751397376 B。

源码界定：原版 `deepseek41.cpp:810–813` 的 `idx_weights` 是索引投影 `build_lora_mm` 后的 `GGML_OP_SCALE`。原 CUDA `ggml-cuda.cu:7358` 对 SCALE 的 op-specific 分支直接支持；通用 buffer/dtype 过滤仍在前面。原 `llama-context.cpp:6366–6390` 先完成图放置，然后用 Decode 中在 GPU 的命名节点集合拒绝某些 Prefill CPU 落点；这个拒绝发生在后续专家工作区/图分配之前。`graph_reserve` 原版第 6805 行对单行单序列使用 `prefill=false`，不触发同一放置检查；单行通过本身不能确定这三个节点最终位于哪里。原 `ggml-backend.cpp:1075–1114` 对流式权重、已放 GPU 的激活、普通 host 权重三种情况走不同路径；CUDA 的普通 offload 门槛默认 32 行，能解释某些 8/4 行放置差异，当前未取得这三个节点的具体 `cause` 或输入 buffer，仍是待测假设。层 20 的候选索引分支和相邻 CPU 节点的传播规则是待测竞争解释。

后续短复现优先用同一 CUDA 构建的 `GGML_SCHED_DEBUG=3` 导出 `NODE_FULL/SRC_FULL`（`ggml-backend.cpp:1160–1226`），围绕 `n_ctx_reserve=86528`，分别构建 128、120、32、8、4、1 行图，保留基线 vram reserve 1024 MiB 和 `-ngl 8`。先对比同名节点和父投影的实际设备、`supported`、`offload`、原因码及 buffer，再单变量比较 32 与 4 的 offload 门槛，并将真实失败点的相邻层、候选索引和 GPU/host 字节差纳入验收。任何预算调参或放置改动另开配置与质量对照。此轮基于在途实测日志和固定源码核对，现有长测继续运行。


### P03 · CUDA 调度记录提取器及历史真日志验证

`benchmarks/wsl-baseline/p03-ggml-placement.py` 将 `GGML_SCHED_DEBUG=3` 的 `NODE_FULL` / `SRC_FULL` 按图 UID 合并。按名称筛选时保留窗口图中的节点索引、输入槽、设备、支持/主动卸载标志、buffer、数据大小和调度原因号。父生产者只从同图中先于当前节点、且名称/设备/buffer/字节/元素/flags/view 全部一致的候选关联；多个候选时保留全部候选节点索引，不强行关联。重复节点/输入槽、孤儿输入、已关闭 UID 重现和坏布尔字段均拒绝。下一轮短图可先用 `--match '^idx_weights-20$' --depth 2` 检查已确认的首个落点，再用 `^idx_weights-` 横向对照。

红测预期缺少组件，绿测 Python unittest **4/4**（包括真实 CUDA `p03-attn-cuda-20261215T184923Z-4pqaS4/reserve-small.log`）。真实历史图 UID 1 的 `fixture_kq_soft_max` 在 CUDA0，3 个输入中 `fixture_kq` 唯一回链为 `MUL_MAT` 并有 2 个输入；UID 3 的 `flash` CUDA0 保留 5 个输入。验收命令 `python -B test-p03-ggml-placement.py -v`，CLI 用 `python -B p03-ggml-placement.py <调度日志> --match '<正则>' --depth 2`，归档参考 JSON `p03-ggml-placement-reference.json`（SHA-256 `a28cf01084a9ee41d92fdbfc6dbf3464dd1df29cdca15f0de6d3fc0f63961f46`），工具 `cd9cb4b2ca54cccb3ef6a8e48f970b07a99f2dd1cd1c646ae21a178d9f030b23`，绿日志 `ac789026c06cbb2186d1edfc4086d7827adb8b35051ecfadc4f579bdf61767e3`。当前 128K 基线日志中未记录 `idx_weights-20` 的 `NODE_FULL`；要求短图带调度跟踪重新采样，继续以长测为当前实机任务。最新完整快照 86485/131072、547 个完整微批，其中 93 个单行批，累计专家读量 13150638649344 B。


### P03 · 86.4K 索引短图形状锚点

只读现有五个 UD-IQ1_S 分片头，用原 `gguf_header.py` 提取候选索引源和 6 个权重张量头，归档 `p03-indexer-86400-shape.json`（SHA-256 `edd30b6462114086667e85670ef316573089d0fe740f248ca0ac05a93a844dbb`）。第 20 层 `indexer.proj.weight` 在分片 3，BF16 `[5120,32]`、327680 B；`indexer.attn_q_b` 为 BF16 `[1280,4096]`，索引头 32×128、Top-K 512。层 20 按 GGUF 比例 1，每位置一行；`n_ctx_reserve=86528` 的模型形状锚点取 86528 行（参考 `llama-kv-cache-dsv4.cpp:609` 的实际容量裁剪与 256 对齐），8 行一块为 10816 个候选块，远超 2048 的候选筛选门槛。在日志 `-ngl 8`、40 主干层和原 `llama-model.cpp:5289` 的规则下，常规层设备分界是第 33 层，第 20 层的名义设备为 CPU；具体 `idx_weights-20`、上游算子与跨缓冲选择仍需短图跟踪。原 CPU 支持函数对普通 F32/F16 元数据的 Lightning Indexer 走默认支持，源码用名义设备来探测 fused 能力。

| 微批行数 | 索引权重投影输出 | 单个 fused F32 分数张量 | 非 fused 单个全头 F32 分数张量（按源码 tile） |
|---:|---:|---:|---:|
| 128 | 16 KiB | 42.25 MiB | 676 MiB |
| 120 | 15 KiB | 39.61 MiB | 676 MiB |
| 32 | 4 KiB | 10.56 MiB | 338 MiB |
| 8 | 1 KiB | 2.64 MiB | 84.5 MiB |
| 4 | 512 B | 1.32 MiB | 42.25 MiB |
| 1 | 128 B | 0.33 MiB | 10.56 MiB |

数值是指定形状下的单张量计算，供短图校验。P03 原生第 20 层 `candidate=true` 时，直接 `LIGHTNING_INDEXER_SELECT` 分支有显式 `!candidate` 守卫；优先保留现有候选筛选语义，在 CPU 映射 BF16 权重、激活来源和 32 行卸载门槛中做诊断。单行快照推进至 86508/131072（570 微批，单行 116 次、其专家读量 209190060032 B）。


### P03 · 86.4K 索引调度短图实现及 CPU 预演

`benchmarks/wsl-baseline/p03-indexer-placement.cpp` 构造 86528 行历史的单层合成图，用 BF16 `[5120,32]` host 权重、F32 激活、原 `GGML_OP_SCALE`、Lightning Indexer 与 `models/deepseek41-candidate.h` 的同一候选块函数，保留普通 Top-K512 与候选 Top-K2048。`CPU|CUDA0 rows host|device` 中最后一项用于控制激活放置；通过 `ggml_backend_sched_prepare_graph()` 得到实际放置和 arena 需求。夹具阶段只准备图：实际分配 327680 B CPU 权重缓冲用于 placement 分类，索引历史与分数不计算，输出百分比不作为完整模型性能。此拓扑用于判别普通 host 权重和上游激活的影响；完整模型的相邻层、原生 CUDA 预算和真实缓存另需核对。

红测 `p03-indexer-placement-red.log` 正确检测工具缺失。CPU `128/120/32/8/4/1` **6/6** 全部通过已有 `p03-indexer-86400-shape.json` 的投影、分数、候选块范围和权重校验；非法宽度退出 2。CPU 8 行的真实 `NODE_FULL/SRC_FULL` 由既有工具关联：`idx_weights-20` 为 CPU `2.sup`，上游 `idx_proj-20` 为 CPU `1.wgt0`，权重 `blk.20.indexer.proj.weight` 的缓冲为 CPU。八行的整个该短图准备 arena 为 27984928 B；128/120 行分别为 159793664/151191008 B。原版 CUDA 库编译链接通过 `ldd -r`，CUDA 宿主执行待共享锁空闲。

编译：`c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I "$src/engine/src" -I "$src/engine/ggml/include" <logs>/p03-indexer-placement.cpp -L "$bin" -Wl,-rpath,"$bin" -lggml -lggml-base -o <probe>`。CPU 验证用 `python -B <logs>/test-p03-indexer-placement.py <probe>`；实际 CUDA 实验按原共享锁串行，用 `GGML_SCHED_DEBUG=3 <probe> CUDA0 8 host`，随后控制 4/1/32 行与 `device` 激活，比较环境卸载默认值和 4。源码 SHA-256 `0c0913c0075946fa953f9d538faa82b88ffced06cc242c92774319c8c2a69b63`；CPU 六档 JSON `45773fd7d3d37ed19c942013318bb19ae8867c5390ce7941a07b68f54f9faec0`，CPU 8 行节点证据 `92c70ed3ff6e7e6e0672f81252ea7cc4ff3df4f76172be1c40d0f9f60ee0f83d`。128K 原版最新 86553/131072，完整 615 微批（其中 161 个单行），专家直读 13273267294208 B。


### P03 · 86.4K CUDA 放置对照矩阵与验收

新增 `benchmarks/wsl-baseline/run-p03-indexer-cuda.sh`（SHA-256 `c8a851bbadf7fed1625dd4ae7c4866236b8f8db26fdf830432de8e32a721c721`）。在 WSL 用 `bash <脚本> --check` 查看矩阵；实测直接 `bash <脚本>`。以非阻塞方式申请现有共享锁，忙时退出 75；空闲后核对服务器进程与主机内存，随后使用原版固定 CUDA 库、同一可执行夹具逐进程采样。1/4/8/32 行交叉比较默认卸载门槛与门槛 4、host 与 device 激活，补 120/128 行默认 host 控制，共 18 例。归档包括库和输入哈希、GPU 状态、每图原始跟踪及投影/SCALE/Lightning Indexer/候选 Top-K 节点与输入回链。`verified.json` 要求窗口形状与权重元数据一致、节点设备与独立夹具输出一致、各图例齐全；设备差异本身保留为实验结果。各例只准备图，后续用完整模型跟踪确认是否复现回退。

已验证 Bash 语法、18 个唯一矩阵条件、非法参数退出 64、实机共享锁正忙退出 75；使用存档的真实 CPU 8 行调度跟踪和模拟矩阵元数据，18 例验收通过，污染分数字节、节点设备不一致、缺失矩阵样例三种负例均拒绝。18 例 CUDA 放置结果待锁释放。128K 最新完整快照 86586/131072（648 个微批、194 个单行），完整批专家读取 13332777713664 B，末批 24 层在途，尚未到生成。


### P01-58 · 双批入口与服务端单物理批准入边界

`p01-dual-entry/engine/src/llama-context.cpp:3341,3371–3384`：当调用传入 `batch_limit`、实际图形状启用且 KV 可增长时，`fit_pass` 建立 `prefill_batch_prefix`；`admit_batch` 在容量探测后把对调用方返回的 `*batch_limit` 写成当前 `cparams.n_ubatch`。`:5277–5289` 又在该模式下拒绝超出物理微批的 `llama_decode()` 输入，refit 缩宽后可要求调用方重切。服务端 `engine/tools/server/server-context.cpp:4621–4648` 先裁至 checkpoint / aLoRA 等边界，再调用 `llama_ssd_prefill_begin_batch()`、以返回值截断 `slot_end`；`:4918,4957–4961` 解码并处理物理宽度退让。因此上述条件下，单靠 `:5614` 内部预览，无法越到下一个服务端提交。普通 `llama_ssd_prefill_phase()` 没有 `batch_limit`；显式 phase + `B=17,U=9` 的一次 C API 输入可以暴露两个物理微批，这是首个生产入口验证路径。

两条接入路径的取舍：**首版**在普通 `llama_decode` opt-in 中验证一个调用包含两物理批，同时维持现有 `fit_pass`。准入先看 phase、DSV4.1 内存上下文、纯 CPU 后端和普通 logits 模式，再验证同世代、单序列、连续输入和 append-only 位置，拒绝在 `next()` 之前返回原路径。在单层宽消费真实接入以前，入口扫描如需可观测，可做只读审计；审计不能作优化有效的证据。**随后**把服务端的逻辑组宽、Attention 物理宽与容量探测上限作为不同字段接入；整组必须落在同一个 slot 的 checkpoint/aLoRA 边界内。不可只抬高返回给服务器的 `limit` 或删掉 `decode()` 的宽度拒绝：分配探测、已提交行计数和服务端重试按物理 pass 成功模型设计。跨多次 `llama_decode()` 延迟末层还有同步 logits 所有权及 checkpoint 可见性问题，不适合作首版方案。

输出状态机：所有 preflight 在首批提交前完成；普通结算依赖 `balloc->get_out_ids()` 原顺序、`n_outputs_prev` 和 `n_tokens_prev`（`:5830–5967`）。只在宽消费就绪后交付整组有效行；稀疏掩码用 1/7/12/16 四处，必须核对正向按输入位置和负向按输出行 API、完整 F32 logits、Top-6、KV bytes 和追加 token。既有 `server_prefill_monitor::want_layer()` 将层序回跳解释成前一物理批已完成（`engine/tools/server/inferssd/adaptive-prefill.cpp:582–624`）；末层从生产图延迟到宽消费后，不能让 monitor 仅靠层序回跳推算已提交 token。服务端接入需明确定义已完成批与层进度，保留取消能力。提交前拒绝可原样重试；提交后取消清除/恢复整组涉及的序列，不能从第二批边界做静默重试。首版负例锁定单物理批、非连续位置、非 append、非普通 logits 和包含两批但预算不足。

P01-56 标准绿测已完成：隔离 CPU Release 共 298 个构建步骤，`test-dsv41-handoff-boundary` **1/1**（1.61 s），外层退出 0。日志确认 `DSV4.1 lookahead: 9+8 positions, 4 outputs, KV unchanged until apply`。`p01-dual-lookahead-build.log` SHA-256 `aaef0abf2a2d83365b75b4639eb5ad16e20c8cdb36141ca37b9d43fc9dbda4bc`，`p01-dual-entry/build-linux-cpu/bin/test-llama-archs` SHA-256 `ecba3c9ea4502db64174ee45dcc128cccf246d0fff653945cf86fffa9b1fc966`。后续复用该标准 build 进行入口改造的增量验证。


### P01-59 · 标准 `llama_decode` 双批原生对照

在隔离树 `p01-dual-entry/engine/tests/test-llama-archs.cpp` 的 `test-dsv41-handoff-boundary` 加入真实 C API 对照：CPU 小模型 `B=17,U=9`、普通显式 Prefill phase。原生一次调用 17 token 与分别调用 9、8 token 各执行同样的两个物理图；从末层路由张量观测 `9+8`，收尾退出 Prefill 后追加同一 token，观测 `9+8+1`。四个稀疏输出位置 1/7/12/16 同时按输入位置、负索引和连续输出指针验证；两组完整 F32 logits 逐位相同。末层 108 个 Top-6 ID 和权重位、Prefill 序列快照、追加一步的 128 维 logits 与最终序列快照均相同。该对照固定 P01 接入后的可见输出和状态标准。

标准增量构建 `test-llama-archs`、`ctest -V -R '^test-dsv41-handoff-boundary$'` 退出 0，CTest **1/1**（1.91 s）。完整日志 `p01-dual-decode-baseline.log` SHA-256 `ae2ab8c9cfaef55e3327a7c55f27f6bba78aa91494768c30ad14474658d9a722`。测试新增补丁 `p01-29-dsv41-decode-pair-baseline.patch` SHA-256 `f9a949435ce1232d1d496a13af274ea7236f7ad32adf8334993eff5074c5c18f`：对冻结树先应用 P01-27，再 dry-run 和实际应用 P01-29，所得测试源码与工作树 `cmp` 一致。下一片应让正例能观察到两生产图后的真实宽末层消费，现有原生标记仍保持 9+8+1，避免将两物理图误计为聚合。


### P01-60 · 预分配双批交接载荷

在现有 `engine/src/ssd/prefill-handoff-tensors.h` 增加 `prepare_grouped` 和 `append`。每项声明真实 token 轴：尾随维度必须为 1，F32/I32 连续且行字节与声明一致。核算所有项的总行字节后再分配载荷；按连续行偏移接收两张生产图，校验完整段后才复制，同步后再读，齐行才对既有 `restore` 可见。保持单批接口。已验证预算少 1 B、非末尾轴、未分配输入、乱序/重复追加、相同字节数但维度不符、半成品恢复和超出结尾均拒绝；2D Top-6 ID 和 3D 权重真实生产结果通过独立图恢复。CPU Top-K 原算子主动交换前两个槽（`ggml-cpu/ops.cpp:8738–8746`），因此对照记录原始槽序，并独立检查集合，不依赖降序假设。初调时夹具未把 `carry` 残差加入图，修正两张生产图后 `set_prefix` 才有合法缓冲。

红测 `p01-dual-payload-red.log` 为缺少新接口，最终标准 CPU Release `ssd_prefill_handoff`、`ssd_prefill_pair`、`ssd_prefill_handoff_graph`、`test-dsv41-handoff-boundary` **4/4**；日志 `p01-dual-payload-verified.log` SHA-256 `a02f24c5dd1682ac62647b97a684c497b7a3bfe1ed392912df61463f6118169f`。补丁 `p01-30-grouped-handoff-tensors.patch` SHA-256 `c01258ce8c2930deb500c94fcb16f039f22f4a84c58fd6c269ecc26ac043ff5b`，在冻结 P01-26 的副本上实应用并逐文件 `cmp` 通过。下一步把该组件用于实际双批入口和既有尾图计划，继续验证提交前预算与提交后失败处理。


### P01-61 · 模型构图器按合并批宽创建末层输入

`p01-dual-entry/engine/src/models/deepseek41.cpp` 的 DSV4.1 尾图构造器用真实生产图输出作为类型和非 token 维度的模板，按合并 `ubatch.n_tokens` 创建彼此独立的输入。七个张量的 token 轴是 `{1,2,1,1,2,1,2}`，要求各生产张量同行数、token 轴后全为单例，生产宽小于等于消费宽。同宽时仍按原 `ggml_dup_tensor` 的维度构造规则。真实小模型测试用 9+8 视图并保留四个稀疏输出，直接将首批 9 行导出交给 17 行末层图；旧路径红测在 `ggml_reshape_2d` 的元素数断言退出，新路径七个输入均正确扩成 17 行，非 token 维度及类型不变，logits 恰四行，首批仍可撤销，KV 状态与原快照一致。标准 CPU Release 增量构建与四项 CTest **4/4**。

补丁 `p01-31-dsv41-wide-tail-shape.patch`（`1cfa9835b91d33b3ac80bded4e802a8f657f05353632f423be29d00051048ece`）对应用 P01-27、P01-29 的冻结副本验证，测试编译另依赖 P01-28 的 pair 头。红/绿日志 `p01-dual-wide-model-red.log` / `p01-dual-wide-model-verified.log`；绿日志 SHA-256 `dfcb2b9f866359b0144ba82e20908618c90ebb3fa7fa5f84b45014515778ded0`。该切片覆盖真实模型构图与同宽回归，双批运行期仍需接入 arena plan 和载荷。原版 128K 最新完整快照 86758/131072，820 个完整微批（366 个单行），专家读 13642957197312 B，尚未进入 Decode。


### P01-62 · 交接载荷的分配前精确计量

`llama_ssd_prefill_tensors::grouped_bytes()` 在生产图仅有元数据时计算载荷数据字节数，与 `prepare_grouped` 共用形状、token 轴、行字节、预算和单向量上限检查。逐项以除法判界后才相乘，保持累计预算和乘法不溢出；载荷数据分配前完成全量校验。返回的是载荷数据字节，控制对象和 allocator 开销另记。后续托管路径可按 `grouped_bytes → take_room → prepare_grouped → commit` 接主机预算。

CPU 图验证 3 行 × 两项 × 每行六个 4 B 元素 = 144 B；143 B、错误轴和 `INT64_MAX` 行全部拒绝。红测 `p01-dual-payload-bytes-red.log` 定位缺少接口；含真实图交接、单批回归和 DSV4.1 边界在内的标准 CTest **4/4**（日志 `p01-dual-payload-bytes-verified.log` SHA-256 `dd2a58617ad7eeec00ac0b0e78cb75bde34ca5eef614975c7e3da74591913fd8`）。补丁 `p01-32-grouped-handoff-budget.patch`（`114b27bf43ebf2c1d4e2c7ea5fc7ba94652042b34883012544a0f4fc5b4aa2db`）在 P01-30 后实应用，两文件逐字节一致。源码核对确认第二批生产图必须用推进后的 KV 上下文：`get_csa/hca/lid_plan(ubatch)` 在实际运行时仍读取内部 `i_next`，仅传入第二批的 token 视图不能切换压缩计划。


### P01-63 · 普通 `llama_decode` 的实际双批末层合并

隔离树 `p01-dual-entry` 在 `INFERSSD_P01_PAIR=1` 下，接受显式 Prefill phase、同一 `llama_decode` 的恰好两物理批、单序列连续 append、普通 logits、CPU/主机加速后端、驻留模型。首批先准备交接载荷和宽消费图，detach 消费计划；两个生产图使用当时的 KV 视图依次提交，逐后端校验同一计算 arena 容量与计划可交换性；合并数据后 swap 计划并执行宽末层。一次交付按原 allocator 顺序的全部 logits。首次准入误判是本机同时登记 CPU 与 ACCEL；使用设备类型和宿主缓冲判定，并逐后端检查容量后通过。提交前容量拒绝走原路径；提交后的异常隔离涉及序列，故障注入和性能仍待专门验收。

标准小模型同配置对照：开关关闭或分两次提交为末层 9+8，打开且一次提交观测 `prefill pair: committed rows=17 first=9 second=8 outputs=4`，callback 断言末层 17+1、路由仍 9+8+1。108 个末层 Top-6 ID 与权重位、四处完整 FP32 logits、Prefill 后 KV、追加一步 logits 和最终 KV 全部逐位相同。测试缺代码时红在真实末层宽度（`p01-dual-runtime-red.log`）；开关打开真实 CTest **1/1**（`p01-dual-runtime-host-backends.log`，`1c881a0d217dd09ccb55013841002645371107b654e4b52153ca1dbaee6a1596`）；默认四项 CTest **4/4**（`p01-dual-runtime-default.log`）。补丁 `p01-33-dsv41-resident-runtime-pair.patch`（`36739e16055f9fcf9a903b928549c9be0ba7d3999a41fc8512593ca2eaeac476`）在叠加 P01-27/29/31 的副本通过 dry-run、应用及三文件 `cmp`；构建按顺序叠加 P01-27～33。真实 SSD 托管预算、逐层读取和光标失败恢复为下一验收阶段。


### P01-64 · 标准双批入口提交后取消与非空检查点重放

在 CPU 驻留真实模型图的 `llama_decode` 上先保存两个 token 的序列检查点。打开 `INFERSSD_P01_PAIR=1`，两张 9/8 行生产图完成后，在 17 行末层 `ffn_moe_out` 的实际回调返回 false。返回码 2，取消命中恰一次，未进入 `result_output`，受影响序列已失效。通过 `llama_state_seq_set_data_ext` 恢复两 token，序列快照逐字节一致。取消前两批的 102 个 Top-6 ID/权重位与重放一致；重放后的四处完整 logits、Prefill 后和追加一步后的序列快照、追加 logits、合计 108 个 Top-6 槽对照同前缀原生分批计算，均逐位相同。

显式开启的标准 CTest **1/1**，日志 `p01-dual-runtime-cancel.log`（`288223b2cac92c03a52d21e55acbbc4ae025b176e6ba5ea7aa465d92d00a80c1`）；关闭后四项标准回归 **4/4**，日志 `p01-dual-runtime-cancel-default.log`。测试补丁 `p01-34-dsv41-runtime-pair-cancel.patch`（`100fc455588844ac6c3a917b00ec3cb06b81fc6e478350fa890368ea6bf3a5ab`）在 P01-33 后经过应用与文件 `cmp`。这是消费阶段取消的数据；生产阶段取消点、托管 SSD 票据和读量复核后续独立验证。


### P01-65 · 标准 C API 首次真实 SSD 托管双批

`p01-dual-entry` 的 opt-in CPU 双批新增托管路径：按真实生产图元数据精确计量载荷，通过 `take_room()` 申请 host 票据，分配后提交；首批前使用原 SSD 预算/工作区机制准备 17 行消费图和可 detach 的共享 arena 计划。两张生产图在各自已推进的 KV 上下文中校对计划可交换性；使用原专家运行时执行，原生 phase 和 refit 计账。生产失败清理复用原图回收，并释放托管 workspace 和 pass。每张物理图有自己的路由位置戳，末层按一次 17 行的物理事件记录，不重复计字节。

标准 `test-llama-archs --dsv41-handoff-boundary -s 42` 从本地生成六层 Q8_0 小模型，`B=17,U=9`、0 VRAM 预算/0 lookahead/0 预取。使用 `INFERSSD_P01_SSD_FIXTURE=1 INFERSSD_P01_FIXTURE_PAIR=1 INFERSSD_DEBUG=trace,routes`，以 `INFERSSD_P01_PAIR=0/1` 控制两组，stdout/stderr 分流。旧实现的红测 `p01-dual-ssd-runtime-red.log` 失败在对照末层宽度（仍是 9+8）。实际打开后，末层一次 17 行、物理事件 **12→11**。末层专家读取请求 **20201472→10100736 B（−50.0%）**，全六层 **134676480→124575744 B（−7.5%）**；其余五层读量相同。六层 612 个 Top-6 原始 ID/权重位按层和位置逐位一致。四处完整 logits、序列状态和追加一步的合并摘要均为 `679a4f932ec1624d`。字节数来自引擎专家读取计数，吞吐及物理设备统计另测。

数据 `benchmarks/wsl-baseline/p01-dual-ssd-runtime-20261215T222835Z-W0w3Cu/verified.json`，两组独立 stdout 记录完整路由表，默认标准 CTest **4/4**。补丁 `p01-35-dsv41-managed-runtime-pair.patch` SHA-256 `81b1ae8869aa31620ce292e3e5847038f240a768c0546b1c29b39f62dc7123df`，依赖前序补丁；已 dry-run、实应用并逐文件比较。后续优先为托管双批做预算拒绝/末层取消对照，再用 C API 短窗口测五片 IQ1_S。


### P01-66 · SSD 托管双批末层取消与检查点重放

六层 Q8_0 托管夹具增加 `INFERSSD_P01_FIXTURE_PAIR_RECOVERY=1`。用两个单行提交初始化检查点，在 9+8 生产及末层专家读取完成后，由 17 行 `l_last` 回调取消。实际返回 2、回调一次，触发位置 18，未到 `result_output`；序列整体失效，保存的两 token 快照逐字节恢复。检查点的两个单行会写入 `ssd.prefill.layer`，两组单独核对其 12 个事件，不混入目标段。取消段 11 个专家读取事件、124575744 B，与重放段相同；取消与重放的 612 个 Top-6 ID/权重位逐位一致。与同前缀原生组相比，重放后六层 Top-6 同样逐位一致；四处 logits、KV、追加一步的合并摘要两组为 `29ac2aa90c7b855c`。原生及重放读量分别 134676480 B 与 124575744 B，取消已完成读取单列。

对照见 `benchmarks/wsl-baseline/p01-dual-ssd-recovery-20261215T223214Z-TAuvoa/verified.json`（`9e03b967e81376f4c9b182085fa24756114416345750531a9f3ec69279753993`）。默认标准回归 **4/4**。测试补丁 `p01-36-dsv41-managed-runtime-recovery.patch`（`235785b5bd58c8bb78e6b559e094aa24e473149728318f1aec1985542c560718`）对 P01-35 后的测试文件实应用与逐字节比较通过。下一环节：托管票据拒绝对照与五片 IQ1_S 短窗 C API 实验。


### P01-67 · 托管双批交接票据拒绝与原生回退

`check-p01-runtime-pair-refusal.py <build-linux-cpu> <新结果目录>` 用标准 Q8_0 小模型测试的影子编译和原 Release 库，只在单个上下文临时替换 `cpu_api->take_room`，对一次 `host=176528, device=0, pages=UINT64_MAX` 返回资源拒绝，无拨款；其余调用转发真实 API，测试离开作用域恢复原函数。这样可验证真实 `process_dsv41_prefill_pair` 的调用方和 precompute/arena 清理路径，无须改变主机内存压力；没有改标准引擎源码。两组使用相同两 token 检查点、17 行稀疏输出和追加一步。

开关关闭基线与开关打开且拒绝票据均完成 12 个物理读取事件；末层 20201472 B、总量 134676480 B，逐层 612 个 Top-6 槽位的 ID/权重位相同，输出及序列状态摘要 `29ac2aa90c7b855c` 相同。观察到唯一一次明确拒绝标记。脚本 SHA-256 `399f17d5bb5db3ceb496350a732cdc471e6d1dd490ae09329f3c2a71947de241`，证据 `benchmarks/wsl-baseline/p01-runtime-pair-refusal-20261215T223436Z/verified.json`（SHA-256 `2547919fdebcbdda1d8ed8eeddaa8d42f7a74ea59f757a44664ac7f227d0648c`）；stdout/stderr 分开。用固定工具链 `PATH=$w/toolroot/usr/bin:$PATH`、`LD_LIBRARY_PATH=$build/bin:$w/toolroot/usr/lib`。下一步为五片 IQ1_S 标准 C API 短窗口制作固定驱动和串行启动器。

原 128K 最新只读快照 **87152/131072**，完整 1214 个微批，其中单行 760 个，累计读取 14353483538432 B，末批 32 层在途，尚未进入 Decode；排队的五片切图任务仍等同一共享锁。


### P01-68 · 五片 IQ1_S 标准 C API 短窗驱动

`benchmarks/wsl-baseline/p01-real-pair.cpp` 从显式五片路径调用 `llama_model_load_from_splits`，固定 CPU 8 线程、`-c 2048`、mmap、defer experts、无 repack/设备 offload、零 VRAM 预算和预取。固定已有 17-token 文档提示，普通 `llama_ssd_prefill_phase` 后一次 `llama_decode` 提交 17 行、物理 U=9，以 1/7/12/16 四处输出对照正负索引。再执行一次相同的强制追加 token。保存 `tokens.i32`、`forced.i32`、5 行完整 `logits.f32`、两份序列快照、专家遥测，日志分报 Prefill/Decode。运行前要求输出目录为空，`--check` 只校验路径与 SSD options。

使用 `c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -I "$s/engine/include" -I "$s/engine/ggml/include" <驱动> "$b/libllama.so.0" -Wl,-rpath,"$b" -o "$s/build-linux-cpu/p01-real-pair"`，`s=$w/p01-dual-entry`、`b=$s/build-linux-cpu/bin`。显式链接固定库版本，`ldd -r` 无错误且指向隔离树。五片真实文件路径通过 `--check`，乱序、无效提示和坏参数均被拒绝。源码 SHA-256 `d0bfc661e6e15ba46f06b5353b55ade74a8add56408132373be525f4be160abc`，二进制 `ec01a6938c179cfc0e3f2166fe5ca8970e9577f6696a78c1348727f30939ffe2`，绑定 libllama `1509cf2c5096fcdf4250669c200066d5cd3e1ccbac4dbb56d8d517be66f23222`；提示锚点 `p03-model-flash-fixed-20261215T185003Z-u4K6G7/prompt.txt` 哈希 `d2175771ccb5c7feccf6f62ad0cc32ea0e9e6cb7f3381be83e046265e52bd571`。正式模型加载和 A/B 仍需共锁启动及独立校验。


### P01-69 · 五片短窗对照启动器与共享锁排队

`benchmarks/wsl-baseline/run-p01-real-pair.sh`（SHA-256 `4a7bda7789e0f1c3917e7c9aa79380f264e587cd21a664654834c52e10deb598`）固定源码/探针/提示词与四个实际运行库的 SHA-256，要求 `ldd -r` 四个库均在隔离 CPU 树。复用同一个模型实验锁和已有 12 GiB 可用内存、D 盘 8 GiB 余量门槛；每个实验的自身超时 1200 s，监测 WSL `MemAvailable`，低于 3 GiB 结束本实验。实施 `INFERSSD_P01_PAIR=0`、`=1` 串行对照，stdout/stderr 和遥测分别保存，用 `cmp` 校验固定 token、完整 logits、两份 KV，要求开关两组分别出现 0/1 次限定的合并标记。真实读取量和逐层路由将用独立验收器分析。

WSL `bash -n`、`--check`、无参锁忙返回 73 及非法参数返回 64 已执行。任务 `本地作业` 已启动，排队日志 `p01-pair-real-queued-20261215T223822Z.log` 明确记录等待共享锁，最多 12600 s。全模型数据仍待运行和验证。并行已有五片单批切图任务与 128K 原版长测不受干预。



### P01-70 · 五片 9+8 双微批 A/B 独立验收

`benchmarks/wsl-baseline/verify-p01-real-pair.py <p01-pair-real 结果目录>` 固定核对：两组正常退出；合并提交分别 0/1；基线 9/8 行各执行 40 层、候选各执行 39 层后末层合并 17 行；每条物理读取与相邻路由事件按 `seq`、层、宽度配对，校验单序列、连续位置、每批稳定标识及同 KV 世代。按 `(layer,position)` 对齐 680 行路由，逐槽核对 4,080 个 ID/原始 IEEE 754 权重位；六个专家互异、权重有限为正且和约 1.5。先确认前 39 层逐批 `read_bytes` 完全一致，再独立计算末层与总读取请求字节及节省率，零节省照实报告。`read_bytes` 的口径是引擎专家读取请求量，设备 I/O 另测。

命令行验收也按大小逐块比较输入、强制追加 token、完整 5×129280 F32 logits 和计算前后两份序列状态，保存各文件 SHA-256，遇差异给出首个具体字节或路由槽。验收器 SHA-256 `2119fcf919f23533ceea9e29114f4ec9c79ca764aeb7bb1a95de90ec0d40db27`，测试 `test-p01-real-pair.py` SHA-256 `24cc0a8646c67ac65139f80e0193c740c426789845831c169690148413c8bb48`。WSL `python -B test-p01-real-pair.py -v` 先见预期模块缺失，再通过 **6/6**（含完整 40 层 CLI 对照、状态位差与缺失提交拒绝）。历史六层 Q8_0 归档原始 612 槽经独立读回一致；该夹具权重和约 1.0，因此五片验收器按目标模型 1.5 的合同检查。40 层回归使用合成数据；五片真实 A/B 仍在共享锁队列，正式核验时成功后再保存验收 JSON。



### P03 · 86.4K 二次回退：准入分流与可判别的放置假设

复核原版五片 `cuda-retrieval131072-20261215T201912Z-SoqyAn/server.log:113137–113164`：120 行已提交到层 39，下一次 8 行在实际 `process_ubatch` 中被放置保护拒绝；4 行在独立 `graph_reserve` 探测中遭同一保护（`n_ctx_reserve=86528`）。1 行探图成功，CUDA0 arena 为 **277.92 MiB**，CUDA_Host arena 为 **192.34 MiB**。这两次拒绝发生于 `ggml_backend_sched_prepare_graph` 成功之后、图内存提交之前；上层复用“failed to allocate compute buffers”并不对应这两次的 CUDA 分配失败。第一次 128→120 行才有明确的 CUDA arena 短缺。源码 `llama-context.cpp:4539–4548,6338–6392,6805–6817`：单序列单行不满足 `prefill` 判定，走记录 Decode 放置的分支；`record_decode_gpu_nodes` 若已有有效快照则保留它（`:6279–6295`），所以单行通过本身不能证明它恢复了三个节点的原始 CUDA 放置。回退的 1 行写入 `cparams.n_ubatch`、`cpu_prefill_selected_ubatch` 和 `probed_ubatch`（`:3849–3852`），符合后续一串单行的实测行为。

在固定原版 `7da63328…`，`deepseek41.cpp:810–813` 的 `idx_weights-20` 是 BF16 投影之后的 `SCALE`，CUDA 的 `supports_op` 将 SCALE 列在无宽度限制的 true 分支（`ggml-cuda.cu:7358–7365`）。默认 32 行门槛只控制 `offload_op`（`:7517–7535,8431`）：普通 host 权重的 `MUL_MAT` 在有 GPU 激活及通用自动卸载两条分支上都要通过门槛（`ggml-backend.cpp:1097–1114,1251–1277`），随后 SCALE 会受分图和输入来源影响。门槛对 1/4/8 行都为 false，单靠这个条件无法解释一份有效 Decode 快照为何把同名 SCALE 记为非 host。另一个易误判点：`ggml_backend_sched_ssd_set_dense_decode` 在本版本是空操作（`:5495–5497`）；它在调用路径中的参数变化不会切换密集权重流。存在不受门槛约束的权重流 `1.drv`、已有缓冲优先分配及跨节点扩展，需用真实投影、激活及相邻节点的调度原因判别。

短图验证顺序：固定 8 行/host 激活，先仅切换默认→4，查看 `idx_proj-20` 的 `1.wgt0 / 1.off`、`idx_weights-20` 放置与其源缓冲；再固定门槛改激活 host/device，检查 `1.off-src` 及下游是否联动；用 1 行（两门槛均未放行）与 32 行（两门槛均可放行）作控制。短图能测试普通 CPU 权重分支，但它没有 SSD hooks、真实 LID 缓冲或完整前后节点。五片短窗要在同一历史容量和同一权重设置下同时采集 Decode 参考、4/8 行 Prefill（及 32 或 120 行对照）的 graph UID、节点放置和源缓冲，并对照 `reserve_compute_graph` 的三个完整节点名；落到 CPU 与不支持 CUDA 分开判断。当前缺失的是这份真实配对放置证据，先保留放置保护，读量与输出验收仍沿用完整 Top-6 基线。



### P03 · CUDA 短图限时排队与 128K 中途快照

`benchmarks/wsl-baseline/run-p03-indexer-cuda.sh --wait-lock` 现可在既有 `/home/user/ds1214-lab/d02-cuda-factorial.lock` 上限时等待 12600 s，失效返回 75。无参锁忙即退与 `--check` 矩阵入口照旧。锁通过后才初始化 CUDA 并运行 18 例 placement 准备；128K 基线、五片切图与五片双微批仍共用同一锁。启动器 SHA-256 `2918824ac4727bba0b864b0bb9215a87755da8f71d74088c8626ea938bb1129f`。

WSL `bash -n run-p03-indexer-cuda.sh` 和 `python -B test-p03-indexer-cuda-queue.py -v` 通过 **3/3**。红测为新参数原先退出 64；绿测用隔离目录及真实 `flock` 验证等待，保留非阻塞返回 75、18 个唯一矩阵条件及非法参数否决。测试 SHA-256 `e4494ca20b1c751c8c73f46cd1a176c66df59ad26f3d4d14d962c759735c9cf6`。正式任务 `本地作业`（外层 timeout 13300 s），排队日志 `p03-indexer-queued-20261215T224308Z-vka0tB.log` 已记录等待锁，后续以独立目录的 CUDA `verified.json` 为验收依据。锁获得顺序由实际运行日志决定。

`nice -n 15 python -B snapshot-long-prefill.py cuda-retrieval131072-20261215T201912Z-SoqyAn`：已完整输入 **87315/131072**，完整微批 1377（其中单行 923），剩余 43757。完整微批累计专家读取请求 **14647431331840 B**，其中单行阶段 **1664505487360 B**；末批在途 26 层，Decode 层事件仍为 0。该快照为请求量计数和已提交前缀，继续保留全长回合原始证据。



### P03 · 五片原版准备图入口与 86528 容量锚点

固定 CUDA 构建已导出 C++ `llama_context::reserve_graph_ubatch(width, horizon)`（`llama-context.h:153–155`），即实测 4 行回退使用的入口（`llama-context.cpp:3717–3741`）。该入口重建调度器、设置预留范围，`sched_reserve` 经 `memory_init_reserve()` 用 DSV4 原生 `init_reserve(horizon)` 创建量测上下文（`:1281–1286,2478–2491`）；`llama-kv-cache-dsv4.cpp:609–614,2194–2205` 再按比例和 256 对齐限制 LID 逻辑行。C++ `llama_graph_reserve()` staging 接口在此版本用 `init_full()`（`:8834–8844`），不能替代带明确 LID 截断的回退入口。`nm -D -C` 确认两个符号与 C API；小链接见证用固定原版 headers（含 `engine/ggml/src`）及 `libllama.so.0` 编译通过，`ldd -r` 绑定到原 CUDA 库且无未定义符号。此处验证到链接，模型运行待共享锁。

建议固定原 132096 context、CUDA0/-ngl 8、1 GiB VRAM 预留和原 SSD 选项，五片显式加载；空序列先用 `llama_ssd_prefill_phase(ctx,true,86400,86400)` 配置真实 KV backing（`fit_prefill_cells` 参照序列位置和剩余数，在无前缀时按传入 token 数增长；物理 KV 按 8192 粒度增长），随后直接 `ctx->reserve_graph_ubatch(width,86528)`。86400 向上按 256 对齐为 86528，量测图仍要由 `[reserve_horizon]` 及真实 LID 节点形状确认；每个条件在独立 fresh context 执行，断言调用前后 `llama_memory_seq_pos_max(...,0)==-1`，不调用 `llama_decode`。首选 1/4/8/32，保留 120 行控制。应记录每个 graph UID 的类型、上下文尺寸、全部三节点名称及上游 buffer、层放置策略；同时记录 reserve 是否压缩 KV、迁移或淘汰权重。

对照解释：已有 `decode_gpu_nodes_valid` 时，单行探图不更新参考快照，`drop_scheduler()` 也不直接清除它（`llama-context.cpp:3667–3692,6279–6295`）。因此 86.5K 短窗诊断须分别标出初始化产生的 Decode 放置参考与同容量单行图；不能默认两者是同一份。4 行探图与原日志同为量测图；原日志首个 8 行是实际 ubatch，若准备图未复现，随后再对比原生实际掩码、KV owner 以及有效基线快照。该流程验证真实模型的调度候选，输出正确性和速度由后续含真实历史的推理验证。



### P03 · 五片 86.4K 调度探针驱动与预检

`benchmarks/wsl-baseline/p03-real-reserve.cpp` 可用 `--check|run WIDTH SETTINGS SHARD1…SHARD5`，白名单宽度 1/4/8/32/120。路径校验包括五片有序 GGUF 及规范化目录、原生 SSD 设置解析；`--check` 在初始化任何后端前退出。正式 `run` 要求 `GGML_SCHED_DEBUG=3`，显式加载五片，固定 CUDA0/-ngl 8、单序列、`n_ctx=132096,B=U=512`、8 线程、无 repack/草稿，继承原 128K SSD 设置。按 `model_begin → context_begin → backing_begin → probe_begin/end` 标记隔离调度跟踪；以 86400 请求准备实际 KV，调用原版 `reserve_graph_ubatch(W,86528)`；前中后检查序列未写入。返回 JSON 显式保留 `admitted`，拒绝是待查实验结果，加载/背板/序列异常独立报错。此探针仅准备图。

WSL 原版 CUDA 库编译：`c++ -std=c++17 -O2 -Wall -Wextra -Werror`，包含 `engine/include`、`engine/src`、`engine/ggml/include`、`engine/ggml/src`，显式链接 `libllama.so.0 libggml.so.0 libggml-base.so.0`；`ldd -r` 核对五个库均来自固定 CUDA 构建。探针产物 `/home/user/ds1214-lab/p03-real-reserve/probe` SHA-256 `8caf3f151c9b1f599fe17c58b61fc160457c0c70e054e875d9b0b91047397dce`；源码 `789e20e0652a5252a6542cc9e02ee90e11cbc379d2a04b2424e6e16727a774ba`；配置 `5e9fd77b53c1734f5b251edcb342b0a980f5160484a1f2e94bfa44348007ce71`。`test-p03-real-reserve.py <probe> -v` 先确认驱动缺失，随后 **3/3** 覆盖五档参数、真实路径、坏宽度、错片序和缺失配置；无调度跟踪时 `run` 在后端初始化前拒绝。真实权重 CUDA 短窗尚待共享锁启动器串行执行和独立验收。



### P03 · 五片 86528 调度矩阵冻结与共享锁排队

`benchmarks/wsl-baseline/run-p03-real-reserve.sh` 逐进程采集 1/4/8/32/120 行，固定探针、原版源码、配置和五个运行库哈希。`--check` 输出矩阵，`--preflight` 核对版本、实际链接和五片路径，正式开跑使用既有 `/home/user/ds1214-lab/d02-cuda-factorial.lock`。进入时要求 WSL 可用内存 ≥12 GiB、D 盘可用 ≥8 GiB；每例限时 300 s、每个文件上限 256 MiB，内存低于 3 GiB 时仅关闭本例。归档命令、原始调度日志、JSON、退出码、内存采样和复现哈希。

`bash -n`、`python -B test-p03-real-reserve-launch.py -v` **2/2**（包括隔离真实 flock），`--preflight` 五档及五库通过。启动器 SHA-256 `3ebaac6ee3106cdecf9b1cefe00ee596c3424bd8a0fe18c901ad774d5bf0e347`；测试 `5fe4e6d3afbaae3cdccee87fd685faaa85f9f9c80ade80a1627ccc1ff635659b`。任务 `本地作业` 指向 `p03-real-reserve-queued-20261215T224645Z-NU14Oj.log`，已确认等待锁；等待上限 12600 s、外层时限 14400 s。五片放置待真实 CUDA 日志证实。



### P03 · 五片调度矩阵离线证据验收

`benchmarks/wsl-baseline/verify-p03-real-reserve.py <运行目录>` 读取固定五档矩阵、退出码、JSON 和原始日志。严格核对 `model_begin → context_begin → backing_begin → probe_begin/end`，归类初始化、KV 背板、目标宽度以及探测区内的单行图；从 `idx_weights-20` 的 32 头 SCALE 验证行宽，从 `idx_score-20` 各 tile 元素总数独立核对 86528 LID 逻辑历史位置。保留 graph UID、CUDA 支持与主动卸载标志、后端、分图原因、源缓冲及可能的上游节点。放置保护的计数和首个节点从引擎日志提取，不据此猜其它节点；`admitted=false` 是有效结果，超时、错形状、状态不一致或日志截断阻止整矩阵验收。

验收器 SHA-256 `d46957bee95fdfd07f811e708306cb47c99766923a961d1c89c4c31e42e5df94`。`python -B test-p03-real-reserve-log.py -v` 先见预期缺模块，后 **3/3**；`python -B test-p03-ggml-placement.py -v` **4/4**，包含已存档真实 CUDA 调度日志。另以完整五档合成数据运行 CLI 成功，注入 32 行退出 124 时按该组拒绝。真实五片矩阵仍在共享锁队列；CLI 结果成功后再归档，逐组失败日志独立保留。



### P02-4 · 五片主干索引继承与裁剪后的坐标合同

用已归档的五片引擎事实 `benchmarks/wsl-baseline/cpu-facts-20261215T132634Z.json`，按固定版 `p02-owner-split/engine/src/llama-model.cpp:8293–8328` 的三个权重探针确认：压缩 KV 与 index K owner 均为 2/8/14/20，查询索引源为 2/8/14/20/24/28/32/36。从 20 到 39 的压缩比均为 1，SWA 128。后半查询消费 20 的共享历史，一般 Top-K 按最近索引源继承；当 `n_comp > 2048×8` 时，24/28/32/36 的新索引还依赖 20 的同位置候选块（`deepseek41.cpp:832–842,925–954,1234–1260`）。总共三个独立域：owner KV/index K 的历史行、普通 Top-K mask/idx 的查询行、候选块的查询行。

以 `N=16384`、末位输出和保留末 134 个 raw 行的合同，独立按 `raw_l=max(134,complete_l+127)`、`complete_{l−1}=raw_l` 复算。20/24/28/32/36 的完整查询末尾宽度为 **2420/1912/1404/896/388**，第 39 层为 1。20 的候选流启用时，24/28/32/36 读取源的查询偏移为 **508/1016/1524/2032**；39 的普通 Top-K 只读 36 的第 387 行（单个全宽逻辑分组、零基行号）。具体候选模式由 `n_comp` 守卫决定，32K 是检验候选路径的另一个长度档。若物理 `U=512`，第一处第 20 层查询 `[13964,14336)` 对应原 `[13824,14336)` tile 内偏移 140。所有 offset 计算用 `reader_abs − source_abs`，再加各自本地 query tile offset；不能拿裁剪后的局部 `i0` 直接索引原 20 层张量。用 32K 同结构时绝对位置平移、这些尾部相对偏移不变。

源码另有一条独立约束：`deepseek41.cpp:1044–1050,1250–1259,1290–1304` 生成 I32 Top-K 时将 raw slot 与 compressed row 打包到同一坐标，`ggml-cuda/top-k-mask.cu:154–183` 对 compressed 条目添加 `n_raw` 偏移、raw extras 直接转发、`-1` 必须保留。仅缩查询维时，可在相同 key 布局上切列；若重排 raw 环映射或改变 `n_raw`，应在相同布局重造稀疏索引，或用经过验证的 raw 槽映射和 compressed offset 分段重新编码。F16/F32 路也必须分别保留 raw/comp 两段因果 mask 与有效列宽。当前 raw 元数据按 `ubatches_write` 批统一应用（`llama-kv-cache-dsv4.cpp:1769–1783`），删除投影行之前要验证提交后每个承诺可读取的槽有对应内容。

最小真实图接入建议：先只缩层 39 的 Attention query/读取视图，完整保留 raw 写入域与当前 key 布局，从层 36 的 top-k 取同一绝对位置；对照保留末 logits、raw 槽与至少一步追加。测试采用查询起点不对齐的输入，分别覆盖 dense mask 与 I32、以及 16K 边界和 32K 候选路径的短窗口证据。之后再缩 raw 投影域或推广到更早层；源图中这些坐标尚未接入生产裁剪。



### P02-5 · 绝对查询坐标的 ggml 行视图

在独立 `p02-owner-split` 加入 `engine/src/models/dsv41-query-view.h`：为单流二维 F16/F32/I32 的 mask 或索引张量传入源、目标绝对行域，计算 `(query.begin-source.begin)×nb[1]` 的 ggml view。保留 key 轴、原始行距和索引位；全宽返回原张量。对空区间、越界、源形状、非单流及不支持类型拒绝。测试真实 CPU ggml：带 padding、嵌套偏移的 I32 切片经 `ggml_cont` 计算后，raw 槽、compressed 编号及 `-1` 逐位一致；F16/F32 dense mask 保留字节；附有无效域测试。已纳入标准 CMake/原生 CI 测试目标。

先见缺头文件红测，原生 CPU `test-dsv41-query-view` 标准目标构建成功，相关 **CTest 5/5**（含尾闭包、候选 Top-K、KV 增长、Engram 布局）。实测日志（本地记录 `benchmarks/wsl-baseline/p02-query-view-columns-20261215T225005Z.log`）。可重放补丁（本地记录 `benchmarks/wsl-baseline/p02-query-columns.patch`） SHA-256 `9291a9d93f7028def31ff2e9922312ad5050bd3e931495496dddad671bc09650`；在独立重建的上一阶段 CMake 和空新文件状态上 apply check、实应用与三文件逐字节比较成功。下一步接第 39 层保留完整 raw 写入的 Attention 查询路径，验证实际 logits、序列状态与追加。



### P02-6 · 真实 DSV4.1 图末层查询红测与恢复基线

`benchmarks/wsl-baseline/p02-final-query-parity.cpp` 用原生随机权重的六层 DSV4.1 夹具，先提交 127 行，再用一个 17 行微批跨位置 128，观察末层 `q-5`、`kv-5` 的真实执行宽度。固定末位绝对位置 143，Flash 强制 off/on 两档，保存完整 128 词表 logits、序列快照、直接追加和从快照恢复后追加的 logits/状态。每个候选字节记录将与同分支基线比对，末层必须观察到 1 个 query 和全部 17 行 KV。

证据在 `p02-final-query-red-20261215T225249Z-t8BZOv/`。原版与 owner-split（关闭裁剪）均观察到 Q=17、KV=17，证据包逐字节相同，SHA-256 `36f736ed56545d91f70e7f1080aa159a0e0889a70fa2b4735bf272a36b73053b`。Flash off 时直接/恢复追加有 13/128 个 logits 槽位位差，追加状态字节也不同（大小同为 210788）；Flash on 时两路径完全相同。此差异两个库均复现，验收让两种追加路径分别与自己的基线逐字节比对。打开待实现的裁剪开关后，当前库因实际 Q 仍为 17 在指定查询宽度条件失败（退出 1）；通过了 raw 17 行条件。后续实现只修改末层图，按该测试逐路径核对。



### P02-7 · 末层单查询实验图与位级验收入口

在 `p02-owner-split/engine/src/models/deepseek41.cpp` 接入默认关闭的 `INFERSSD_P02_FINAL_QUERY=1` 实验路径。当前准入要求 `LLAMA_GRAPH_REUSE_DISABLE=1`、单序列文本、真实微批、唯一末位输出、因果图及驻留专家，末层为共享压缩历史的读取层。要求关闭图复用是因为现行复用键只在 sampler 场景比较逐行输出标记，不能安全将末位专用图改写给中间位置请求。全宽 raw KV 投影、RoPE 和原定物理写槽保持；Q 与逆 RoPE、Top-K/dense mask 取同一末行，HC 的 residual/comb/post/pre-mix 对齐后续末位 FFN。固定位置 RoPE 原始值由输入张量切片带入。

p02-final-query-experimental.patch SHA-256 `06ab72f1a127b2a6f128f29d827a0f143566c8b0ad5e602a4238b788d68bb001`。依赖 `p02-owner-query-view.patch` 与 `p02-query-columns.patch`；由原版加 owner-query 补丁重建基准源后，apply check、实应用与源码逐字节比较通过。`models.h` 内容仍与阶段基准相同。标准低优先级 CPU `llama` 构建任务 `本地作业`，日志 `p02-final-query-build-20261215T225501Z.log`。构建完成后用 P02-6 的探针，两个组均设 `LLAMA_GRAPH_REUSE_DISABLE=1`，分别切换 P02 开关，对照 Q=17/1、KV=17/17 和完整逐路径输出文件；构建及模型验收当前仍在途。



### P02-8 · 层级输出准入修正与 128K 单行段复算

P02-7 首次构建在 `deepseek41.cpp` 检查 `embeddings_layer_inp` 时拒绝 `!std::vector<bool>`。`llama-context.cpp:105` 默认为每层填 `false`、`:4323` 按层设置，因此准入改用 `std::none_of` 检查是否有任何启用位。相对 P02-7 的单行补丁 `benchmarks/wsl-baseline/p02-final-query-layer-guard.patch` SHA-256 `38f35e3eb557c17312a9328ad40b50dfcec8d14c1c69c19e0a6dfcb9a1169b85`；在固定源依次应用 owner/query、P02-7 后验证能实应用且源码逐字节相同。任务 `本地作业` 已重启标准构建，成功后自动编译和运行 `LLAMA_GRAPH_REUSE_DISABLE=1` 的 base/trim 双 Flash 对照并比较证据包，记录于 `p02-final-query-ab-20261215T225619Z-EX5UnW/`。

原版 128K 只读快照：87000 段继续为单行，已完整到 **87584/131072**，1646 个完整微批（1192 个单行），累计 **15132535746560 B** 专家读取请求，末批 29 层在途，Decode 事件仍为 0。与检查点 183 的时间差 792.079 s、增量 269 Token，实测 **0.3396 tok/s**、约 **1.803 GB/Token** 专家读取请求。按这个片段速度不变估算余下 Prefill 为 35.57 小时；该估算用于定位当前回退策略，不是 128K 容量上限或 Decode 测值。



### P02-9 · 末层读取拓扑夹具与 Flash 位差分解

`p02-final-query-ab-20261215T225619Z-EX5UnW/` 标准构建通过；内存生成的小模型在 trim 档仍为 Q=17。隔离诊断 `p02-final-query-admission-20261215T225811Z-u4VqCh/trim.log` 的 17 行实际图显示，末层 `owner=1,index=1`，其它准入项均符合；原版虚拟加载器的 `files.empty()` 分支会生成形状可用的可选张量（`llama-model-loader.cpp:1451–1486`），单靠 GGUF 元数据不能得到真实读取层。必要条件仍是末层非 owner、非 index source。

`p02-final-query-parity.cpp --reader` 在 `std::tmpfile()` 中用相同小模型的真实 tensor 表重载，仅移除末层的压缩器和 indexer 权重，并断言 C1 KV 和 Top-K 均从前层继承。正式 `p02-final-reader-20261215T225941Z-8PwCBo/` 两个臂均退出 0，Flash off/on 两档 Q **17→1**、raw KV **17→17**。全包 `cmp` 按预期保留失败并拆分为 12 段：Flash off 六段逐字节相同；Flash on 的 Prefill 快照、直接追加 logits/状态、恢复后追加 logits/状态共五段逐字节相同，唯一差分在末位 Prefill logits，123/128 槽位、最大绝对差 8.265487849712372e-09；首个槽位 0，原/候选为 -0.0009213332086801529/-0.0009213355951942503。`record-diff.json` SHA-256 `2ff4374f0f5386a0e6310206e55a267623206a4b616a543d571a0ac53a60dcfa`。下一步对比同一行的 q、kq mask、Flash 输出、HC 和路由，找到首处分歧，当前不放宽原位级验收。实验线程与原版 128K/P03/P01 锁任务隔离。



### P02-10 · Flash 位差的张量级定位

在 `p02-final-query-parity.cpp` 加入实验用 `P02_FINAL_TENSOR_TRACE=1`。回调只在目标 17 行微批抓取末层张量，记录 op、类型、四维形状、stride 和原始字节。`p02-final-tensor-trace-20261215T230051Z-TeUpPW/` 中带记录两组分别和 P02-9 对应无记录 `base.bin`、`trim.bin` 逐字节相同。按 stride 将基线末行与候选单行逐元素比较，全宽张量逐元素全比。两档的 raw KV、拼接的完整 `k_all`、各自末行 mask 和专家 ID 相同。

首个已采样位差是投影后的 `qr-5`：Flash off/on 有 57/64 与 43/64 槽不同，最大绝对差分别为 `1.92085e-9`、`4.65661e-9`。Flash on 的 `q-5` 有 441/512 槽位差、最大 `3.78350e-10`，`__fattn__-5` 有 512/512 槽位差、最大 `2.42033e-6`；最终 logits 复现 P02-9 的 123/128、`8.26549e-9`。证据 `tensor-diff.json` SHA-256 `a122461d30b8577f75193ff35c86ce0ce93020b2b779ad889d58c1b4d57c5145`。末位稀疏索引由原 `LIGHTNING_INDEXER_SELECT` 和候选 `VIEW` 提供，72 个编码值相同；小夹具的专家 ID 也相同。

源码 `ggml-cpu/ops.cpp:10413–10464` 为宽度 1 与多行准备不同的 CPU Flash 条件分支；对本夹具，单行可能触发 `use_split_kv_path`，多行在单线程下不符合 `sparse_verify`。下一步先固定完全相同的 Q、K/V、I32 掩码及参数，从原生 `FLASH_ATTN_EXT` 的输入输出隔离宽度差；另外在 A/B 图内用保留全宽 Q 后切行的路径区分 `qr-5` 前的投影或归一化舍入。当前逐位验收继续以同任务原臂为准。



### P02-11 · 源张量固定的 CPU Flash 宽度重放

`benchmarks/wsl-baseline/p02-flash-width-replay.cpp` 对已采集的 Flash-on 原生 `q-5` F32 `[64,8,17]`、`k_all-5` F16 `[64,1,512]` 与 `kq_mask_idx-5` I32 `[72,17]` 做原生 `FLASH_ATTN_EXT` 重放。用同一张量的第 16 行视图构造单行 Q 和掩码，K/V 完全相同，单线程、F32 累加、I32 sparse mask，两个臂独立使用相同的确定性 sinks；`max_bias=0` 来自实际模型的 `print_info`（GGUF 的 8.0 在引擎加载后为 0，I32 mask 也明确要求 0）。在隔离固定位的 CPU 库上编译通过，`ldd -r` 核对 `libggml-cpu` 和 `libggml-base`。重放输入包 SHA-256 `7d859bbd783b1586fa79537e9efcd32f530aa506f62a8c43ba7878b892d91c9b`；原始追踪、输入包、源码及库哈希归档。

`p02-flash-width-replay-20261215T230155Z-8AlvHi/result-fixed.txt`：原生 17 vs 1 行 **512/512** 个元素不同，最大绝对差 **2.41794623435e-6**；`plan.use_ref=true` 的 17 vs 1 行 **0/512**；原生 17 行和参考 17 行 **0/512**，原生 1 行和参考 1 行 **512/512**。在同一末位 Q/K/V 与掩码条件下独立证实，单行原生 Flash 计算分支本身足以产生差异，与 `qr-5` 先出现的另一路舍入分开验收。下一步用仍保持多行分支的最小 queried width 对照固定 Q，再评估是否值得引入局部保持精确算子选择的接口；不全局更换后端精度或默认分支。



### P02-12 · CPU Flash 查询宽度扫描

`p02-flash-width-replay.cpp INPUT_BIN --sweep` 固定 P02-11 的 Q、K/V、I32 掩码及 sinks，取每个宽度的连续后缀，逐位比较末行输出。对齐同一原生单线程 17 行锚点，测试宽度 1–17、线程 1/8、原生/参考共 **68** 组。原始单线程四对照输出也逐字节复现。

- 原生单线程：2–17 行的末位都逐位一致；1 行为 512/512 位差、最大绝对差 `2.41794623435e-6`。
- 原生八线程和两个参考线程档：1–17 行全部逐位一致。

本图稀疏掩码宽 72；`ggml-cpu/ops.cpp:10416–10422` 中长度不足 128 时单行分支仍可由 `nth==1` 启用，而 `ggml-cpu.c:2667–2672` 令 Flash 任务数随线程变化。两行是这组输入下跨两线程档的最窄原生候选宽度，相对 17 行少 15 行 Flash 查询。真实 1214 的稀疏范围、线程及 Q 投影另需用整图核对。证据 `benchmarks/wsl-baseline/p02-flash-width-sweep-20261215T230306Z-fwUwTi/sweep.txt` SHA-256 `a580f05a996571bca1850a65eddb569570ab8396fcf6858622746bcc9f77a804`；绑定库和源码见同目录 `run.sha256`。下一切片固定全宽 Q 投影并在进入 Flash 时取末两行，随后只保留末位的 HC/FFN，独立验证端到端位级差异。


### P02-13 · 全宽 Q / 两行 Attention 的模型级差分

六层 CPU 最后层 reader 夹具 `--reader`：先用未识别 `INFERSSD_P02_FINAL_QUERY=2` 的旧库跑红测，末层 Q/Attention/KV/FFN 均为 17，按预期在 Attention 宽度断言退出 1。隔离树 `p02-owner-split` 实验变体保持 `wq_a`、归一化、`wq_b`、RoPE 及可选 Hadamard 的全宽 Q，并在 MHA 前取末两行；位置、继承的稀疏索引及 dense mask 同步取尾部，保留完整 KV 投影与写入。仅取最后一个 Attention 输出进入 HC/FFN。`base` / `trim` / `trim2` 三档实际 Q/Attention/KV/FFN 宽度分别是 `17/17/17/17`、`1/1/17/1`、`17/2/17/1`，两种 Flash 档都通过宽度断言。

- 全包 `cmp` 仍失败。12 段记录中 11 段逐字节一致：Flash off 六段全部相同；Flash on 只有末位 Prefill logits 不同，**5/128** 个 F32、6 字节，最大绝对差 **4.65661287308e-10**。两种模式的 Prefill 序列快照、直接追加和恢复追加的 logits/状态分别与各自基线一致。与 1 行候选的 123/128 位差相比，差异显著减少，逐位门槛保持不变。
- 同分支原迹/加迹两次逐字节复现。Flash on 的全宽 Q/KV、最后位置 72 个 I32 索引、末位 `FLASH_ATTN_EXT`、反 RoPE、输出投影和 Attention HC post 均逐位一致。两档 FFN 输入/归一化、路由 logits、专家 ID、已采样的 routed gate/up/down 与 routed 输出也一致。最早观察到的差异落在**共享专家** `MUL_MAT` 的 gate/up：Flash on 分别 809/1024、794/1024 槽位不同，最大约 `1.16e-9`、`1.05e-9`；共享专家输出最大差 `6.82e-13`。Flash off 同样存在共享专家中间舍入差，但最终 logits 本夹具中逐位一致。该夹具是小型 Top-1 reader，真实 Top-6 SSD/CUDA 路径仍需单独验收。
- 证据：红测、构建与三档输出在 `benchmarks/wsl-baseline/p02-final-two-row-20261215T230423Z-3sZyct/`；扩展 FFN 追踪在 `benchmarks/wsl-baseline/p02-final-ffn-trace-20261215T230620Z-L9ETzo/`，`tensor-diff.txt` SHA-256 `5025d4facd32991e4937f2991d3c45b4a2409ac507bb31b9f7dc2c0c1860c69f`。同目录模型文件累积实验补丁（从固定原版该文件起算，依赖之前的图/视图补丁）SHA-256 `e0440d4e3efc6c59e16b6343a9e2f39c71e42e70d2a17285a998667e8f76ad3f`，已独立重放并比对源文件；它有意保留现有诊断。下一步先固定 `ffn_norm`、`ffn_gate_shexp` 和 `ffn_up_shexp` 独立重放矩阵乘，比较 1/2/17 行及 CPU 内核实际分派，再选择保持精确计算路径的最小改动。


### P02-14 · 固定共享专家输入的矩阵乘重放

小型 CPU reader 夹具在 Flash on 原始 17 行图的 `ffn_gate-5` / `ffn_up-5` 运算完成时采集实际 `src[0]`、`src[1]` 与 `dst`，保留类型、二维形状及原始字节。采集版与 P02-13 原始基线的 12 段记录逐字节相同。两个权重都是 F32 `[512,1024]`，F32 激活 `[512,17]`。`p02-shared-matmul-replay.cpp` 在同一 CPU 库上用完整或连续后缀激活重放原生 `ggml_mul_mat`，对齐原模型算子输出的相同位置；17 行锚点全部 17408 个值逐位相同。

- **28 组**（gate/up × 宽度 1/2/3/4/8/16/17 × 1/8 线程）。宽度 1 精确复现模型追踪中的首差：gate 809/1024、最大 `1.16415321827e-9`；up 794/1024、最大 `1.04773789644e-9`，两线程档一致。宽度 2、3、4、8、16、17 的**整个所选后缀**逐位相同，2 是本夹具被测最窄匹配宽度。
- 跟踪原样转发的 `llamafile_sgemm` 调用，追踪开关两组输出逐字节相同。每宽 18 次线程级探测（两投影 × (1+8) 线程），宽度 1 接受 0/18，其余各 18/18。符合 `ggml-cpu/llamafile/sgemm.cpp:3698–3702` 的 x86 单行拒绝条件及 `ggml-cpu.c:1426–1451` 的失败回退。采集权重和激活不变时，单行切换内核即可重现两个已观测的共享专家首差。
- 证据 `benchmarks/wsl-baseline/p02-shared-matmul-replay-20261215T230746Z-ACnzU9/`：`base.bin.shared` SHA-256 `7735087e1f7db6575ca461f0d09d1951341863cde81885ef85baee3d6b2388c4`，`sweep.txt` SHA-256 `9b63d923ab1023f4cb12b7a302e353565585d8b9c3630cac10db557ae74fdbf0`；`sgemm-dispatch-summary.txt` 与库绑定、源码指纹同目录归档。
- 下一切片：单独验证「Attention/HC/归一化保留两行 → 共享专家仍两行、路由专家仅末行 → 共享输出最后一行与路由输出合并」的模型级红绿测，避免为辅助行触发额外路由专家读取。覆盖共享专家 down 和最终 HC/输出，仍以两档 12 段原始字节为验收门槛。本轮结论限于 F32 CPU 小夹具 gate/up；全图与真实 GGUF 权重类型/后端仍需验证。


### P02-15 · 共享双行、路由单行的整图逐字节对照

新实验模式 `INFERSSD_P02_FINAL_QUERY=3`：全宽 Q/KV，末两行 Attention、HC 与 FFN 展开后的归一化；共享专家保留两行，router 和 routed FFN 始终只接收末行，随后只把共享专家末位输出与 routed 末位相加，并用末位 HC 残差与输出混合张量生成 logits。沿用 P02-13 的准入限制，暂时排除 CPU sink，仍要求关闭图复用。原 `0/1/2` 三档重新运行后，与 P02-13 对应证据逐字节一致。

- 红测用旧库运行 `trim3`，六个宽度全为 17，明确失败于共享专家宽度断言；新库的 Q / raw KV / Attention / routed / shared / 最终 FFN 实测为 **17 / 17 / 2 / 1 / 2 / 1**，Flash off/on 两档相同。
- 同一小型 CPU 最后层 reader 模型，Flash off 与 on 各六段证据（Prefill 全部 128 logits、序列快照、直接追加 logits/状态、恢复追加 logits/状态）均与对应原版逐字节相同，总包 SHA-256 `ed0022ab6bcbe923a9262c6590d03ba31bbb91c1eb09de47c0c15f078cfa8d26`。基线原有的 Flash off 直接/恢复两个执行路径间的差异继续独立保留。
- 独立回退用末层为 owner/index source 以及开启图复用的 reader 各做 `0`/`3` 对照，均保持全宽且 12 段同档相等。标准 `llama` 构建成功；补编首次未构建的 `test-fa-sparse-idx` 后完整重跑定向 CTest **6/6**：稀疏 Flash、架构、Engram 布局、C1 候选、尾部规划、查询视图。
- 记录与补丁（本地记录 `benchmarks/wsl-baseline/p02-final-shared-two-20261215T230910Z-1d6Eg9/`）：模型单文件累计实验补丁（以固定原版该文件为基线，依赖前序图/视图补丁）SHA-256 `7044592810883213b397d255b6555af169489590917111d02c8835d71024dd21`，重放后与实际源文件逐字节相同。小夹具仍是原生 Top-1；下一小片用 8 选 6 的 reader 扩展路由验证，随后另验 GPU/实际 GGUF 共享专家权重格式，以及 SSD 专家执行入口的形状和准入，才进入真正五片性能消融。


### P02-16 · 8 选 6 的末行路由与 12 段证据

`p02-final-query-parity.cpp` 新增可选 `P02_FINAL_TOP6=1`，测试元数据配置 8 个专家、每位置选 6、权重归一化并以 1.5 缩放。接入设置之前，同命令确实在实际加载的 `n_expert/n_expert_used` 断言退出 1；接入后普通 reader 和 `trim3` 的两类 Flash 图均通过宽度检查。候选沿用 P02-15 的同一引擎库，SHA-256 `8588659a307cde9a8ffae50e87ee5e1df24117df9607feb9bce6a373c0d931ad`。默认 Top-1 两臂与 P02-15 逐字节一致。

- `verify-p02-final-top6.py` 对评估回调产出的实际算子张量读取：I32 `ffn_moe_topk [6,U]`（token stride 32 B）、F32 `ffn_moe_weights_norm [6,U]` 和 `ffn_moe_weights_scaled [1,6,U]`。基线 `U=17`，候选 `U=1`。每档核验 17 条基线路由与末位候选均选六个合法互异 ID、权重有限且正确归一，逐项检验缩放位模式，并将候选与相同绝对位置的基线比较。两档末位的六个 ID 顺序皆为 `[1,3,0,7,4,5]`，六个归一化及六个缩放权重各自逐位相同。基线 17 行的专家并集实际为 6；后续需覆盖跨位置专家集合变化。
- A/B 与有/无追踪四档的完整 12 段记录逐字节一致，证据包 SHA-256 `d76e6f649e9e9cf16c3a005d307f8c5c4b898d9c62a14f66141aa5a47bec7e10`。四组反例拒绝通过：同集合但顺序不同、重复 ID、单个缩放位改变、证据包截断。结构及权重位模式见 verified-top6.json，复现命令对应同目录构建记录和 `run.sha256`。此项覆盖小型 CPU 驻留专家；下一步对接 SSD 小夹具并分离最后层的局部路由行数与微批全局行数合同。


### P02-17 · 本地 Q8_0 SSD 执行夹具与全宽回退证据

用 `p02-final-query-parity.cpp --reader`、`P02_FINAL_TOP6=1`、`P02_FINAL_SSD_DIR=<WSL ext4 临时目录>` 生成同一 8 选 6 的 reader，在本地量化为 Q8_0 并启用 `defer_experts`、`expert.source`、零 VRAM 专家预算和零预取。各 Flash 档、直接/恢复上下文使用独立遥测文件；首次失败是遥测的 `O_CREAT|O_EXCL` 合同（`ggml-ssd/telemetry/telemetry.cpp:35`），已保留日志并修正夹具的文件命名。实测日志确认 ext4 直接读取，Q8_0 夹具哈希 `77b32ff915b4bcf82ea9a134257485b3776e84a68cb0e04751b9e3b2f629f361`。

- 同一固定库，模式 0 与模式 3（SSD 保护令其回退）逐字节相同，12 段包哈希 `4806d5a345cde8688f5e6e157581ff8d74dc087eab8849d5210b0d871b1fbaaf`。两 Flash 档直接上下文都有 `64/63/17` 三批 × 6 层 grouped Prefill，以及绝对位置 144 的 6 个 Decode 事件；请求 468、共 262619136 B。恢复上下文的追加走 grouped 单行，6 个事件共 108 请求、60604416 B。两臂同路径的专家并集顺序、请求数、读量一致，所有读取已完成，零 RAM/VRAM 命中。最后目标批、最后层为 17 行，专家并集 `[1,3,0,4,7,5]`、10100736 B。该末层夹具仍未覆盖超过 6 个的并集。
- 同样的模式 3 直接断言共享专家宽度 2，实际 Q/KV/Attention/FFN/routed/shared 全为 17，预期错误 `final layer shared expert width mismatch`、退出 1；退出前 Flash off 的实际 I/O 也与全宽基线一致。证据 verified-fallback.json，同目录有完整日志、红测及哈希。
- 执行合同：`llama-graph.cpp:2199–2200,2521–2526,2586–2587,2600–2629` 取局部张量宽度、将非零视图偏移的输入实化、保留整图 Prefill 旗标；`ssd/cpu-runtime.h:794–799,826–838` 以局部输出行数分组。`llama-context.cpp:6611–6623` 仍按整批预算保守预留工作区。最末层无出站预取提示；来自上一层的提示依然全宽，本夹具关闭预取，下阶段应将其作为独立交互项。下一步在隔离树只对显式候选与 managed Prefill 准入，先要求前五层宽度不变、末层局部 `17→1`，核验完整 Top-6、I/O、末位 logits、序列快照和两类追加路径；扩大专家并集另设固定路由夹具。


### P02-18 · Q8_0 SSD Prefill 末层单行绿测

在 `p02-owner-split` 的隔离候选中，显式模式 `3` 可进入 CPU-managed Prefill，条件为 graph reuse 关闭、CPU 路由、GPU 层数为零、无 Prefill lookahead 提示，而且满足原有 reader/单输出/单序列约束。沿用 P02-17 的 SSD 红测；候选的真实 sink 事件显示，前五层每批宽度均保持 `64/63/17`，末层三个批次的宽度从 `64/63/17` 变为 `1/1/1`。末层三批逻辑 routed 槽从 `(64+63+17)×6=864` 降到 `3×6=18`。直接追加仍走相同 Decode 路径，恢复追加为同样的 grouped 单行。

- Flash off/on 的末位六个有序 ID、归一化权重和实际 1.5 缩放权重逐位相同；两档最后位置读入的六个专家顺序均匹配所在路由图。A/B 完整 12 段证据与 P02-17 全宽锚点逐字节一致，SHA-256 `4806d5a345cde8688f5e6e157581ff8d74dc087eab8849d5210b0d871b1fbaaf`。图复用开启的成对对照全宽且输出与状态逐字节一致。
- 末层每批两臂都读 **10100736 B**。该样本的 17 行已共用同一组六个专家，裁行降低 routed 计算量，实测读取量持平。所有未裁切层和追加路径的读量、请求数及专家读取顺序相同。此为低优先级正确性实验，吞吐不作性能比较。
- 复现：`bash /workspace/research/benchmarks/wsl-baseline/run-p02-final-ssd.sh`，随后 `python -B verify-p02-final-ssd.py <结果目录>`，标准 `llama` 构建及定向 CTest **6/6**。实验累积补丁（自固定原版的单个模型文件起算，依赖之前已归档的图和视图）SHA-256 `32d59250c73843d0698e1dc83714c5933c53f8a70c1a99a490cc90adda470ac9`，恢复重放后与候选源逐字节相同。证据 verified-ssd.json 与同目录 `run.sha256`、`source.sha256`。下一片扩展最后层专家并集至 >6，验证 SSD 冷读取节省，并开始检查五片实测准入与实际量化核。


### P02-19 · 可变路由的真实 SSD 读量消融

`P02_FINAL_DIVERSE=1` 在生成 **本地合成** 8 选 6 reader 时只清零末层路由校正偏置，使实际 gate 输入变化产生跨位置的专家集合变化。生成后四臂共用同一 Q8_0 GGUF，SHA-256 `051ee969a8e47c1515000cec3c0e28c6344dce33cdbf4649536884834ea6da76`。候选引擎保持 P02-18 同一库。`verify-p02-final-ssd.py --require-diverse` 首先在 P02-18 旧轨迹按预期失败（目标并集 6），随后在本次真实直接读取上通过。默认的验收入口也重新验证了 P02-18 历史产物。

同一 Flash 设定内严格 A/B，Flash off/on 结果相同：基线末层三个微批各触及 8 个专家，候选各只读末位的 6 个。末层 **40,402,944→30,302,208 B（−25%）、72→54 请求**；整个三微批 Prefill **212,115,456→202,014,720 B（−4.7619%）、378→360 请求**，18 个请求、10,100,736 B 的节省均来自最后一层。末位 Top-6 顺序 `[3,0,2,7,6,1]`、归一化及放大权重逐位一致，12 段端到端记录逐字节相同（SHA-256 `da6d376330646ed4a4a242949a9e3705742d217068f2880333263aa596874739`）。开启图复用的成对数据包一致。末层每丢弃两个冷专家少 `2×1683456` B、6 个请求，和实际 4 KiB 对齐后的专家权重读数吻合。低优先级执行用于验证读量与正确性。

完整路由验收（本地记录 `benchmarks/wsl-baseline/p02-final-ssd-green-20261215T232013Z-M0nlZf/verified-diverse-ssd.json`）和请求汇总（本地记录 `benchmarks/wsl-baseline/p02-final-ssd-green-20261215T232013Z-M0nlZf/prefill-io-summary.json`）；复现命令是 `P02_FINAL_DIVERSE=1 bash run-p02-final-ssd.sh`，然后 `python -B verify-p02-final-ssd.py <结果目录> --require-diverse`。下一步转到五片真实权重，对短批固定输入检查真实共享专家量化核和末位 Top-6，再以同预算读取、速度和长文状态做后续对照。


### P02-20 · 五片 UD-IQ1_S 短窗驱动固定与排队

`p02-real-final.cpp` 用同一固定 17-token prompt、五片 Arch 原生 ext4 权重、CPU 全层、8 线程、无 VRAM 专家预算、无预取、关闭图复用，比较同一候选库的开关 `0/3`。目标单层宽度为 Q/KV/Attention/routed/shared `17/17/17/17/17` 对 `17/17/2/1/2`。每臂记录 129280 维 Prefill/固定追加/恢复追加 logits、三个序列快照、末位六个有序专家及实际缩放权重、四十层 SSD 遥测。验收分开报告位差、最大绝对误差、greedy ID、各状态、非裁剪 I/O、末层/全段读量；保留基线与候选完整证据。

以 `-Wall -Wextra -Werror` 低优先级编译，LD 解析四个预期库全部命中。离线核实五片路径和配置，拒绝乱序、缺片、非空输出目录、空输入；验收器的相同 logits、单槽变动与 greedy 变化、截断和 NaN 对照通过。驱动 SHA-256 `25922d0387fefd9237a2c6adfe65a214b9820ed81faec5dad5f2114cfe5b5375`，候选库 `6421b5f31068db8d0bc63e0b93315b974083a69dde3cc61268b923e3d07280a3`。预检记录 `benchmarks/wsl-baseline/p02-real-final-preflight-20261215T232145Z-ahFF9f/`，路径检查仅解析文件和 SSD 配置，实际分词及模型执行由正式对照验证。

正式 `run-p02-real-final.sh --wait-lock` 已排队，任务 `本地作业`，队列 p02-real-final-queued-20261215T232227Z-kkrr7k.log 报等待 `d02-cuda-factorial.lock`。排队最长 12600 秒，获得锁后核对固定构建、内存和磁盘余量，单臂上限 600 秒并持续检查可用内存。批次和两个上下文均串行。取证前保持 `p02-owner-split/build-linux-cpu/p02-real-final` 与同目录库不变；进一步开发用独立树。此检查点尚无该变体的五片执行结果。


### P03 · 128K 单行回退的 26 分钟独立时间窗

同一五片 CUDA 128K 冷检索，两个已捕获快照组成 `87584→88125` 的窗口（Unix 秒 `1797375386.4442248 → 1797376981.6146421`）。完整批增量 **541**，全部单行，**1595.170 s / 0.33915 tok/s**。逐个配对 21640 条完整层事件再次求和得到 `975618039808 B` 专家请求读量，**1.80336 GB/token**；同期按最近整秒采样的 `/proc/<pid>/io:read_bytes` 增量 `976255459328 B`、有效读量 **0.612 GB/s**，与专家请求读量相差约 0.065%。窗口 Linux 最低 `MemAvailable=23334208 KiB`，进程 `VmSwap=0`。最新全程已完整提交 88125/131072、累计 16.108 TB 请求读量，仍处 Prefill。

单行窗口每 token 约 **2.949 s**；逐 token 求 40 层专家日志计时之和后取中位数，`wall_us=0.6305 s`、`wait_io_us=0.5077 s`、`compute_us=0.1148 s`。这些分项边界属于专家执行器。除因缺失同层复用导致的读量放大之外，仍需要在匹配的短窗中定时完整图的注意力/索引和调度阶段，才能分解每个 token 的端到端时间。同一长测较早的 128 行批平均读量 **0.20927 GB/token**，与当前单行约差 **8.62 倍**，但同时存在历史长度与放置变化，不能当作等输入单变量速度对照。

42947 个尚未完整提交的位置若延续当前速率，预计仍需 **35.18 h**；用进程首资源采样代理 4 小时时限，剩余约 3370 s，需要 **12.74 tok/s**。短窗验证的首要通过条件是：在原显存预算和同历史下复现 4/8 行拒绝，分开定位分派失败与显存分配失败；随后量测可连续提交的最大安全批宽及实际逐 token 请求读量。只读证据：完整微批快照 和 双口径 I/O 窗口（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/single-row-window-87584-88125.json`）。


### P03 · 8 行尾批回退为何影响整个请求

固定原版的调用链区分三个层次。`server-context.cpp:4851–4855` 把已组好的服务批切成 `n_tokens=min(n_batch, batch.n_tokens-i)`；一个已提交的较宽子批可以留下更短的尾段。`llama-context.cpp:5605–5615,5098–5110` 在实际图分配前失败、元数据已恢复且本次提交为零时重试，将 `cparams.n_ubatch` 先截到**这一段**的行数。`prefill_refit` 用这个值当失败宽度，搜索成功后将 `cparams.n_ubatch`、`cpu_prefill_selected_ubatch`、`probed_ubatch` 一起覆盖（`:3747–3755,3839–3853`）。服务器令当前批的 `refit_limit=n_batch=1`，成功后仍复用该限制（`:4957–4961,5060–5074`）；下一次 API 入批又通过 `min(cpu_prefill_selected_ubatch, batch_limit)` 读到 1（`:3368–3384`）。`admitted()` 只清探测标签，没有恢复请求宽度。真实日志在 120 成功、8/4 拒绝、1 成功以后，到首个下一轮服务批进度 `86401` 和后续 `86402…86413` 仍都报告 `batch.n_tokens=1`（`server.log:113137–113163,114446–116414`），证实跨过了 86400 这次尾批边界。

`p03-tail-refit-replay.cpp` 从原版同一 commit 的 CPU 共享库直接调用已编译的 `llama_prefill_ubatch_search`，把真实日志中 `4=拒绝,1=接受` 喂给 reserve 回调；`hint.min_step=128,target_already_failed=true,target=8,requested_tokens=44800`，对 1/4/32/128 四组粒度，实际探测均是 `[4,1]`、返回 1。按原版上下文与服务入口的赋值重放得到下一轮宽度仍是 1。重放日志（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-replay-20261215T232453Z-RouxPB/replay.txt`）及库绑定、源码哈希已归档。反事实的下一轮宽 120 是一次重新探测的候选，无 CUDA 准入承诺。

后续最小修复试验的假设：失败的是已经小于稳态请求宽度的尾段时，尾段局部宽度与跨批上限分开。仍由原机制重试 tail；下一批按已提交过的宽度重新进行真实历史、预算及放置准入，一次失败便使用原收缩流程。先以复现 `120 + 8`、`8/4 placement refusal`、后续批重探为红测；对照真实整批内存失败须降低稳态上限，最终短尾结束无需重探，取消/零提交恢复和多输出都需保持原合同。实际部署前由五片 CUDA 短窗校验较宽批在同历史下的可运行性。


### P03 · 尾批重试与稳态宽度分离的离线策略红绿测

用固定原版的已编译 `llama_prefill_ubatch_search` 重放实测 8 行尾批的 `[4,1]` 探测结果；测试 `test-p03-tail-refit-policy.cpp` 的红档按原版赋值，实得「重试宽度 1 / 请求上限 1」。断言的候选结果是「重试宽度 1 / 请求上限 120」，红档按预期退出 1。绿档接入 `p03-tail-refit-policy.h` 的独立决策，只在以下条件同时成立时保留跨批上限：已确认尾段失败原因是放置、失败宽度小于请求上限、原搜索成功准入更窄重试、提交前状态已完整恢复、此前刚有稳态全宽成功且之后还有新批。下一边界的较宽值只用于重新申请，是否准入仍由当前历史和预算决定。

`-Wall -Wextra -Werror` 原版库绑定下 **11/11**：尾批局部缩容、重探失败转入整批收缩、整批或尾批预算失败、未知原因、无新全宽成功时禁止再重探、最终尾部、已提交/未恢复、全探测失败、非法更宽候选和同宽修复。策略与测试均在研究目录，编译产物用 WSL 临时区。证据 green.txt、`red.stderr`、`run.sha256`。源码接入准备：从放置保护首次拒绝处携带类型和零提交状态；局部重试消耗这次“全宽成功”许可，跨过原服务批边界清掉局部宽度，后续批真实准入失败则正常降低请求宽度。此片为独立策略单测，下一切片在独立引擎副本接入并用原服务短批循环验收。


### P03 · 尾批策略接入点与隔离构建

从本地 SHA-256 已核归档 `260e0fd48931c1afc9694a288f97a5be7ec8a94c54067902ef1446b3b2aec8e9` 解出 WSL 独立树 `/home/user/ds1214-lab/p03-tail-refit-engine`，对 context、server、原内存测试及项目规则核实全字节等于固定原版。CPU Release 标准 CMake 配置完成，`ctest --show-only=json-v1` 确认 `ssd_precompute_memory` 已注册。用新树原始测试源链接固定原版 CPU 库，原生 `PRECOMPUTE_METADATA_PASS` 通过，包含提交前元数据恢复、异常、复合 raw、循环/混合模型及 refit 搜索；证据 `benchmarks/wsl-baseline/p03-tail-refit-engine-20261215T232737Z-C3i6sN/`。

接入所需的数据边界：

- **失败类型**：已有 `last_reserve_refused_cpu_fallback` 在 `llama-context.cpp:6340,6385–6390` 标记 placement。它会被之后的 `graph_reserve` 或探测覆盖，且 `process_ubatch:4679–4681` 的第二段 `alloc_prepared` 也可能返回失败。接入时只从本次实际 `reserve_compute_graph` 返回的这一分支捕获局部类型，在采集前每个实际尝试初始化清零；禁止将历史标记用于 KV 准备、输出缓冲失败、通用 `ALLOC_FAILED` 或已提交失败。
- **零提交和恢复**：`decode_batch:5506–5512,5605–5615` 的实际 `cancel_precompute()` 成功且 `n_tokens_prev==0` 才向 `decode()` 传递局部重试资格。`decode_batch:5213–5217` 会随重试重新写 `prefill_batch_prefix`，它只代表图的子批起点；服务批范围应在 `prefill_begin_batch()` / `admit_batch` 接纳后冻结为独立的绝对右端点，用于确认后续 fresh 批。用本请求实际成功的满宽提交作为一次重探许可，保留旧上限只用于下一个边界，再走原 CUDA 准入。`server-context.cpp:4957–4961` 已拥有本次服务批的局部 `refit_limit`。

下一片在隔离树用 SDD 小图实际 `begin_batch→decode` 调用链建立红测和回退观察；检查真实提交位置、状态恢复和两种失败类型后接策略，不改公开 ABI。此检查点为工作区和原版回归准备，候选尚待源码接入。



### P03 · 原版 SSD 服务批无故障对照

`p03-tail-refit-service.cpp` 使用固定原版 CPU 共享库、六层合成 DSV4.1、8 选 6、Q8_0 专家直接读取，Flash 开启、单线程、关闭图复用、无预取和 GPU 专家驻留。本次先验证真实 API 调用与取证链：`begin_batch(248,248,128)→decode(120)→decode(8)→begin_batch(248,120,120)→decode(120)`，随后退出 Prefill 并固定追加一枚 token。真实提交的位置上界依次为 119、127、247、248；初次 configured/selected 都是 128。本对照的 120/8 分段由调用者主动切分。

独立验收器核对了 18 条 Prefill 层事件（六层×120/8/120）、六条第 248 位 Decode 层事件和每层六个互异专家、200,331,264 B Prefill 专家请求读量。两次独立构造的 Q8_0 小权重 SHA-256 `dd282cbbdc93f4dbbc70dd716c63a661794cf7ece485ee71d3fc8e7ccd58de7a` 一致；两份 logits 与前后序列状态逐字节相同，状态大小 318,732/319,780 B，greedy ID 71/66。将留档副本的 8 行遥测改成 4 行，独立验收器按预期拒绝。复现入口 `bash run-p03-tail-refit-service.sh`。首跑证据（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-service-20261215T232931Z-dVnRf2/verified-control.json`）；复跑逐位对照（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-service-20261215T233021Z-OK2vTm/repeat-parity.txt`）。

下一切片使用独立的测试构建：先让请求级上限成为 120 并保留原服务批右端点；在 120 已提交后仅拒绝该尾段实际 8 行与 4 行探查，保留 1 行准入；使用固定 `120 + 8×1 + 120` 执行作为相同计算图宽度的基准。检查零提交恢复、实际逐位置提交和下一服务批准入；生产候选仍需与五片 CUDA 短窗互证。



### P03 · 原版短尾回退在真实 SSD 调用链上复现

在 CPU 隔离树使用测试专用 overlay，于实际图调度准备后注入三个拒绝：位置 0 的 128 行模拟预算不足（候选余量：需求 99:100，只影响估算）；位置 120 的 8 行实际图、4 行探测图分别模拟放置拒绝。原版 `begin_batch(248,248,128)` 先准入 128；实际 128 行返回 `1`、位置保持 `−1`，原搜索选择 120。接着提交 120 后位置为 119。8 行拒绝返回 `1` 且位置仍为 119，整个序列快照与失败前逐字节相同；原搜索准入 1。重试八次，位置依次提交 120 到 127。当下一服务批再申请 120，原版返回 **1**。同权重同提交宽度的无注入对照则返回 **120**。回归程序以预定退出码 42 拒绝原版这一行为。

独立核验前 54 条 Prefill 层执行（6 层 ×〔120 + 八次单行〕）；各层专家列表和请求读量、两份位置 119/127 序列保存及输入 token 全部与无注入对照相同。匹配的专家请求读为 `552173568 B`。无注入对照继续以 120 完成 Prefill，随后固定追加一位，已保存输出及状态用于下一个绿测。权重哈希与无故障夹具一致。构建走标准 CPU CMake `llama` 目标并核对动态库实际解析；红测库和 overlay 源码已冻结。复现 `bash run-p03-tail-refit-boundary-red.sh`，再执行 `python -B verify-p03-tail-refit-boundary.py <结果目录> red`。证据：实际提交日志（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-boundary-red-20261215T233207Z-isJ1wL/reject.stdout`）、独立逐层核验（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-boundary-red-20261215T233207Z-isJ1wL/verified-layer-parity.json`）、冻结清单（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-boundary-red-20261215T233207Z-isJ1wL/frozen.sha256`）。

下一切片接入窄修复：仅在真实放置拒绝、零提交恢复、同一已登记服务批有完整宽提交且尾段之后还有下一批时，分离局部回退宽度与请求级上限。尝试修复后以同样的 3 次注入比对位置 247/248 的 logits、状态和专家路由，并回归真实预算或未知失败仍走原收缩策略。



### P03 · 尾批局部回退源码候选通过实际 CPU 调用链

候选只改 `llama-context.{cpp,h}`。实际 reserve 返回时保存本次放置失败类型，与后续 `alloc_prepared` 和历史探测标记分开；`begin_batch` 登记已准入的服务范围，`decode_batch` 只对同一序列连续提交更新该范围。保留请求级宽度的条件为：8 行示例所对应的真正短尾、先前一次完整宽度成功、还有下一服务批、放置拒绝且零提交回滚已证实、原搜索准入更窄图。尾段仍返回原 API 的局部重试宽度，下一 `begin_batch` 仍运行原来的容量及放置门槛。首次模拟预算拒绝维持 `128→120` 的原收缩。

实测绿档（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-boundary-green-20261215T233849Z-NNlO4e/verified-layer-parity.json`）复用全部三个原始注入点，拒绝时位置不动，八次单行尾部仅提交一次。下一服务批准入 **120**，实际提交 `128…247` 并追加位置 248；对照组和注入组的 60 条 Prefill、6 条 Decode 专家层记录、Prefill 读量 `619511808 B`、输入 token、四份状态快照与两份 logits 全部一致。无注入 arm 的四份状态与两份 logits 也与冻结红档无注入参考逐字节相同。

独立导出的候选补丁（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-candidate-20261215T233857Z-6j1f8f/p03-tail-refit.patch`） SHA-256 `5302e5d86e44f6a59abd4f8265abb98dbd8a0592ddadb9bf72a951cd5c26e555`，可零 fuzz 应用于原固定源码。实验树剥离原测试 overlay 后通过标准 CPU 构建及 ssd_precompute_memory CTest（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-candidate-20261215T233857Z-6j1f8f/native-ctest.txt`）；强制注入的复现构建和库另在绿档 `frozen/`。下一步扩展到尾段预算失败和下一批较宽图失败两个实调用反例，并结合五片 CUDA 历史短窗校验真实准入和长文收益。



### P03 · 两类内存预算负对照通过

用已固定的 CPU 候选、标准 CMake 的编译和链接参数，在临时目录生成测试专用库。在真实服务入批、图预留、取消预计算和 SSD 执行链中注入模拟预算；两种场景各跑无注入同宽参考与故障臂，四臂成功。

| 故障 | 实际结果 | 同宽对照 |
|---|---|---|
| 8 行尾段预算不足 | 位置仍为 119，尾段缩至 1。后续 4/3/2/1 行请求均只准入 1，完成 132 个位置后追加 | 78 条 Prefill、6 条 Decode 专家层事件，Prefill 请求读 `794591232 B` |
| 短尾放置回退后，下一批实际 120 行预算不足 | 下一批先准入 120，实际图失败后位置仍为 127，原搜索缩至 56。再下一服务批请求 64 仅准入 56；最终完成 312 个位置并追加 | 84 条 Prefill、6 条 Decode 专家层事件，Prefill 请求读 `887181312 B` |

两种故障臂都逐位核对返回位置和序列快照，逐层核对专家列表及读取量，输出 logits、序列状态与无注入参考逐字节一致。检查了故障隔离库绑定、候选构建哈希和临时目录清理。复现 `bash run-p03-tail-refit-edges.sh`。证据：独立验收（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-edges-20261215T234124Z-ClfnVu/verified-edges.json`）、测试注入（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-edges-20261215T234124Z-ClfnVu/edge-test-only.patch`）、哈希清单（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-edges-20261215T234124Z-ClfnVu/evidence.sha256`）。五片 CUDA 长历史目标下一步按同配置和真实资源约束测量。



### P03 · CUDA 候选的构建配置与原版逐项对齐

以冻结的无测试注入补丁和原版 `linux-cuda` 预设为输入，使用本地 CUDA 12.9.86、GCC 14.2 CUDA host、WSL libcuda、Release + SSD VRAM tier。首轮重配被缓存比较正确拦下：唯一差异是 `CMAKE_CUDA_COMPILER` 的 CMake 缓存类型从 `STRING` 变为 `UNINITIALIZED`，值还是同一 `nvcc`。脚本显式指定 `:STRING` 后，原版与候选的 30 项缓存配置逐字节相同；从两份 Ninja 规则提取的真实 CUDA 目标均是唯一 `--generate-code=arch=compute_89,code=[sm_89]`。配置过程关闭 GPU 可见性，禁用 FetchContent 网络请求，采用原有离线工具链。复现 `bash build-p03-tail-refit-cuda.sh --configure-only`；配置哈希（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-cuda-build-20261215T234351Z-CRoK5G/config.sha256`）。

正式 `inferssd-server` 标准构建 `本地作业` 已进入编译，限两路并行、低优先级；构建证据在 `benchmarks/wsl-baseline/p03-tail-refit-cuda-build-20261215T234358Z-E4Egzx/`。实验预期分为三档：已排队 86528 历史容量的图预留只提供放置和显存证据；五片固定短输入对照提供原版/候选输出和稳定性证据；真实长历史提交对照才验证短尾重探和吞吐。在源码中 CSA/压缩注意力通过 `get_csa_plan(ubatch)` 生成掩码，`n_comp`、`n_stream`、`n_tps` 会共同参与索引和稀疏 Flash 的放置检查；单纯增大 `n_ctx` 或人为跳位置不能替代相同状态和图形状的验证。



### P03 · 五片 CUDA 固定输入对照已完成预检

复用现有固定输出驱动的 17-token 输入、8 个已归档的强制追加 ID、长文原生设置中的 2 GiB VRAM 专家预算、384 槽和 1 GiB 显存预留。两臂均用 8 GPU 层、8 CPU 线程、2K 上下文、128 微批、原生 Flash 自动准入、无预取或投机。按原版→候选→候选→原版串行；逐臂记录命令、六库解析、专家读取、资源保护状态及九份 129280 维 logits。验收要求所有 logits 逐位一致、40 层 Prefill 专家并集一致、320 条 Decode 层的有序 Top-6 一致；I/O 和时延分臂报告。

`run-p03-tail-refit-cuda-fixed.sh --prepare` 已验证 13 项固定输入与原库哈希，严格编译通过，六库全部解析到同一原版构建。独立核对设置中的路径与模型清单逐片一致，全部在 Arch 原生 ext4。六项离线单测使用之前的真实 CUDA 归档作为原始数据，覆盖了正对照、单个 logit 差异、NaN、宽度错误、专家顺序改变和预算修改。预制目录（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-cuda-fixed-prepared-20261215T234602Z-QmLY5G/`）；下一步提供 CUDA 候选构建的 `artifacts.sha256` 执行 `--preflight PREPARED CANDIDATE_MANIFEST`，然后 `--wait-lock PREPARED CANDIDATE_MANIFEST`。本段结果为可运行驱动的离线预检，尚无候选五片推理结果。



### P03 · 原生序列 checkpoint 跨进程双向恢复验证

`inferssd/state-dsv4.cpp:419–508`：完整序列模式保存 raw/SWA 窗、CSA/HCA 压缩 K、LID 索引 K 和三个压缩器状态。服务端 `/slots` 保存会等待槽空闲，原生序列文件后另附模型与 adapter 来源；C API 的 `llama_state_seq_save_file/load_file` 带 token 数和 token 本体，使用 flags=0。真长历史试验应在目标位置实际提交后单独写出完整前缀，保留精确输入、GGUF 及设置哈希，恢复前已分配足够上下文，恢复后核对精确 token 数和绝对位置。共享同一状态做短窗可免去每臂重复长前缀；批宽控制器与专家缓存属于进程运行时，各臂仍须从相同设置启动并实测准入。

用六层、8 选 6 的 Q8_0 DSV4.1 SSD 小模型，在固定原版与无注入 P03 候选各自提交 256 个位置。两个原生文件均为 `328152 B`，前缀 256 个 token、`327116 B` 序列载荷皆逐字节相同。独立进程交叉恢复至位置 255，实际继续提交 120＋8 行到位置 383，再追加位置 384。与各自不中断参考及对端相比，恢复瞬间与续段后的序列状态、两份 logits、12 条续段 Prefill 和六条追加 Decode 的专家及请求读量一致；容量为 255 的负档拒绝文件且序列为空。复现 `bash run-p03-native-checkpoint.sh`。核验数据（本地记录 `benchmarks/wsl-baseline/p03-native-checkpoint-20261215T234718Z-YfUhNY/verified.json`）、哈希（本地记录 `benchmarks/wsl-baseline/p03-native-checkpoint-20261215T234718Z-YfUhNY/evidence.sha256`）。下一步优先在五片 CUDA 短输入复核跨进程恢复，再用真实长历史交叉对照。



### 实机研发转向 · 优先测量五片源码候选及联合收益

基于用户调整，原版 128K 通过终止本轮请求进程触发原脚本清理，确认原服务退出。终点 88650/131072 个完整位置、2712 批、2258 次单行、完整批专家请求读 `17054915371008 B`、无 Decode；最后一个未完批 24/40 层单独保留。最近稳定窗 88125→88650，525 个新位置均为单行，1565.637 s，0.33533 tok/s，1.80336 GB/token；剩余 42422 按该速率约 35.14 h。完整终点（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/final-early-stop.json`） · 最终稳定窗（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/early-stop-window.json`）。两项 P03 原版 CUDA 图诊断退出等待队列，保留原夹具和预检。P01 真权重原生服务已获得锁并启动；P01 双批与 P02 五片固定短窗继续串行。

近期验收顺序：① P01 单微批切图、双批聚合及 P02 精确末层分别固定五片输出、路由/状态和读量；② P03 CUDA 固定 token 对照与针对性放置短窗；③ 对 2K、4K、8K 文档续写/检索按统一内存、线程、GPU/专家槽预算正反序测量。先对 P01+P02+P03 的可兼容切片做组合，再用最强单项和去掉任一项的消融判断边际收益；随后测 RAM 容量与预取。以通过短测的候选进入优化版 64K/128K。算法验证与固定复现产物的交付要求继续沿用总目标。

后续长测执行规则：启动前固定本轮回答的问题和时限；若发生同档回退，采集两个互不重叠的稳定窗口（每窗至少 128 个位置或 5 分钟，按该实验计划定下）；有首个拒绝、完整批、宽度、请求读量及主机计数等诊断证据后，用两窗较快的完整位置速率 `v_hi` 评估 `剩余 token / v_hi`。若明显超过剩余预算、两窗退化未恢复、且当前试验没有必须再跨越的后续观测点，就停止请求并归档截至最后一批的证据，移交独占锁。预计时长单独标记为外推。



### P01-27 · 五片标准服务切图与末层双微批聚合实测

**标准服务切图，正确性门槛通过。** 同一 CPU 候选构建关闭/开启单微批切图，用五片 UD-IQ1_S、全 CPU、8 线程，无 VRAM 专家缓存或预取；17 输入、64 生成。开关分别提交 0/1 次切图。生成内容及 ID、64 份全词表 logits、40 层的 4080 个有序 Top-6 及权重、2520 条生成层事件和服务端序列状态逐位一致。Prefill/Decode 专家请求量分别均为 `15254966272 / 113615847424 B`。两臂 PP `2.963→2.983`、TG `1.144→1.122 tok/s`、墙时 `61.683→62.729 s`，都是单次诊断读数。验收重跑与原产物逐字节一致。标准服务 A/B（本地记录 `benchmarks/wsl-baseline/p01-split-real-20261215T234907Z-Pz7UId/verified.json`）。

**双微批聚合，首次在真实五片权重测得去重收益。** 保持 `9+8` 物理计算批，开启时仅在末层合并专家权重读取，候选确认提交一次。4080 个 Top-6 槽、四个 Prefill 输出位置与固定追加 logits（共五份 129280 维）、两个序列快照和输入逐位一致。实际 Prefill 层读取事件 80→79；末层 `685211648→602976256 B`（−12.001%），整网 Prefill `18311667712→18229432320 B`（−0.4491%）；节省 `82235392 B` 均出自末层。独立验收还核对了非末层 IO 不变以及末层有序路由切片/实际逻辑并集相符。驱动计时 `7201.994→6985.855 ms`，两次仅各单跑一次；后续用正反序和较宽输入确认净时延。证据 逐位与读取验收（本地记录 `benchmarks/wsl-baseline/p01-pair-real-20261215T235124Z-MSECXH/verified-real-pair.json`）。下一片需把末层验证推广到更多可消费层与原生服务入口；长期性能用短周期的 2K/4K/8K 同预算测量校准。



### P02-21 · 五片权重末层裁剪的 I/O 收益与逐位红测

五片 CPU、8 线程、17 个输入、模式 0/3 本轮均正常完成。末层图宽确认 `17/17/17/17/17 → 17/17/2/1/2`，末位有序 Top-6 `[30,130,84,56,29,149]`，三个序列快照以及固定追加、恢复追加 logits 逐字节相同。非裁剪层读取不变；末层专家 `66→6`、`602976256→54812672 B`，节省 `548163584 B`；整网 Prefill `15254966272→14706802688 B`（−3.593%）。

逐位验收失败：末位六项路由权重全部改变，最大绝对差 `1.1920928955078125e-7`；Prefill logits 90,975 / 129,280 位样本不同，最大绝对差 `2.86102294921875e-6`，两边 greedy ID 均 671。路由缩放权重的变化出现在共享专家与 routed 输出相加之前，下一次取证先从末层 `attn_out_raw`、`attn_out`、`hc_attn_post`、`ffn_norm` 到 `ffn_moe_logits`、归一化及缩放权重逐节点定位。只将当前 I/O 收益作为候选证据，保持原逐位门槛。验证器复跑得到同一红测报告。完整实测（本地记录 `benchmarks/wsl-baseline/p02-real-final-20261215T235143Z-ihCnbf/verification.json`） · 权重逐位差异（本地记录 `benchmarks/wsl-baseline/p02-real-final-20261215T235143Z-ihCnbf/first-observable-difference.json`）。


### P02-22 · 五片模型首差定位到末层路由投影

在固定 0/3 两臂中，以诊断驱动采集末层的 22 个命名张量，并与未增加中间张量采样的 P02-21 逐臂核对同一输入、路由、缩放权重、三份 logits 和三份状态；各自逐字节复现此前结果。绝对末位的上层输出、QR/Q/KV、Attention raw/derope/输出投影、HC 与 `ffn_norm-39` 全部逐位相同；共享专家输出末位也逐位相同。首个观测差异 `ffn_moe_logits-39` 的形状由 `[384,17,1,1]` 变为 `[384,1,1,1]`，末位 384 个分数内 **279** 个有位差，最大绝对差 `2.86102294921875e-6`；后续 Top-6 ID 相同、六个缩放权重不同。

源码路径是 `llama-graph.cpp:2210–2213` 的 `build_lora_mm(gate_inp, cur, …)`。下一切片用实际 gate 矩阵、同一末位输入和原生 CPU 路径重放 17/2/1 行，记录分派和累加来源；根据结果将路由投影宽度与后续专家执行宽度分离，再验证整网逐位与实际读取收益。复现 `bash run-p02-real-final-trace.sh`。22 节点记录（本地记录 `benchmarks/wsl-baseline/p02-real-final-trace-20261215T235340Z-Gx3ao9/first-difference.json`） · 核验哈希（本地记录 `benchmarks/wsl-baseline/p02-real-final-trace-20261215T235340Z-Gx3ao9/evidence.sha256`）。


### P02-23 · 真实路由矩阵宽度重放确认 CPU 分派差异

从五片 UD-IQ1_S 第四片只读 GGUF 张量 `blk.39.ffn_gate_inp.weight`，绝对偏移 `23159523904`、F32 `[5120,384]`、`7864320 B`。`ffn_norm` 捕获中，两臂最后两行逐字节相同。用固定原 `libggml-cpu` 重放同一矩阵及末位输入，单行在 1 和 8 线程均复现五片图的同一 279/384 位差、最大 `2.86102294921875e-6`；8 线程的完整单行结果逐字节等于 trim3 图。2/3/4/8/16/17 行全部逐位等于 17 行图，且每次保留的整个后缀也与参考一致。核验同时证明单行与全宽两个实际图锚点。

已核构建为 `GGML_LLAMAFILE=ON`, `GGML_BLAS=OFF`；`ggml-cpu.c:1426–1451` 在 F32 连续 RHS 上先尝试 `llamafile_sgemm`，`llamafile/sgemm.cpp:3698–3723` 在此架构下 `n<2` 返回 false，F32 多列分支进入 tinyBLAS。下一步只在这条已证实条件下测试两行 gate 投影，随后截取末行 logits 再作 Top-6 和专家调度；验收将同时检查六项缩放权重、输出和状态是否恢复逐位一致、末层是否依然只读六专家。复现 `bash run-p02-router-replay.sh`。七档对照（本地记录 `benchmarks/wsl-baseline/p02-router-replay-20261215T235512Z-RQXeH3/width-parity.json`） · 原生核输出（本地记录 `benchmarks/wsl-baseline/p02-router-replay-20261215T235512Z-RQXeH3/probe.stdout`）。


### P02-24 · 两行 F32 路由投影通过五片末层逐位验收

CPU、8 线程、同一五片 UD-IQ1_S、固定 17 输入，开关为 0/3。补丁仅在末层已切换到两行共享 FFN 尾部、全 CPU 且 gate 为 F32 时，把原生精度规则下的路由投影保持两行，随后将末行的偏置前 logits 送回既有 `build_moe_ffn` 路径。专家执行仍只接收一行；路由归一化、Top-6 和加权执行照旧。候选关闭臂的输入、路由、权重、三份输出和三份状态首先与冻结红档基线逐字节一致，再以同一验证器对照开启臂。

**五片逐位验收通过。** 末层有序 Top-6 `[30,130,84,56,29,149]`，六项权重逐位一致；Prefill、固定追加、从快照恢复后追加三份 129280 维 logits 每份均 **0 位差**，三份序列快照一致。非裁剪层与恢复后的读量不变，末层实际专家请求 `66→6`、`602976256→54812672 B`，节省 **548163584 B**；整网 Prefill `15254966272→14706802688 B`（−3.59%）。这是短窗实际专家请求的对齐字节数。小模型可变路由 Q8_0 SSD 回归在 Flash 开关两档、图复用回退下通过，共 12 组逐位记录；原生定向 CTest 6/6。

复现 `bash run-p02-router-pair-fix.sh`；五片验收（本地记录 `benchmarks/wsl-baseline/p02-router-pair-green-20261215T235719Z-UTFe5Z/verification.json`） · 增量补丁（本地记录 `benchmarks/wsl-baseline/p02-router-pair-green-20261215T235719Z-UTFe5Z/router-pair.patch`） · 运行与源码哈希（本地记录 `benchmarks/wsl-baseline/p02-router-pair-green-20261215T235719Z-UTFe5Z/evidence.sha256`） · Q8_0 验收（本地记录 `benchmarks/wsl-baseline/p02-final-ssd-green-20261215T235743Z-djir9T/verified-diverse-ssd.json`） · CTest（本地记录 `benchmarks/wsl-baseline/p02-router-pair-green-20261215T235719Z-UTFe5Z/native-ctest.txt`）。增量补丁依赖前序 P02 查询视图与末层裁剪补丁；SHA-256 `00a54d5ba96f669edd851d3149eac6be632ed2589d00373ddd871b6dbae94a62`。覆盖边界为当前全 CPU 末层 reader；CUDA 的数值分派和后半多层 YOCO 仍需各自验收。


### P03-16 · 五片 CUDA 原生检查点预检与四臂验收器

从已冻结的 131072-token 检索请求按原顺序取前 385 个 ID；前 256 个分两批保存原生序列状态，新进程从对侧版本恢复，然后提交 `120+8`，固定追加位置 384 的 token `270`。驱动通过 `-Wall -Wextra -Werror` 编译，六个 CUDA 相关共享库绑定到原版构建；输入、驱动与库哈希全部复核。预检拒绝截断的 token 文件、负 token、非空取证目录和覆盖已有原生检查点四种情况。证据：预检输出（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-prepared-20261215T235910Z-pQkrFl/preflight.txt`） · 哈希绑定（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-prepared-20261215T235910Z-pQkrFl/prepared.sha256`）。此切片没有加载模型。

四臂验收器限定原版直接运行、候选直接运行、两方向交换恢复。检查原生格式头与输入 token、三个位置提交、从文件恢复的状态载荷、两份全词表 logits 以及续算和追加序列状态；续算比较 80 个逐层专家并集，追加比较 40 个有序 Top-6。分臂报告请求读量：前缀热运行与新进程恢复可能具有不同专家缓存热度，读量差单独保留。全形状合成取证六项通过，包括拒绝共同错误前缀、截缺层事件、交换专家次序、未提交位置及单个位差。六项离线日志（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-prepared-20261215T235910Z-pQkrFl/verifier-tests.log`） · 验收器（本地记录 `benchmarks/wsl-baseline/verify-p03-real-checkpoint.py`）。下一步在标准候选构建完成后先执行五片 17＋8 固定输入 ABBA，再用同预算四臂实际保存／交叉恢复验证。384 输入短窗用于验证跨进程状态协议；长历史的微批恢复和放置收益仍需后续针对性状态窗口。


### P03-17 · 接入五片交叉恢复运行器

运行器（本地记录 `benchmarks/wsl-baseline/run-p03-real-checkpoint.sh`） 固定四臂为 `base-save → candidate-save → base-restore(candidate.native) → candidate-restore(base.native)`。启动前检查预检驱动、验收器、五片路径、SSD 配置与候选库哈希；对同一候选清单的 17＋8 固定 ABBA 证据复跑验收并核对结果，作为进入检查点实机的前置门槛。各臂使用同一 2 GiB／384 槽显存专家预算、`b=ub=128`、8 线程与 `-ngl 8 -fa auto`。四臂串行持有整模型实验锁，启动门槛为 12 GiB WSL 可用内存与 6400 MiB 显存余量，在途记录内存和交换区、低于 3 GiB 时结束本臂。

`test-p03-real-checkpoint-runner.sh` 先因入口缺失红测，接入后通过交叉接线、语法和四项参数／路径拒绝检查，产物 SHA-256 已复核。离线运行器测试（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-prepared-20261215T235910Z-pQkrFl/runner-tests.log`） · 取证摘要（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-prepared-20261215T235910Z-pQkrFl/runner.sha256`）。构建日志本次检查到标准 CUDA 构建 253/507；待 `artifacts.sha256` 生成后执行 CUDA 固定输入对照，再使用相同清单预检与运行检查点。


### P03-18 · 原版五片 86528 容量复现短尾放置拒绝

以原版 CUDA、固定 8 层卸载和 1024 MiB 预留、空序列的 86400-position KV backing 进行真实五片图准备；开跑时显存余量 7005 MiB。**1 行通过，4 行先被放置保护拒绝，随后退出时触发独立的析构断言。** 两臂均由 LID score 形状核对逻辑历史 86528，探测前后 `seq_pos_max=-1`。1 行三个观察图的 `idx_weights-20` 均在 CPU（`2.sup`，GPU 支持为真、主动 offload 为假）；4 行在同一 CPU 分类，`reserve_compute_graph` 明确报 3 个节点比 Decode 放置基准退回 CPU，第一个为 `idx_weights-20`。四行臂最低来宾 MemAvailable `20722968 KiB`。证据：逐臂提取（本地记录 `benchmarks/wsl-baseline/p03-real-reserve-20261216T000053Z-QFCmZ3/partial-placement.json`） · 4 行原始日志（本地记录 `benchmarks/wsl-baseline/p03-real-reserve-20261216T000053Z-QFCmZ3/4.log`）。原始日志结构与 128K 真实提交中的 4 行拒绝相符，此次只准备了图。

析构链独立确认：`llama-context.cpp:3717–3741` 的 `reserve_graph_ubatch` 在失败后 `drop_scheduler()`，由 `:3667–3686` 清空 `sched`；探针记录 `probe_end admitted=0 seq_pos_max=-1` 后退出作用域，`:1145–1151` 无 `sched` 命中检查即查询缓冲大小，触发 `ggml-backend.cpp:6472` 的 `GGML_ASSERT(sched)`。该进程退出 134；矩阵按原规则停止，8/32/120 档未执行。完整矩阵验收门槛保持不变。后续保留原始拒绝日志，在隔离探针中测试记录拒绝后恢复已知可准入的单行调度器，再完成正常析构；原版服务继续作为固定对照。


### P03-19 · 原版 86528 放置矩阵齐套

隔离诊断补丁（本地记录 `benchmarks/wsl-baseline/p03-reserve-recovery.patch`）仅在记录目标准入结果后，对失败臂恢复单行调度器；无实际序列提交。在相同原版库和参数下，先前退出 134 的 4 行重新复现同一放置拒绝，随后恢复成功并以 0 正常退出。五档进程均正常退出，恢复臂状态位置保持 `-1`，原验证器核对各图逻辑历史均为 86528。1/4/8 行的 `idx_weights-20` 为 CPU、CUDA 支持真但主动卸载假；32/120 行该节点为 CUDA0、主动卸载真。**1/32 通过，4/8 命中相同的三节点放置保护，120 真正受到 CUDA arena 预算限制**（请求 5879.91–5964.41 MiB，观察到 free 5048–5664 MiB，另保留 1024 MiB）。实际长文曾用较小 arena 通过 120 行，因此不将空序列保留图的字节数当作真实历史执行要求；下一步用相同已提交状态约束工作区与比较策略。此矩阵不支持把“是否可准入”当成关于宽度的单调函数。

复现 `bash run-p03-reserve-recovery.sh`。五档完整验收（本地记录 `benchmarks/wsl-baseline/p03-reserve-recovery-20261216T000325Z-WtXhBQ/verified.json`） · 120 行原始预算诊断（本地记录 `benchmarks/wsl-baseline/p03-reserve-recovery-20261216T000325Z-WtXhBQ/120.log`） · 运行及构建绑定（本地记录 `benchmarks/wsl-baseline/p03-reserve-recovery-20261216T000325Z-WtXhBQ/run.sha256`）。

### P03-20 · 标准 CUDA 候选五片固定输入 ABBA 通过

标准 CUDA 源码构建成功，候选 `libllama.so.0` SHA-256 `dbb31223bdc4892b91d567f3aa54e5436db9b35e0b81a4c62534705af9e11575`。同 17 Token 输入、8 固定追加，ABBA 四臂使用 8 线程、8 层卸载、2 GiB／384 槽和 1 GiB 显存预留。正反两次跨构建和两次组内对照中，每对的 9 份 129280 维 logits 全部逐位一致，40 层 Prefill 专家并集、320 项 Decode 有序 Top-6 和 GPU 命中标签均一致。每臂 Prefill/Decode 专家请求均为 `15299448832 / 9787736064 B`。各臂 Prefill 6.052–6.112 s；该短档用于数值和运行基线。下一步使用同一候选清单做原生检查点的跨进程恢复四臂实测。

候选产物（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-cuda-build-20261215T234358Z-E4Egzx/artifacts.sha256`） · ABBA 逐位验收（本地记录 `benchmarks/wsl-baseline/p03-tail-refit-cuda-fixed-20261216T000529Z-YOkemD/verified.json`）。


### P03-21 · 五片 CUDA 检查点红测定位到首次前缀计算

四臂均退出 0，完成 256 Token 保存或从对侧跨进程恢复，顺利提交 `120+8` 和位置 384 的固定追加。两份原生文件均为 6602096 B，每个恢复臂立即导出的状态载荷都和它实际读入的对侧保存状态逐位相同。独立算出的两份前缀快照不同：原生文件有 4742219 B 差异，首差位于原生偏移 272476（状态载荷偏移 271440）。与原版连续运行相比，候选连续运行的继续 Prefill/追加 logits 最大绝对差为 `2.19757 / 3.14779`，两处 argmax 仍为 `270 / 4468`；跨进程其余对照也有差异。四臂的逐位验证因此未通过。

固定相同的原版库、权重、输入、128/128/120/8/1 提交形状与缓存配置再次直接运行（不执行恢复），与原版第一次运行比较：256 前缀状态 **4745469 B 差异**，继续 Prefill/追加 logits 最大绝对差 `1.45649 / 2.56956`；首个不同的专家并集在**第一批 128 Token、零基第 2 层**，原版两次为 116/113 个专家，集合对称差 3。原版与候选的首个可见路由差异也出现在该层（116/112）。这把至少一处差异定位到保存文件之前的宽批计算。后续先拆开两类问题：用同一份快照比较恢复重放；用同一原版从空序列仅运行首批 128 行，抓取层 0–2 的中间数值，定位首个分歧算子，并分别核对 Flash 和异构放置配置。保留当前逐位验收条件。

四臂差异定位（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-20261216T000651Z-DJMDTC/diagnostic-parity.json`） · 原版重跑对照（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-base-repeat-20261216T000921Z-RtFaIj/parity-vs-original.json`） · 最早路由差异（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-base-repeat-20261216T000921Z-RtFaIj/first-route-divergence.json`）。


### P03-22 · 同一快照控制下，恢复续算的路由差异仍可重现

冻结 P03-21 的原版 `base.native`（6602096 B，SHA-256 `5914a67709a8ee8979cf4550937e093316214019a29de7b5b865ab5a4874cc05`）。原版 A／候选／原版 B 三个新进程以相同设置串行读取同一文件，均在位置 255 导出与文件载荷逐字节相同的 6601060 B 状态，再完整提交 `120+8+1` 到位置 384。复核确认前后输入哈希、五片位置、六库绑定与三臂 SSD 设置相同。

原版 A/B 比较：第一批续算的零基第 2 层是首个不同的专家并集；此后 80 层记录中只有 6 项并集相同，固定追加 40 层只 7 项有序 Top-6 相同。Prefill/追加两份 logits 最大绝对差 `1.22230 / 3.40467`。两组跨构建比较的首个路由差出现在零基第 2／3 层，三臂两次 argmax 分别同为 `270 / 4468`。同一快照排除了输入序列状态的差异；宽批中间算子的首个数值分歧仍待定位。下一步固定原版优先抓首个宽批 0–2 层（从空状态和已恢复状态分别取证），检查同形状原始中间张量及放置和内核分派。三臂逐项比较（本地记录 `benchmarks/wsl-baseline/p03-common-native-20261216T001051Z-Z3931S/parity.json`） · 证据哈希（本地记录 `benchmarks/wsl-baseline/p03-common-native-20261216T001051Z-Z3931S/diagnostic.sha256`）。


### P03-23 · 首批 128 Token 取证发现采样改变最早分歧点

固定原版 CUDA、无恢复、与 P03-21 相同的 384 Token 请求几何和首个 128-token 输入，仅执行首批且不请求输出行。按 `plain-a → trace-a → trace-b → plain-b` 四进程顺序对照，全部提交到位置 127，导出状态各 5942628 B；任意两臂都有状态差。未采样两臂复现零基第 2 层首个专家并集差，40 层中只有 3 项并集相等。挂载采样回调的两臂比较，首个并集差后移至零基第 4 层（40 层中 4 项并集相等）。

两条采样臂各抓到相同的 10 个命名张量（14614528 B），逐逻辑元素位比较均相同：第 0 层注意力 norm、qr、kv、输出，FFN norm、路由 logits、routed 输出、shared 输出，以及第 1/2 层路由 logits。说明采样模式改变了当前可见的分歧位置；不能把早期 10 个采样张量一致当成未采样路径的排除证据。后续优先对比未采样的原版同步条件（`CUDA_LAUNCH_BLOCKING=1` 仅作诊断），再分别用仅第 2 层一个采样点和最小的后续节点采样缩小首差，按无采样控制验证取证本身的影响。

十张量对照（本地记录 `benchmarks/wsl-baseline/p03-first-wide-cuda-20261216T001232Z-3PnPMa/tensor-parity.json`） · 四臂状态与路由（本地记录 `benchmarks/wsl-baseline/p03-first-wide-cuda-20261216T001232Z-3PnPMa/control-parity.json`） · 诊断驱动（本地记录 `benchmarks/wsl-baseline/p03-first-wide-cuda.cpp`）。每臂命令、构建命令、原始采样与验证哈希均在实验目录。


### P03-24 · CUDA kernel 启动同步后首批数值差异仍存在

复用同一五片原版 CUDA 探针，四臂均不挂张量回调，同一 128 个位置、128 物理宽度、8 线程和同一 SSD 设置；唯一实验开关为进程环境 `CUDA_LAUNCH_BLOCKING`，顺序 `0/1/1/0`。四臂退出 0，完整提交至位置 127，导出状态各 5942628 B。两次普通执行首个不同的专家并集在零基第 1 层，40 项中 2 项相等，状态 4322188 B 不同；两次同步执行首差在零基第 2 层，40 项中 3 项相等，状态 4359278 B 不同。请求读量跨四臂 37.721–38.006 GB，逐臂保留，不以此比较速度。

在该原版宽批路径中，强制 CUDA kernel 启动同步不足以消除重复进程的状态与路由差异。接下来做指向首差的单点采样，以及 CPU-only／单线程等独立对照，分开核查路由输入、专家计算和 CUDA/CPU 边界；不根据同步试验单独归因。六对逐项对照（本地记录 `benchmarks/wsl-baseline/p03-wide-cuda-sync-20261216T001406Z-rJaiXJ/sync-parity.json`） · 输入与结果绑定（本地记录 `benchmarks/wsl-baseline/p03-wide-cuda-sync-20261216T001406Z-rJaiXJ/diagnostics.sha256`）。


### P03-25 · 全 CPU 首批 128 Token 逐位可重复

使用 P03-23 同一个已构建探针、原版 CUDA 构建的同一组共享库，以及同一首批 128 个位置，屏蔽 GPU 并显式关闭算子卸载。CPU 设置沿用前期实测档：从混合档只移除两项 GPU 层级专用设置 `vram.max_slots`、`vram.reserve_mib`，并将 `vram.budget` 置零。GPU 为空时用 `--split-mode layer` 避免 `LLAMA_SPLIT_MODE_NONE` 的 `main_gpu=0` 校验；首两次无效配置在进入任何 Prefill 前拒绝。有效 CPU 两臂均保持 8 线程、`n_batch=n_ubatch=128` 和同一 O_DIRECT 五片读取。

两次全 CPU 运行均提交至位置 127，**5942628 B 状态逐字节一致**；40 层专家并集、并集列表次序和逐层请求字节全部相同，整批请求 `37543243776 B`。有效运行日志的权重映射、KV backing 与计算缓冲均为 CPU。后续在混合设备路径内分别隔离 CUDA 稠密算子卸载与 GPU 专家层级，把最早路由差异的因变量限定在同一类配置内。

CPU 逐位结果（本地记录 `benchmarks/wsl-baseline/p03-wide-cpu-control-20261216T001629Z-roQY2N/cpu-parity.json`） · 实际设备与缓冲（本地记录 `benchmarks/wsl-baseline/p03-wide-cpu-control-20261216T001629Z-roQY2N/cpu-a.placement-context.txt`） · 数据绑定（本地记录 `benchmarks/wsl-baseline/p03-wide-cpu-control-20261216T001629Z-roQY2N/diagnostics.sha256`）。


### P03-26 · 保留 CUDA 稠密计算，关闭 GPU 专家层级后首批逐位复现

复用原版 CUDA 首批探针和相同 128 Token，保持 `-ngl 8`、8 线程、`CUDA_LAUNCH_BLOCKING=0`、`vram.max_slots=384` 及 `vram.reserve_mib=1024`。唯一改动是 `vram.budget=2147483648→0`，即将专家计算保留在 CPU；两臂日志均实际有 CUDA0 KV 与计算缓冲。关闭 GPU 专家层级的两次运行均提交至位置 127，5942628 B 状态逐字节一致，40 层专家并集全部相同，整批请求读取均为 37997469696 B。对照 P03-24 相同混合设备且非零预算的两个非同步臂，后者状态有 4322188 B 差异，零基第 1 层开始出现并集差异。该消融将下一轮调查集中在 GPU 专家层级的处理路径。优先复查实际专家分流、权重上传与输出归并，再区分该路径中的显存缓存、计算内核和同步。

双臂逐位证据（本地记录 `benchmarks/wsl-baseline/p03-wide-gpu-tier-off-20261216T001736Z-J0sxuN/parity.json`） · 输入验证（本地记录 `benchmarks/wsl-baseline/p03-wide-gpu-tier-off-20261216T001736Z-J0sxuN/inputs.sha256`） · 已冻结的非零预算对照（本地记录 `benchmarks/wsl-baseline/p03-wide-cuda-sync-20261216T001406Z-rJaiXJ/sync-parity.json`）。


### P03-27 · 位差路径进一步缩到 SSD 专家临时派送

从 P03-23/24/26 六个已冻结原版进程日志重新提取 40 层 `ssd_cpu_prefill_sources`。预算开启的四个进程，常驻 VRAM 命中和 RAM→GPU 专家计数全为 **0**。所有 GPU 专家计算均来自 SSD transient：无采样两个普通臂分别有 220／245 个分层专家请求、7955／8523 条路由派给 GPU；两臂第 0 层同为 136 个候选、768 条路由，实际 GPU 选择 56／57 专家及 550／555 条路由。下层专家并集随后出现差异。两个十张量采样臂第 0 层同为 57 个专家、555 条 GPU 路由，已采集的 FFN 输出逐位相同，后续又出现路由差。关闭预算的两臂均未触发任何 SSD→GPU 专家派送。

源码链：`cpu-sink.cpp:5172–5204` 先处理已有槽，再根据 `place_table` 选择 transient；`:5342–5414` 启动 GPU lane、CPU 跳过对应专家、最后归并并用本层时间更新下一层代价。`cpu-sink-vram.inc:710–801,894–936` 给出了被选专家、分流表及反馈拟合；`cpu-sink.cpp:2485–2492` 还将设备实时测量并入表。`graph-lane.cpp:2440–2469,2477–2511` 用按 token 累加器归并 GPU 分支。这是独立的 SSD 临时计算与 CPU/GPU 分流通道。两次首次 GPU 分配已经不同；目前只核到分配数量，尚待逐专家 ID／逐路由位证据来区分映射变化与固定映射下的算子波动。最小复验应同一原版隔离构建记录分流掩码，随后固定一层的 CPU/GPU 分流并重复。若固定掩码仍有位差，再隔离上传、计算和归并；若先后复现稳定，可进一步评估跨设备的数字差异是否使动态分配改变了 Top-6。

六臂逐层归因摘要（本地记录 `benchmarks/wsl-baseline/p03-wide-gpu-tier-off-20261216T001736Z-J0sxuN/gpu-source-attribution.json`） · 无采样 A（本地记录 `benchmarks/wsl-baseline/p03-wide-cuda-sync-20261216T001406Z-rJaiXJ/async-a.log`） · 无采样 B（本地记录 `benchmarks/wsl-baseline/p03-wide-cuda-sync-20261216T001406Z-rJaiXJ/async-b.log`）。


### P03-28 · 禁用 GPU 专家后的四臂：候选与原版逐位相等，直接与恢复路径分离

在 P03-21 的同一五片模型、原版/候选库、输入与 8 层稠密 CUDA 卸载下，仅将 `vram.budget` 由 2 GiB 置零。四臂均通过 256 保存／对侧恢复、`120+8+1` 的全部位置提交。两份独立保存的 6602096 B 原生文件首次逐位相同，SHA-256 `56702078587c674b3d8921993e9d4946587ba7cb3604779d145cd2216b364bbc`；四个位置 255 状态均逐位等于其中的载荷。按执行路径分别比较原版和候选：连续两臂和恢复两臂各自均为 **80/80** 专家并集、**40/40** 有序 Top-6 相同，两份 129280 维 logits 和追加前后状态均逐位相同。

跨路径比较则稳定失败：每次连续／恢复对照都在首个 120 行批的零基第 1 层出现不同专家并集，合计仅 6/80 项相同，固定追加有序 Top-6 仅 6/40 项相同。Prefill／追加 logits 最大差 `1.26964 / 1.82265`，argmax 同为 `270 / 4468`。严格四臂验收保留红，错误为 `base-restore: prefill.logits differs`。这个对照将同构建间的 GPU 专家分流波动与稳定的连续／恢复差异分开。下一步可在已可重复配置下做同进程新 context 恢复和跨进程恢复的对照，并控制预留图、KV 写入偏移与压缩历史状态。从零基第 0–1 层开始前向取证。

四臂分组对照（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-tier-off-20261216T001950Z-qUEaJc/cohort-parity.json`） · 诊断与输入哈希（本地记录 `benchmarks/wsl-baseline/p03-real-checkpoint-tier-off-20261216T001950Z-qUEaJc/diagnostics.sha256`） · 复现运行器（本地记录 `benchmarks/wsl-baseline/run-p03-real-checkpoint-tier-off.sh`）。


### P03-29 · 连续／恢复首个可见差异发生在第 0 层注意力输出

基于 P03-28 已冻结原版 CUDA、关闭 GPU 专家派送的设置，只在位置 256–375 的首个 120 行续算批挂载采样回调。连续和恢复两臂均提交到位置 384；两臂各自的检查点载荷、继续 Prefill 状态及 logits、固定追加状态及 logits，均与 P03-28 对应的无采样臂逐字节一致；重新保存的完整原生文件亦与原始快照一致。新增采样重现了原红测的两条路径，没有改变对应的输出。

九张量对照：零基第 0 层 `attn_norm-0`、`qr-0`、`kv-0` 逐逻辑元素位相同，首个观测差异 `attn_out-0` 最大绝对差 `0.0146663`、RMS `0.00265124`；该层 `ffn_moe_logits-0` 最大差 `0.0219059`，次层 `ffn_moe_logits-1` 最大差 `0.112308`。因此分歧在已采样的注意力输入和输出之间先于 MoE。源码 `deepseek41.cpp:626–667,674–709` 显示这一区间包含 Q 后半投影、raw SWA 历史读取与掩码、注意力核、去旋转、分组输出投影。`state-dsv4.cpp:419–439,465–509` 中按滑窗保存 raw，仅对压缩链有独立载荷与序号恢复。下一步对照有效逻辑 KV 行及 mask，再决定细抓 `q-0`／`attn_raw-0` 或隔离内核。

九张量逐位对照（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-trace-20261216T002326Z-VwwzRD/tensor-parity.json`） · 证据哈希（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-trace-20261216T002326Z-VwwzRD/diagnostics.sha256`） · 诊断驱动生成（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-trace-source.py`）。


### P03-30 · 两条恢复路径的 raw SWA 物理槽布局不同

复用 P03-28 无 GPU 专家派送的原版，启用 `LLAMA_KV_CACHE_DEBUG=2` 和 `GGML_SCHED_DEBUG=3`。两臂分别逐位复现各自既有的完整快照、续算/固定追加的 logits 与状态，验证了调度跟踪的可比性。以首层 `attn_out-0` 的 614400 个元素独立锁定 120 行实图，连续为 UID 1628，恢复为 UID 866。零基第 0 层两图都是同样的 `MUL_MAT → SOFT_MAX → MUL_MAT`，256 个 raw K 槽、120 个 query，F32 掩码均为 30,720 元素，`attn_raw-0` 均为 3,932,160 元素。图几何记录来自 `NODE_FULL/SRC_FULL`。

同批开始前，连续运行的 SWA 物理槽 0–255 按序对应逻辑位置 0–255，写头为 256；恢复先按序将逻辑位置 128–255 写到物理槽 0–127，128–255 槽为空，写头为 128。两图保持相同历史宽度但从不同物理布局出发；连续和恢复的序列快照序列化都只截取最后 128 个逻辑位置（`state-dsv4.cpp:419–439`），因此快照逐位相同与槽布局差并存。下一步捕获该批内的原始写入索引、mask 和有效 K payload，按逻辑位置比对可见集合与数据，再区分逻辑读取差和累加次序差。

槽位摘要（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-kv-layout-20261216T002543Z-rpsEbk/layout-summary.json`） · 原始图与 SWA 摘取（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-kv-layout-20261216T002543Z-rpsEbk/raw-layout.json`） · 原始日志及输入绑定（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-kv-layout-20261216T002543Z-rpsEbk/evidence.sha256`）。


### P03-31 · 首层实际 K、掩码和注意力概率的逻辑位置对照

在同一原版和无 GPU 专家派送配置下，隔离采样位置 256–375 的 `SET_ROWS` 写入索引、首层 `kq-0` 的 F16 K 输入及 F32 输出、`kq_soft_max-0` 的 F32 mask 和概率。两臂捕获各五份张量，后续所有导出的状态、logits 和重存快照分别与各自原红档逐位一致。捕获证据显示连续批的 120 项写入为物理槽 0–119，恢复批为 128–247；以 P03-30 的批前实际槽表构造逐槽的逻辑位置映射。

逐查询对照：两臂在全部 120 个查询都看到相同的 128 个逻辑位置，符合 `[q−127,q]`；所有查询的物理扫描顺序均不同。共 247 个可见 K 行，逐逻辑行的 512 个 F16 元素均逐位相同。按 64 头、120 查询、128 可见 key 对齐，`kq-0` 和 `kq_soft_max-0` 各 **983040** 项数值全部相等，另外每臂 983040 个被掩码的概率全是零。结合 P03-29 的首层注意力输出差，后续精确对照实际 V 输入 `v_cont-0`、加权求和 `kqv-0` 与 `attn_wo_a-0`／`attn_out-0`，区分 V 路径的布局或值差、归约顺序及后续投影。

逐逻辑位置对照（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-payload-20261216T002829Z-yyuXgR/logical-swa-parity.json`） · 掩码排除项（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-payload-20261216T002829Z-yyuXgR/masked-probabilities.json`） · 捕获哈希（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-payload-20261216T002829Z-yyuXgR/captures.sha256`） · 诊断源码生成（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-source.py`）。


### P03-32 · 首个已定位的注意力差异：加权 V 的 CUDA 矩阵乘法

保留 P03-28 的混合 CUDA 原版和零 GPU 专家预算，仅采样 120 行续算批的 `v_cont-0` 与 `kqv-0`。两个进程均完成到位置 384，重存快照及每臂的检查点、Prefill 和追加状态/logits 均逐位等于各自原红档。实际 `v_cont-0` 为 F16 `[256,512,1,1]`：各臂与 P03-31 捕获 K 的物理转置逐位相同，按逻辑位置对齐的 126464 项可见 V 全相同。

`kqv-0` 名义类型 F32 `[512,120,64,1]`，首个已定位分歧发生在此处：3932160 项中 2259206 项不同，最大绝对差 **0.005859375**、RMS `0.0001053754`。每臂所有 3932160 项都能无损往返 F16。最大差样本（head 0、query 261、feature 479），连续/恢复分别 `2.609375 / 2.615234375`，逻辑位置对齐后的高精度点积两者均 `2.614672710775146`；即使先将概率舍入为 F16，两个高精度点积也共同得到 `2.6146575344901066`。由此精确隔离到同一项集合在不同物理排列下的加权 V 乘法路径。

源码 `llama-graph.cpp:3378–3382,3422` 对 KQ 显式标 F32，而 `kqv` 使用默认精度。`ggml-cuda.cu:3388–3391,2998–3035` 的多头批量 cuBLAS 可将 F16 输入的默认路径计算并写入 F16 临时输出；`GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F` 可将沿此路径的计算和输出改为 F32。下一步同一原版先进行环境变量单因素对照，核过 `kqv`、`attn_out` 和完整恢复；若差距明显下降，再定向给 V 累加加精度约束并测开销。端到端的逐位恢复仍要验证，尤其 FP32 归约在不同次序下的舍入。

值与加权归约证据（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-value-20261216T003052Z-Hd3uvK/value-parity.json`） · F16 格点实证（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-value-20261216T003052Z-Hd3uvK/f16-grid.json`） · 归档哈希（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-value-20261216T003052Z-Hd3uvK/value-analysis.sha256`）。


### P03-33 · cuBLAS FP32 显著压低局部误差，四臂逐位门槛仍未满足

固定 P03-32 的五片原版 CUDA、`-ngl 8`、零 GPU 专家预算、同一探针及同一输入。两臂仅设置 `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1`，均在日志确认生效；连续臂在该精度下新建快照，恢复臂读取同一份快照。两臂位置 255 导出的 6601060 B 原生载荷一致，均提交 120＋8＋1 到位置 384。新快照与默认精度的快照不同，因为精度变量覆盖整个 cuBLAS 运行路径。

第 0 层 `kqv-0` 最大差从 `0.005859375` 降到 `8.58306884765625e-6`，下降 **682.67 倍**；RMS 由 `1.0537540e-4` 降到 `1.1172220e-7`。FP32 下 3,387,317/3,932,160 项仍有数值差。跨路径的继续 Prefill 专家并集 8/80 相同，固定追加有序 Top-6 5/40 相同；Prefill/追加 logits 最大差 `0.755425 / 2.100041`，argmax 仍为 `270 / 4468`，状态文件仍有位差。默认精度同类对照为 `1.269645 / 1.822654`。精度消融只改善了已定位首个算子的误差幅度。

若目标是逐位恢复，下一轮优先直接控制数值项归约顺序：保留/复现 raw SWA 物理槽标号，或让连续和恢复都按相同逻辑顺序归约。最小对照可先查全 context 快照是否在本夹具保留 256 槽，在真实五片上验证是否消除当前差；再评估对滑窗换位、状态大小、格式兼容性和既有 P04 的影响。

精度消融对照（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-fp32-20261216T003328Z-Q3FHDO/precision-parity.json`） · 验收哈希（本地记录 `benchmarks/wsl-baseline/p03-checkpoint-swa-fp32-20261216T003328Z-Q3FHDO/precision-analysis.sha256`）。


### P03-34 · 全上下文快照在五片 CUDA 256 槽短窗通过逐位恢复

复用原版 CUDA、8 层稠密卸载、零 GPU 专家预算、默认 cuBLAS 精度和同一 385 个 token，只将快照接口换成 `llama_state_save_file` / `llama_state_load_file`。全上下文文件为 **21023102 B**，单序列对照为 6602096 B（约 3.18 倍）。两次序列载荷导出及位置 255 状态一致。调试日志证实，首个 120 行续算前两臂的 SWA 物理槽 0–255 均对应逻辑位置 0–255。连续臂写头 256、恢复臂 0，在 256 槽边界等价回绕；原单序列恢复只保留最后 128 个逻辑位置并重排。

**逐位验证通过：** 两臂均提交 `120+8+1` 到位置 384；两份全词表 logits、Prefill 状态、追加状态均逐字节相同，80/80 项续算专家集合、40/40 项追加有序 Top-6 及各自逐层请求字节全部相同。连续控制的五个产物还全部逐位匹配 P03-28 的原版连续运行。这个固定窗口以全上下文状态保住了相同的 raw SWA 物理顺序，解决了该次跨进程复验的位差。

源码 `llama-kv-cache.cpp:7279–7336` 的一般全上下文恢复仍将有效槽从 0 连续填入并把 head 设为 0。需扩展测试至有空洞和头指针已经回绕的状态，再判断对通用长上下文检查点与 P04 的适用性，并用同一格式执行原版/候选四臂。本次实测使用原版、连续占满 256 个 raw SWA 槽的单一锚点；GPU 专家分流另行验证。

逐位状态与路由验收（本地记录 `benchmarks/wsl-baseline/p03-full-context-20261216T003524Z-CjX3zA/session-parity.json`） · 复现夹具（本地记录 `benchmarks/wsl-baseline/p03-full-context-source.py`） · 归档哈希（本地记录 `benchmarks/wsl-baseline/p03-full-context-20261216T003524Z-CjX3zA/analysis.sha256`）。


### P03-35 · 原版与候选五片全上下文快照双向互通

在 P03-34 已验收的 256 槽锚点和零 GPU 专家预算（8 层稠密 CUDA、默认 cuBLAS 精度）上完成全部四个独立进程：原版保存、候选保存、原版恢复候选、候选恢复原版。标准候选与原版的共享库绑定逐臂核对；两个原生全上下文文件均为 21023102 B，并与 P03-34 原版文件逐字节一致，SHA-256 `1c315baad7f059edfa1eec4f6b5cc1ed3f5a9037f6255f0b993cf5e563a22a5c`。

四臂 SWA 槽 0–255 均保留相同逻辑顺序，全部按 `120+8+1` 提交到 384。两份全词表 logits、三份序列状态的所有产物均匹配之前的原版连续输出；80 项 Prefill 专家集合及请求读数、40 项 Decode 有序 Top-6 及请求读数逐项一致。下一步优先增加非满滑窗与回绕后检查点的对照，检验全上下文恢复对写头和槽空洞的适用边界。四臂逐位验证（本地记录 `benchmarks/wsl-baseline/p03-full-context-cross-20261216T003722Z-R2N99J/verified.json`） · 输入与产物绑定（本地记录 `benchmarks/wsl-baseline/p03-full-context-cross-20261216T003722Z-R2N99J/verification.sha256`）。


### P03-36 · 384 Token 回绕反例：全上下文恢复仍丢失写头

五片原版 CUDA、零 GPU 专家预算、默认 cuBLAS；从同一冻结长请求取前 513 个 token。保存点前运行三次 128 行，在 384 Token 处以全上下文 API 保存 **21026686 B**；另起进程恢复，同样执行 `120+8+1` 到位置 512。两臂回读导出的序列快照在续算前逐位一致。原版断点已发生物理回绕：槽 `0–127` 放位置 `256–383`，槽 `128–255` 放位置 `128–255`，两臂槽布局相同，但连续臂写头 **128**，恢复臂写头 **0**。

读取下一批前的真实缓存日志，反推出位置 384–503 的已提交写入：连续使用 `128–247`，恢复使用 `0,128–246`。也就是说，仅凭静态槽位置和值相同无法重获相同的下一步写入位置。源码 `llama-kv-cache.cpp:5136–5198` 从 head 选择可覆盖槽，`llama-kv-cache.cpp:7279–7336` 的全上下文恢复连续重装已有槽并把 head 重置为 0，与实测吻合。续算/追加 logits 最大差 `1.10150 / 1.91121`，argmax `10451 / 515` 一致；专家集合 8/80 和有序 Top-6 4/40 相同，回绕测试逐位门槛为红。

下一步把“物理槽索引映射＋写头”作为检查点的成对验收条件。优先在隔离诊断中核查恢复原写头能否单独闭合此反例，再研究标号空洞、旧快照兼容和较小序列快照的实现方式。

回绕状态对照（本地记录 `benchmarks/wsl-baseline/p03-full-context-wrap-20261216T004041Z-Y0MZI2/wrap-parity.json`） · 首批实际写入布局（本地记录 `benchmarks/wsl-baseline/p03-full-context-wrap-20261216T004041Z-Y0MZI2/wrapped-write-layout.json`） · 归档哈希（本地记录 `benchmarks/wsl-baseline/p03-full-context-wrap-20261216T004041Z-Y0MZI2/analysis.sha256`）。


### P03-37 · 单因素恢复 SWA 写头，五片回绕逐位复现

复用 P03-36 冻结的同一 384 Token 全上下文文件、同一原版 CUDA 库和零 GPU 专家预算。隔离驱动通过 `llama_kv_cache::save_ubatch_metadata(slot_info{})` 捕获仅含写头及缓存状态标记的元数据，确认无槽位快照，在实验臂只将 SWA 写头从 0 恢复为实测连续值 128，再经 `restore_ubatch_metadata` 提交；二次回读核对实际写头。再跑相同的 `120+8+1` 到位置 512。

- 对照臂写头 0，首批写槽 `0,128–246`，原始恢复红档的五个状态／logits 产物及 120 项路由与读取逐位复现。
- 实验臂写头 128，首批写槽 `128–247`，与原版连续臂的三份序列状态和两份全词表 logits **逐位一致**；80/80 项 Prefill 专家集合及请求、40/40 项追加有序 Top-6 及请求全部相同。

本实验把回绕红档闭合为写头单因素。下一步以此约束持久化格式，在同资源上检验非满／含洞槽位；格式验收需同时保存原始有效槽标号、每个流的写头和对齐的有效张量数据。逐位验收（本地记录 `benchmarks/wsl-baseline/p03-full-context-head-20261216T004316Z-I2GTFr/head-parity.json`） · 复现驱动（本地记录 `benchmarks/wsl-baseline/p03-full-context-head-source.py`） · 证据哈希（本地记录 `benchmarks/wsl-baseline/p03-full-context-head-20261216T004316Z-I2GTFr/analysis.sha256`）。


### P03-38 · 五片非满滑窗含洞对照：旧空槽被压紧，本窗口仍可逐位恢复

复用 384 Token 回绕夹具，保存前仅从 raw SWA 移除已被下一查询掩掉的 16 个旧逻辑位置 `[144,160)`。实际写头仍为 128，物理槽 144–159 为空，现有 240 行；默认全上下文恢复保留有效行顺序，却将洞压到末尾的槽 240–255。全上下文文件为 20370942 B，3 个进程均续算 `120+8+1` 到位置 512。

- 现有格式默认恢复写头 0，首批写入 `0,128–246`；与含洞连续运行在 Prefill／追加的 logits 最大差仍为 `1.10150 / 1.91121`。
- 恢复写头 128 的实验臂使用 `128–247`，与含洞连续运行的三份序列状态和两份 logits 逐位相同，80 个 Prefill 专家集合与 40 个追加有序 Top-6 均相同。含洞连续运行的五份输出文件也逐位匹配无洞连续控制。

这个例子在首批内覆盖了中间洞涉及的旧槽，且可见历史的槽未被压紧移动，故写头修复足够。更一般的持久化需要记录原物理槽标号和值、写头及容量契约；保留可见区域空洞或换入不同容量将另设用例。三臂实测与槽表（本地记录 `benchmarks/wsl-baseline/p03-full-context-holes-20261216T004452Z-gMsW4p/holes-parity.json`） · 连续对照（本地记录 `benchmarks/wsl-baseline/p03-full-context-holes-20261216T004452Z-gMsW4p/original-continuous-compare.txt`） · 复用与命令绑定（本地记录 `benchmarks/wsl-baseline/p03-full-context-holes-20261216T004452Z-gMsW4p/analysis.sha256`）。


### P03-39 · 固定 GPU 临时专家分派的首批正确性夹具

沿用 P03 首批 128/请求几何 384 的五片 CUDA 探针。原版同配置在第 0 层都产生 136 名 SSD 候选，实时规划分别派 56/57 名、550/555 条路由给 GPU，本轮先隔离 GPU 分派选择对逐位正确性对照的影响。只在独立源码树的诊断库加入可控前缀：沿用既有候选排序、可搬运检查、设备槽及冷读取上限，固定从合格序列派前 8 名；未读取监测权重或 GPU ID 前，不将同一个数目等同于同一分派。`live` 臂仅记录、不固定长度。记录实际派送顺序、数据来源、128×6 有序 ID 与 F32 权重位模式，并与 GPU 执行完毕的计数交叉核验。真实耗时、后续成本学习及 I/O 优先级仍可变。

模型外红测：同层使用两套成本线，原版分别派 0/3 名而不能执行指定的 2 名。隔离候选在整读与流式两种调度中均通过红绿测；候选置入之后仍排除常驻和不可搬运专家，并继续遵守 SSD/显存槽位约束。原有 `test-ssd-prefill-cost` 与 `test-ssd-runtime-policy` 亦通过。标准 `linux-cuda` 配置并构建 `ggml-cpu`，候选与原版的关键编译选项一致。五片实测在相同稠密 CUDA／KV 和 2 GiB GPU 专家预算下串行做普通、张量采样和 live 三种成对对照。

诊断补丁（本地记录 `benchmarks/wsl-baseline/p03-fixed-prefill-placement-20261216T004850Z-7XK0fI/diagnostic.patch`） · 构建与夹具哈希（本地记录 `benchmarks/wsl-baseline/p03-fixed-prefill-placement-20261216T004850Z-7XK0fI/build.sha256`） · 实测运行器（本地记录 `benchmarks/wsl-baseline/run-p03-fixed-prefill-placement.sh`）。

**五片实测通过。** 六臂均提交首批至位置 127。四个固定臂一致：每层八名 SSD 临时专家，40 层共 320 次专家派送、11,379 条 GPU 路由，40×128×6 个有序专家 ID 及权重位模式逐项相同；逐层请求字节完全相同，合计 37,734,170,624 B。两次张量采样（含 `ffn_moe_out-0`）全字节相同，且普通臂与采样臂的 5,942,628 B 已提交状态逐位相同。两次 live 对照在零基层 1 首次出现分派差异，在层 2 首次出现有序 ID 或权重差异，最终状态相差 4,412,063 字节。已有零 GPU 专家预算对照与本次同设备非零派送点共同支持：对于这个 CUDA 窗口，动态专家分流足以解释同输入复验的位差；固定分派可作为数值验收档，实时规划继续作为性能档。固定前缀仅在匹配批几何且核对实际分派的验收里可比；P01 改变分组或专家来源时，须先做相同后端的逐位控制，再将实时异构端到端结果与固定分派结论分开报告。

六臂逐层对照（本地记录 `benchmarks/wsl-baseline/p03-fixed-prefill-parity-20261216T005004Z-YruNCH/dispatch-parity.json`） · 六个共享库绑定（本地记录 `benchmarks/wsl-baseline/p03-fixed-prefill-parity-20261216T005004Z-YruNCH/linkage.log`） · 证据哈希（本地记录 `benchmarks/wsl-baseline/p03-fixed-prefill-parity-20261216T005004Z-YruNCH/analysis.sha256`）。


### P01 · 五片双层切口：冻结读取量与状态契约

对五片 `9+8` CPU 短窗（8 线程、RAM/VRAM 专家池与预取关闭）按位置取得有序 Top-6，按五片 GGUF 的每层、每 expert、每个角色的 4 KiB 读区间复算。80 条原分批读取逐条相等，已实测的末层合并也逐字节命中。设两批专家集合为 A、B，单专家对齐后的读量为 w(e)，保持路由、来源和格式不变时，每层 `读量差=∑_{e∈A∩B} w(e)`。

| 模型层（从 0 数） | 双批专家数 | 并集／交集 | 双批请求 B | 单次合并请求 B | 少读 B |
|---|---:|---:|---:|---:|---:|
| 38 | 43 / 33 | 67 / 9 | 582303744 | 513347584 | 68956160 |
| 39 | 42 / 33 | 66 / 9 | 685211648 | 602976256 | 82235392 |

双层目标是整网请求 `18311667712→18160476160 B`（−0.826%），总共少 `151191552 B`，其中层 39 已实测，层 38 为预测。同窗层 38 原两次 I/O 等待合计 139.321 ms；若等待按请求量同比，层 38 的额外开销收支点约 16.5 ms/组。17 行用于验收，原 U128 长历史窗口的 70 个批次在 `G=512` 时，双层模型的请求节省估计为 79.971 GB，等待节省估计为 9.342 s（约 519 ms/组），仍需实际同资源墙时测量。逐层读取目标与源指纹（本地记录 `benchmarks/wsl-baseline/p01-two-layer-replay-20261216T005235Z-2XB91m/byte-targets.json`）。

**方案比较。** 推荐沿用尾层 GGML 交接，增设双层、两微批 bootstrap：两个批依次跑至层 38 的 routed FFN 入口；先在原 `9/8` 宽度分别执行 routed FFN、共享专家与 HC 余部；两批按原序进入层 39 注意力与原路由宽度，首个验收条件关掉所有聚合。待逐位通过后，才分别开启一层或两层只针对专家读取的聚合。强对照可用原始整网微批顺序下的定界保留：短夹具理想跨边界保留 151191552 B 的交集载荷，用于分离“只省重复读”与“层优先执行”两项收益；实时实现仍需只依据过去，另有缓存容量对照。另一个候选是把尾层 attention 合成 17 行；现有证据表明宽度/槽布局能改变 kernel 和结果，此版保留两个原始 attention 几何。

**交接与失败契约。** 真权重中，层 38/39 的 raw SWA 各写本层；两层读取层 20 共享的压缩 KV，使用层 36 每原微批实际产出的 Top-K 决策；Engram 只在层 1/14。每个微批在 `apply_precompute` 后、推进另一批之前冻结绝对位置、序列、读视图尺寸和物理写槽，以及 raw mask/索引、实际 Top-K mask/索引、压缩读域和 padding。I32 压缩索引以本批 `n_raw` 为偏移。首个用例限定为单序列、两批没有互相覆盖可见槽且 backing 不 grow/迁移。后批可提前向层 20 的 append-only 压缩历史写入，但恢复前批原视图和 mask，且必须验证有效区的数据未覆盖。层 38→39 跨图交接完整 `l_last` 和 `pre_mix`，继续以原微批宽度执行 shared FFN、HC 和输出掩码。Engram 仍按原微批顺序从 token 历史计算。

`llama-context.cpp:4748–4837` 当前在执行每个 producer 后即推进 `mctx`；`ggml-backend.cpp:6565–6680` 的 plan detach 只搬迁分派/图元数据并校验 arena epoch，保留的指针不能代替独立输入字节或历史可见性。使用宿主票据为不可变交接载荷和最坏重放 scratch 预留额度；复制前 fence，提交后失败沿现有候选状态清理路径并标明不可原地盲重试。下一片先在隔离小模型构造冻结视图的正例及可见槽覆盖的拒绝例，覆盖 dense/I32 顺序；然后复用五片 `9+8` 源状态，在相同后端逐层逐位验证，验收 4,080 项 Top-6、五份全词表 logits、两份状态并补一次恢复续接。扩大样本再覆盖阈值后的第 20 层候选过滤，以及 SWA 回绕场景。


### P01 · 冻结视图组件：本批索引与可见槽防覆盖

在隔离树 `/home/user/ds1214-lab/p01-two-layer-engine` 添加 `engine/src/ssd/prefill-tail-view.h`。模型外验收覆盖：独立保存 dense F16/F32 掩码的原始字节；I32 索引保有本批原顺序及 `n_raw` 偏移，校验每行的压缩可见上界、`-1` 占位键及完整长度。保护函数以明确的物理槽集合和布局世代执行拒绝检查：允许两批读写集合不相交；若写槽覆盖原可见槽、布局世代变更或任一槽越界，则拒绝。前批可见槽、布局世代和真实访问方式须由后续 graph adapter 提供；模型外测试只验证容器和合同。

红测先重现原树无对应组件。独立 C++17 `-Wall -Wextra -Werror` 及 ASan/UBSan 均通过；标准 `linux-cpu` 预设构建并运行定向 CTest **4/4**（历史视图、相邻两批、张量交接、路由观察）。三文件补丁正向／逆向检查通过，与测试日志均已哈希归档。下一片以原有 DSV4.1 Q8_0 小模型采集实际缓存写槽、mask 及索引，验证 disjoint 与写冲突，再接两层分段图。红绿日志与补丁（本地记录 `benchmarks/wsl-baseline/p01-tail-view-20261216T005454Z-LZoL17/tail-view.sha256`）。


### P01 · SSD 托管 Q8_0 的原生物理槽和注意力视图

在固定 DSV4.1 Q8_0 六层模型（seed 42）的独立上下文中，用真实 `init_batch` 按 9+8 切分，分别 `apply()`，再以现有 DSV4 raw cache 填充 GGML I64 写槽、F16 causal mask 与 I32 sparse raw indices。两批 `n_raw=256`，每一查询的 F16 有限槽集合与真实 I32 非负列完全一致；A/B 可见槽并集为 9/17，原 native CSA plan 的末行可见容量为 4/8。发布 B 后，A 的掩码仍逐字节保存在冻结视图。将 B 的首个写槽替换为 A 的末个可见槽 8，重放保护拒绝；未注入的真实写槽可通过。

随后运行相同 `9+8` 的标准托管推理，12 条读取事件、末层 20201472 B、整网 134676480 B，路由记录和状态／logits 合并摘要 `679a4f932ec1624d` 与原候选运行逐字节相同。标准 CPU 构建、定向 CTest 4/4。对照的临时合成权重要求 WSL 原生 ext4：D 盘挂载实例实际遇到 Direct I/O 短读，移动到 ext4 后通过；诊断和原推理上下文各用独立遥测文件。此片已覆盖原生 raw 输入与 native CSA 可见计数；下一片接到两层阶段图，冻结实际 Top-K 输出张量及压缩缓存读形状。见证和证据校验（本地记录 `benchmarks/wsl-baseline/p01-tail-view-managed-20261216T005633Z-OYiSWv/verification.sha256`） · 复现脚本（本地记录 `benchmarks/wsl-baseline/run-p01-managed-tail-view.sh`）。


### P01 · Q8_0 尾层实际 Top-K 掩码交接见证

SSD 托管 DSV4.1 六层小模型、seed 42、全 CPU。两个 `9+8` 微批，采样 `k_all` 的两个来源及尾层实际 `kq_mask` / `kq_mask_idx`，两批 raw／压缩 KV 列宽均为 `256 / 256`。在 A、B 都运行完后，按原 dtype 和形状分配独立 GGML buffer，回填并回读；主动更换 `n_raw` 的绑定检查拒绝，原形状输出全部逐字节一致。

- F16 稠密路径：每行 512 列，A/B 掩码分别 9216 / 8192 B。
- I32 稀疏路径：每行 24 列，A/B 掩码分别 864 / 768 B；本批 raw 偏移及压缩可见上界检查通过。
- 两档分别与自己的无采样控制逐项匹配，均 12 条专家读事件、134676480 B，保留完整有序路由与同档 logits／状态摘要；定向 CTest 4/4。两档原生算路的摘要分别为 `3579622f66818ea3`、`679a4f932ec1624d`，保持分档验收。该结果覆盖真实张量从捕获到 GGML buffer 的交接。下一阶段先用固定掩码形态构造双层分段、关闭专家聚合的对照。

复现实验与补丁（本地记录 `benchmarks/wsl-baseline/p01-tail-topk-20261216T010200Z-T9rd50/witness.sha256`） · 运行器（本地记录 `benchmarks/wsl-baseline/run-p01-tail-topk-witness.sh`）。


### P01 · 倒数第二层按原几何运行独立 FFN

在 `p01-two-layer-engine` 中为 DSV4.1 现有切图增加指定层的入口和中间层输出。生产图运行至指定层路由，继续使用七张量交接合同；消费图调用原 routed/共享 FFN 和 HC post，产出完整 `l_last` 及供下一层使用的 `pre_mix`。阶段图使用显式入口，旧构造函数仍按原尾层语义调用。`test-dsv41-tail-topk` 的小模型针对位置 `0..8` 与持有真实九行前缀的 `9..16` 各跑原始整图和拆开的 FFN。红测缺少指定层接口；首个运行红测显示整图 `ffn_moe_topk` 读出了不属于专家 ID 域的值（如 977613685）。源码 `ggml-alloc.c:1539–1548` 在 view 无使用者时释放可被复用的底层；在对照夹具显式延长底层至读取完成后，该假差异消失。

C++ 标准 CPU 构建通过。六层模型的零基层 4：两片分别逐位匹配 54/48 条有序 ID 及对应权重、73728/65536 B HC 流、144/128 B `pre_mix`。相关 CTest 4/4；新库上的托管小模型原构建拓扑、稀疏/稠密注意力两档均复现上轮路由、读量和输出状态摘要。本片验证任意层 FFN 切口与交接，接下来重建层 5 attention 并用冻结 KV/Top-K 载荷继续，组合闭合后再进行五片双层聚合。上一轮二进制及库另存 WSL 隔离快照，恢复指纹位于该次见证目录 `reproduction/frozen-binaries.sha256`。构建、红绿测试与补丁（本地记录 `benchmarks/wsl-baseline/p01-penultimate-ffn-20261216T010427Z-BzNg2c/verification.sha256`）。


### P01 · 末层续算三段图：同光标、自有索引

在既有指定层切分上加最后一层的显式入口。以原微批形状接收独立连续 F32 `l_last` 与 `pre_mix`，从末层调用原有 Attention、路由／FFN、HC 和输出头。模型图复用本批原生 KV 上下文和放置，限定于末层自己生成索引或纯 SWA；若依赖前层的 Top-K，现入口直接拒绝。红测先见续算构造器缺失。标准 CPU 构建及受管理小模型原路径回归通过。

六层 DSV4.1 小模型同原微批（9 行空前缀、8 行真实九行前缀）分别对比完整图与三段图。默认 I32 稀疏和强制 F16 稠密两个配置，各自两批的 512 B 全词表 logits 及 24700/38628 B 序列状态逐字节一致；相关 CTest 4/4，托管小模型原路径的路由、读量及摘要亦复现。下一片制作共享压缩与共享索引的夹具，并把原 Top-K 作为外部输入；随后验证真实两微批时间顺序变更。证据 补丁、红绿对照与哈希（本地记录 `benchmarks/wsl-baseline/p01-last-resume-20261216T010838Z-CNGFCD/verification.sha256`）。


### P01 · 共享压缩 KV 与 Top-K 的尾层续算通过原微批对照

用固定 seed 42 的六层 GGUF 测试权重，省略末层七个可选 compressor/indexer 张量。正式加载器确认末层（零基层 5）的压缩 KV owner、索引键 owner 和 Top-K 发布者均为层 4。原阶段图在该夹具触发明确拒绝。新生产图在指定 FFN 切点额外导出实际索引掩码、来源层、Top-K 数和 raw 读宽；消费图按同批原 raw 读宽和模型来源校验后构造独立输入。消费图调用原有共享压缩 KV 读取。首个 F16 执行红测定位到连续张量搬运器尚未接受 F16；扩展原始字节传递后通过，I32 保持原样。

**四组逐位通过：** 稠密 F16 的 9/8 行源掩码 4608/4096 B；稀疏 I32 为 864/768 B。三段图和相同几何原整图，每臂 512 B 的全词表 logits、20676/32556 B 序列快照分别逐字节相等；自有索引模型仍通过，定向 CTest 4/4。原微批的 KV 光标仍用于每次续算。下一片用独立照会保存 A/B 的原始写槽及读视图，再测共享组选取不变、执行顺序发生变化时的数值与状态。运行、红测及构建哈希（本地记录 `benchmarks/wsl-baseline/p01-shared-reader-20261216T011117Z-I99cpX/verification.sha256`）。


### P01 · 两批共享索引的实际执行顺序变更

复用零基层 5 共享层 4 的六层 GGUF。将 A/B 的前缀图依原顺序执行；在各自 KV 光标上构造并绑定最后一层图，将输入冻结在独立调度器 arena。A 的 KV 写槽与 B 的不相交，同一布局世代下两批各保留原索引掩码。两批前缀都完成后才执行两个倒数第二层 FFN，按原 9/8 几何交接 `l_last`、`pre_mix`；最后依 A/B 执行尾层。运行器核对六个阶段的观测顺序，当前算法关掉读取合并。

F16、I32 两档分别与各自原生逐批完整图逐位匹配：两批各 512 B 的全词表 logits、32556 B 最终状态，另一次固定追加的 512 B logits 与 33348 B 状态。相关 CTest 4/4。此实验用驻留小模型、单序列、空前缀和独立 arena 证明调度顺序，后续将以真实托管 SSD 路径核验专家路由与物理请求，再考虑合并以及共享 arena 的容量成本。复现与证据（本地记录 `benchmarks/wsl-baseline/p01-reordered-pair-20261216T011529Z-OjkE25/verification.sha256`）。


### P01 · SSD 托管双微批重排通过路由、读取和续接对照

用 WSL ext4 上现场生成的六层 Q8_0 GGUF，末层的共享压缩 KV、索引键、Top-K 均来自倒数第二层。标准 CPU 构建新增独立诊断目标 `test-dsv41-managed-reorder`，通过原生预算入口、SSD CPU sink 和实际 NVMe 读取执行 `前缀 A/B → FFN A/B → 尾层 A/B`。首轮调度器遗漏后端断言保留在 `p01-managed-probe-20261216T011907Z-nxgDQv`：托管调度器第 0 个后端不一定是 `graph_params.backend_cpu`，重建 arena 时复制原生后端与缓冲类型列表，保持 CPU sink 的设备绑定。

聚合、预取和 VRAM 缓存关闭。F16 稠密和 I32 稀疏各自与原生顺序匹配：12 次 Prefill 专家调用覆盖 612 项有序 Top-6 及 F32 权重位模式；每臂 240 次读取、134676480 B，按 `(层,位置,行数)` 匹配。两批及 1 Token 续接各 512 B 全词表 logits、续接前后 32556/33348 B 序列状态逐位一致。续接另有 6 层 36 项有序 ID 与 108 次、60604416 B SSD 读取一致。将候选第 4 层 B 批首个路由权重翻转一位，复核器定位 `(4,9,8)` 并拒绝。旧驻留夹具两档和定向 CTest 4/4 通过。补丁及正反向试应用、原始遥测、复现实验脚本和失败样本均已归档：证据清单（本地记录 `benchmarks/wsl-baseline/p01-managed-reorder-20261216T012050Z-verified/verification.sha256`）。

下一个验收点：保持各原 9/8 行核形状，引入有界、顶层两批的专家权重复用，在正确性条件不变下对照读取字节，再用五片短窗核验双层去重收益。当前托管结果只校验调度与真实 I/O 守恒，还没有提供双层提速数据。


### P01 · 同层两批直接读取专家保留：Q8_0 双层 A/B

在隔离源码增加显式两调用窗口。首批的完整专家按请求顺序，复用原读环的提交与完成状态，直接读入由主机内存仲裁器批准的页对齐缓冲；环仍持有读请求的 credit，保留缓冲不参与 fixed ring buffer。第二批按模型层、专家 ID、文件身份、偏移、读宽和有效载荷几何匹配，命中绕过 SSD，未命中走原读环。两批仍各按 9/8 行执行原核；第二批结束、层不匹配或执行失败时释放窗口。当前由诊断夹具显式启用，限定 CPU、关闭 lookahead；保留区不占 Decode 缓存槽。

固定 seed 42，同一托管小模型、相同独立 arena、两档掩码均得相同结果：容量 16 MiB 时，零基层 4/5 第二批保留交集 7/6 个专家，整网 Prefill 读取从 134676480 B、240 次降到 112791552 B、201 次（两项均 −16.25%）。3366912 B 容量时每层保留两个，读量 127942656 B、228 次（−5%）；4096 B 装不下单个完整专家，正常回退至 134676480 B、240 次。六个候选臂均核对完整 612 项有序 Top-6+权重位、两批与续接的 512 B logits，以及 32556/33348 B 序列状态。零容量控制含旧驻留夹具与定向 CTest 4/4。额外 CPU sink/Prefill 设备回归 4 通过；4 项既有有限 cgroup 专属用例按环境跳过。

日志、复现、补丁及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-pair-dedup-20261216T012409Z/verification.sha256`）。下一片：五片 CPU、原 17 Token，先验证共享索引与 Engram 路径的重排控制，再测保留；固定轨迹中层 38/39 首批读量 329457664/383717376 B，建议用 384 MiB 单层上限覆盖两层，预期少读 151191552 B（整网 −0.826%）。这两个百分比分别对应已测小模型和五片离线预测；吞吐继续在较长短窗做重复实测。


### P01 · 完整五片模型双层保留通过真实短窗

固定 17 Token（9＋8）和输出位置 1、7、12、16，八 CPU 线程，以五片 UD‑IQ1_S 依次运行 native 与重排控制／候选。加载器验证最后一层共享压缩 KV 来自零基层 20、Top-K 来自 36，且 1/14 启用 Engram。重排实际执行两批前缀 → 两批层 38 FFN → 两批层 39 attention/FFN。两组实验都保留 80 个逻辑 Prefill 调用，读取正好按冻结路由预测变化：

| 零基层 | 原读取 B | 384 MiB 保留 B | 节省 B / 专家 |
|---:|---:|---:|---:|
| 38 | 582303744 | 513347584 | 68956160 / 9 |
| 39 | 685211648 | 602976256 | 82235392 / 9 |
| 整网 | 18311667712 | 18160476160 | 151191552 / 18 |

物理请求从 7272 降到 7218；追加的 40 层共 240 项有序专家 ID、1803382784 B 读取一致。按 `(层,原输入位置,微批行数)` 逐项对照原生与候选，并与之前独立标准驱动的冻结证据相核：4080 项有序 ID、权重位，2585600 B 全词表 logits（四行 Prefill＋一行 Decode），822420 B / 868548 B 状态均逐位一致。控制臂核对全部原读取字节；将其冒充保留臂，验证器在 `(38,0)` 拒绝。合成 F16/I32 驻留及托管回归和 CTest 4/4 通过。候选采样的最低 WSL `MemAvailable` 为 24.154 GiB。

控制臂（本地记录 `benchmarks/wsl-baseline/p01-real-reorder-20261216T012716Z-p3BMG4/verified.json`）；保留臂、补丁、复现构建与 SHA-256 清单（本地记录 `benchmarks/wsl-baseline/p01-real-reorder-20261216T012742Z-8Y6eBV/checkpoint.sha256`）。此轮验收目标是位级和读量；下一步在标准执行入口试验有界尾两层重排，首先以 KV 物理槽和压缩共享历史检查来限定可用窗口，再做 2K/4K/8K 的运行时消融。独立 arena 的构建/驻留开销也纳入对照。


### P01 · 标准入口反例与真实 KV 写计划准入

公共 `llama_decode` 五片反例脚本 `run-p01-standard-tail-pair.sh`：固定输入与已存的所有输出逐位相同；指定 384 MiB 后，当前标准入口缺双层路径提交标记，验证器按合同失败。证据 `p01-standard-tail-20261216T012924Z-UqIW6R/verification-error`。这是下一片标准入口红绿测试的红臂。

本片实现只读 `can_replay_fresh_tail_pair`。仅检查首两批、同新序列 stream 0；原生 raw/SWA 分配器生成的两个实际写槽集合须不重叠、落在容量内且仍空闲。压缩尾层须共享前层 KV 与 Top-K，核对实际模型归属及压缩比；直接用 `plans_*[1]` 的后批写槽（包含 dummy）检查前批受保护的行。I32 稀疏候选保护 `max(n_visible)`；稠密候选保守保护全部 padded `n_kv`。更换掩码 dtype 时必须重新判定；后续标准入口要在首个 graph 提交前证实实际导出的 dtype，并对写入过的失败路径整序列失效。单元反例涵盖稠密填充、实读行覆盖及无效写槽。

在五片 17 Token 的真实分配计划上，稀疏判为可执行，稠密判为拒绝；探测前后序列空、KV generation 相同。实际 I32 重排控制仍匹配 4080 项权重位与全部阶段 logits、续接状态。定向 CTest 4/4，补丁正反向试应用及哈希通过。证据（本地记录 `benchmarks/wsl-baseline/p01-tail-preflight-20261216T013049Z-T26oFZ/checkpoint.sha256`）。下一片将准入函数放在标准入口首写之前，并用已封存的同一公共 API 驱动转绿。


### P01 · 标准 llama_decode 接入完成：五片首窗

标准 CPU 入口新增显式实验开关 `INFERSSD_P01_TAIL_PAIR_MIB`。先验证单序列空前缀、实际 raw/压缩 KV 槽位和有效掩码，再执行两批前缀、倒数第二层 FFN、尾层。相同形状的中间张量直接在阶段图之间复制；各阶段走原调度器预算、专家 I/O 与计算。控制分支在首写前拒绝后可回退；已经提交的执行错误按整条序列失效处理，后者的故障注入留给下一片验证。

将第 256 点的公共 API 红臂转绿：固定五片、17 Token、8 线程，`384` 档实际提交一次（`reuse_layers=2`），整网 18311667712→18160476160 B、7272→7218 次读取。4080 项 Prefill 路由位与 240 项 Decode 专家 ID、五行全词表 logits 和两份序列状态保持逐位。另强制稠密掩码，在开启和关闭开关时均执行原生 80 次 Prefill 调用，物理读量、路由和输出状态逐位一致。定向 CTest 4/4，补丁正反向试应用和哈希通过。

单次短窗 Prefill 计时为旧控制 6.718 s、标准候选 7.243 s；当前独立 arena 和调度成本下，已观察到的读量节省未转化为这次的吞吐收益。下一步先处理只取最后一行的普通 Prompt、提交后故障注入和图 arena 复用，再扩大安全窗口做 2K/4K/8K 重复消融。 候选、稠密回退、构建、补丁和日志（本地记录 `benchmarks/wsl-baseline/p01-standard-tail-20261216T013549Z-OruBH6/checkpoint.sha256`）。


### P01 · 常规 Prompt 仅请求末位 logits 的标准路径

以原公共五片驱动仅改变输出位置为 `{16}`，红臂复现首个微批没有输出时的 `counts[i] == 0` 入口拒绝。候选移除该拒绝，沿用原尾图的零行输出形状，完整执行两批专家和 KV 写入，仅跳过零行 logits 的导出。首批仍在遥测中覆盖所有 40 层及完整 Top-6。

五片 UD‑IQ1_S，固定 17 Token、9＋8 微批、8 CPU 线程，384 MiB 档提交一次。4080 项有序路由与权重位、续接 240 项有序 ID、1034240 B 的两行 logits 与 822420/868548 B 状态逐位匹配；读取量 18311667712→18160476160 B、7272→7218 次。原四 Prefill 输出位置复验通过，定向 CTest 4/4。该对单次 Prefill 6.765→7.039 s，仍需优化阶段调度开销。下一片安排提交后故障注入和重放门槛，再扩大到非空前缀及普通长窗。

构建、红臂、真权重两臂、回归、补丁及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-final-output-20261216T013824Z-tWkUQd/checkpoint.sha256`）。


### P01 · 标准入口提交后中止与同上下文重放

五片 UD‑IQ1_S 用公开 `cb_eval` 注入真实图中止，沿用普通 Prompt 的 17 Token、9＋8、8 CPU 线程、末位输出与 384 MiB 保留上限。A 臂在第一批前缀 `l_last-37` 已完成时中止，观测 38 次专家调用，序列最大位置为 8；B 臂在第二批倒数第二层 `l_last-38` 已完成时中止，观测 78 次专家调用、68,956,160 B 已由保留区复用，序列最大位置为 16。两臂均返回 2，清理后最大位置均 −1，且没有产生 logits 遥测。

关闭注入后不重建上下文、不恢复磁盘状态、保持 Prefill 阶段，直接重新提交同个输入。两臂均实际完成一次双层候选提交，80 层次、4080 项有序 Top-6 和权重位、逐层读量和复用命中均匹配第 258 点干净参考；两份全词表 logits 及 822420/868548 B 状态逐位匹配。定向 CTest 4/4。此次只增加公开 API 测试驱动和核对器。两处中止、重放、复现与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-tail-cancel-20261216T014001Z-ArL2Hi/checkpoint.sha256`）。下一片以真实非空 raw SWA 读槽集合为准建立窗口准入，保护提交前已有历史，再向多窗口吞吐消融推进。


### P01 · 非空前缀窗口的真实 KV 准入探测

固定五片 UD-IQ1_S、8 CPU 线程。先实际提交 2 Token 前缀，再让原生分配器规划位置 2–18 的 9＋8 窗口。旧空序列准入在此触发明确红测。增加只读探测选项：要求输入连续、紧接序列历史、stream 0、两个计划写集彼此不交且每个写槽都空闲；共享压缩 KV 仍按实际稀疏/稠密读范围判定。窄片保持标准入口调用既有空序列包装，非空选项只用于本探测，等待失败恢复机制。

真实前缀下，I32 探测通过，稠密被压缩读范围条件拒绝。独立见证在第一批原光标用原生稀疏 mask 生成器获取 11 个真实可见 raw 槽，随后读取分配器给第二批的 8 个写槽，二者不交；将后一组末槽替换为任一可见槽，判据拒绝。撤销临时元数据后，2 Token 历史的 130500 B 序列状态与布局世代保持位级一致。单元 CTest 4/4，原空序列常规 Prompt 五片读量、路由与续接再验通过。红绿、补丁、回归和校验清单（本地记录 `benchmarks/wsl-baseline/p01-live-preflight-green-20261216T014233Z-9jOuIv/checkpoint.sha256`）。下一片用内存快照或针对性状态日志保护提交前历史，再验证真正非空前缀执行及失败恢复。


### P01 · 非空前缀接入标准路径，提交后可恢复旧历史

`INFERSSD_P01_TAIL_PAIR_STATE_MIB` 显式启用预算内的序列检查点。首个版本限制到单序列 stream 0、原始物理槽与位置从零连续、总窗口不超过 SWA 长度、通过真实 raw/压缩写槽准入。首次候选误用了 DSV4 的抽象 `seq_pos_min`（返回可回滚边界，即末位置），导致实际回退；原因为接口语义，改用底层 SWA 槽范围验证。内存不足或未开启检查点时走普通路径；已提交失败时先排空并清理被写状态，再恢复检查点与完成位置。

在完整五片 CPU 上实际先写两 Token，再以 9＋8 追加 17 Token。原生、关闭检查点、开启检查点、中止后重放四臂的 130500 B 前缀、后续 logits 和序列状态逐位一致。注入在第 78 次追加 Prefill 专家调用后进入中止，返回 2，位置 18→1，无中间 logits；同一上下文重放的追加 4080 项有序 Top-6 及权重逐位匹配原生。开启时两层分别节省 91934720 / 91365376 B，总计 183300096 B。定向 CTest 4/4。当前单窗证据局限于未回绕，下一片优先减少独立图构建/预算开销，并建立跨窗口的可测吞吐方案。四臂、补丁、重放和校验（本地记录 `benchmarks/wsl-baseline/p01-live-cancel-green-20261216T014800Z-Of2y1r/checkpoint.sha256`）。


### P01 · 跨层复用同一个专家保留缓冲区

实验开关 `INFERSSD_P01_TAIL_PAIR_ARENA=1`。倒数第二层的第二批专家调用排空后，立即清掉索引与命中状态，只暂留已经获批的 384 MiB 页对齐空间。最后一层从头写入自己的权重，复用空间并跳过再次申请与触页。窗口中止、转入 Decode 或调用不匹配时清理。旧 API 缓冲策略仍可作为对照。

完整五片 CPU、17 Token、9＋8、8 线程、相同 I/O 读量与输出，按独立/共用/共用/独立顺序跑 4 臂。层 39 重新申请约 127.52～148.42 ms，共用时 0.230～0.291 µs；两层申请和触页均值 321.476→167.576 ms。相对两层各自分配缓冲的 P01，Prefill 平均 7.139→6.925 s（−2.99%），两对分别少 199.4/227.6 ms。各臂匹配 4080 路由权重、五行 logits、续接状态与 18160476160 B / 7218 次读取。另在第一层已共用准备后、第二层尚未接管的边界中止，同一上下文重放逐位；日志证明重放重新申请层 38，而后才复用至层 39。定向 CTest 6/6。实测、构建、补丁和 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-pair-arena-abba-20261216T015046Z-VtaUbJ/checkpoint.sha256`）。


### P01 · 连续两窗五片对照与分段计时

取此前 8K 检索文档的前 128 Token，固定 8 CPU 线程、两个 64 Token 公共 API 请求（每请求 32＋32）、1.5 GiB 的跨层共用专家区和 16 MiB 检查点上限。候选两个窗口均提交，第二窗实际接续非空前缀。四层次边界共复用 230 个专家，窗口 0/64 分别少读 789454848/1142226944 B，总计 1.931681792 GB（相对原生 −2.38%）。完整 30720 项有序 Top-6 与权重、三行全词表 logits、两窗及续接状态逐位一致。定向 CTest 6/6；候选最低 WSL `MemAvailable` 为 22.812 GiB。

该顺序的一对 A/B：原生 15.534＋14.672 s，P01 16.175＋15.271 s，累计 30.206→31.446 s（4.238→4.071 tok/s）。P01 的两窗内部合计：建图 7.459 ms，图内存预留 24.846 ms，第二窗快照 0.357 ms，专家缓冲准备 1556.113 ms，包住同步执行与阶段完成的计算段 29838.751 ms。前者只计候选内部阶段，不能与原生的不同边界相减；单对结果将缓冲分配与触页定位为首要削减项。下一对优先在明确预算内按实际首批选中的 Direct I/O 页延迟分配或按需承诺，然后做同配置多轮次对照。当前 128 Token 为两个短窗口，与 128K 长文目标分开记录。

数据、逐臂状态、图计时、构建和 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-two-window-20261216T015346Z-k7eMsF/checkpoint.sha256`）。


### P01 · 按首批 SSD 实际读量触页（检查点 264）

新增默认关闭的 `INFERSSD_P01_TAIL_PAIR_DEMAND=1`。在 CPU sink 确定当前层的真实直读请求之后，按原顺序只装入能完全容纳的专家；保留虚拟地址范围，新增物理页与第一次索引元数据由现有 host ledger 批准，触页完成后才允许 Direct I/O 使用。层 38 排空后清除索引，层 39 复用已触页前缀并按差额增长。可检测的预算/分配拒绝恢复普通 ring 路径。

五片 CPU 实机、同一检索输入前 128 Token（两窗 64，物理 32×4），每窗配置上限 1536 MiB。两层的新增触页量分别为 543965184＋132079616 B、605261824＋98197504 B，峰值 **644.73 / 670.87 MiB**，相比旧固定触页少 **58.03% / 56.32%**。四次捕获与旧版对账一致，专家读取仍少 1.931681792 GB、复用 230 项。30720 项有序 Top-6 及权重、三行全词表 logits、两窗及 Decode 续接状态逐位一致。候选最低来宾 `MemAvailable` 23.674 GiB。

缓冲准备从历史 eager 的 1556.113 ms 降至 421.010 ms（含扫描、预算及触页；其中 421.003 ms 已计入 `compute_us`），下降 72.94%。历史 eager 总 Prefill 31.446 s，本轮按需 30.437 s；不同轮次的整体差异仍需交错复测归因。本轮同组原生 30.466 s，速度基本持平。五片中止实验在 78 次专家调用后返回 2，位置 16→−1、无 logits；重放从零触页层 38 的 329457664 B，层 39 只追加 54259712 B，4080 项路由权重、两行 logits 和状态均逐位。定向 CTest 6/6，CPU 构建、累计补丁正反向 dry-run、日志校验均通过。

下一步先验收非零起点、环形回绕及状态恢复，再推进 2K/4K/8K 短周期消融。补丁、实测、复现与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-demand-20261216T015741Z-X7uSsf/checkpoint.sha256`）。


### P01 · 物理滑窗回绕后，普通序列快照续接出现差异（检查点 265）

固定五片 CPU 与先前检索文档，8 线程、物理 32 Token 微批，使用 `swa_full=false` 将 raw SWA 物理容量从默认 2048 槽缩至 256 槽，模型注意窗口仍为 128。五次 64 Token 原生 Prefill 到位置 319，导出 6930276 B 完整序列快照。通过状态二进制解析确认序列化的 raw 槽遍历顺序确为 `[256..319]`、`[192..255]`。保持同一上下文、同一后续输入，先原地追加 64 Token，然后清空内存、恢复快照至 319 再追加同样 64 Token。两条路径均返回成功、到达位置 383，生成完整词表 logits。

**逐位反例：**续接的 80 次专家路由调用均出现差异（首处是位置 320 的层 0）；15360 个有序专家 ID 中 6059 个不同，权重位 15354 项不同。最后一行 129280 个 logits 的比特均不同，最大绝对差 3.170425，argmax 都为 4468。续接完成后的 raw 逻辑位置及每位置的元数据相同，40 层 raw K 内容与压缩/递推状态序列化不同。据此普通序列快照不能直接作为当前 P01 回绕事务的逐位恢复依据。

源码证据：V1 按物理槽遍历定义写出逻辑行，不保存每行的物理索引和分配游标；导入调用 `find_slot` 再布局。I32 raw 掩码的非连续路径按物理槽扫描。首次探针的立即恢复工件被最终重放工件覆盖，因此尚未把差异唯一归因于重排、游标、输入准备或辅助状态。下一个小切片直接载入已有位置 319 的快照，逐逻辑位置核对恢复前后 raw K、压缩/递推状态以及实际输入和邻接槽；随后再构造保槽位和游标的最小恢复记录。当前 P01 生产准入守卫保持关闭回绕路径。首版生成器、实际编译的驱动和 SHA-256 已归档，后续驱动将恢复即时快照另存为 `restored-prefix.state`。日志、二进制对照、复现与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-probe-20261216T020056Z-wv1gi1/checkpoint.sha256`）。


### P01 · 隔离回绕 V1 恢复后的输入边界（检查点 266）

直接复用第 265 点的 6,930,276 B 五片快照，在相同配置的干净上下文恢复到位置 319。恢复后、任何模型前向之前立即导出：整份序列状态逐位相同，包括 128 个位置的 raw 元数据、40 层 raw K，以及余下的压缩和递推状态序列化。这个对照排除了归档快照本身的字节丢失；它不包含未序列化的分配游标或其他运行时状态。

通过原生分配器规划 320..383 的两个 32 Token 微批。恢复后 raw 槽 0..63 持有位置 256..319，槽 64..127 持有位置 192..255。两组计划写槽为 128..159 与 160..191，彼此不交、落点为空，底层稀疏回放谓词返回真。临时应用首批元数据，读取真实 I32 掩码：32 个查询各有 128 个唯一且正确的可见位置，两个 Engram 前序 token 均与原归档位置相符。位置 320 的物理遍历顺序是 `[256..319] → [193..255] → [320]`。撤销探针后，恢复态再次逐位相同。标准 P01 入口本轮未改。

下一片采集原地续接的同一元数据与掩码，并比较实际首次写槽及遍历顺序；必要时固定物理布局与游标后再以层 0 路由和末位 logits 验证因果，避免把还未隔离的运行时差异归因于单一因素。驱动、恢复工件、验证脚本及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-restore-only-20261216T020346Z-SZctV1/checkpoint.sha256`）。


### P01 · 原地与 V1 恢复的滑窗分配和遍历对照（检查点 267）

同一五片 CPU 上下文，`swa_full=false`，32 Token 物理微批，实际填充 320 Token 后先探测原地续接，再清空、恢复同一快照并用同一探针。探针拍摄及撤销前后，V1 状态与第 265 点归档的 6,930,276 B 全部逐位一致。

| 项目 | 原地 | V1 恢复 |
|---|---|---|
| raw 槽占用 | 256 | 128 |
| 第 1/2 批实际计划写槽 | 64–95 / 96–127 | 128–159 / 160–191 |
| 每批写槽中原先已有行 | 32 / 32（旧位置 64–127） | 0 / 0 |
| 位置 320 的可见 K 遍历 | 256–320、193–255 | 256–319、193–255、320 |
| 现有底层稀疏回放谓词 | 拒绝 | 通过 |

首批 32 个 I32 查询的逻辑可见集合完全相同，但 **32/32 的遍历顺序均不同**。两批 raw 图宽均为 256，六份 CSA/HCA/LID 计划的可见行、写入位置、递推行索引及形状相同；Engram 前序两个 token 亦完全相同。**原地第二批的 32 个写槽与第一批掩码的可见槽并集无交集**，当前谓词仍因要求旧槽为空而拒绝原地回放。对该形状，可将「第二批覆盖首批可见槽」与「恢复时必须保留原有占用和游标」分为两个独立门槛。实测定位了存盘字节之外的布局差异；下一片以原位元数据/游标及相关张量保留做因果对照，复核是否消除第 265 点路由差异。原始两臂布局、掩码、压缩计划、脚本与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-native-geometry-20261216T020509Z-00uYwO/checkpoint.sha256`）。


### P01 · 保留整环布局的全上下文恢复通过逐位续接（检查点 268）

同一五片 CPU 上下文，物理 256 槽 raw SWA，320 Token 历史。使用现有 `llama_state_get_data` / `llama_state_set_data` 做整上下文快照。该满环案例中，序列化按物理遍历写出全部 256 个槽；恢复压紧到同样的下标。全缓存加载会将游标重设为 0，实际分配器跳过仍存活的槽 0–63，两批重新选中与原地相同的 64–95 / 96–127。两臂满环槽映射、首批 4096 个掩码索引、前序 token 和六份压缩计划完全一致。

原地追加与全快照恢复追加同样的 64 Token：15,360 项有序 Top-6 专家 ID 和权重逐位、129,280 个末位 logits 逐位、续接序列状态逐位；每臂读取 38,594,912,256 B。原地臂另与第 265 点归档的原地输出及状态逐位对账。普通序列恢复在该输入上的差异与保留整环的恢复对照形成反证/正例。

快照为 21,023,602 B（20.05 MiB），约是 V1 序列快照的 3.03 倍，超过此前实验的 16 MiB P01 检查点预算。全缓存作者会压紧有空洞的槽并重设游标，因此该对照的适用范围是此次满环和实际计划相同的形状。下一片将验证有界事务回滚：沿用现有元数据撤销记录，显式保留分配游标和会被覆盖的张量行；先过空洞、占用槽及中止反例，再调整准入。另对首次写后仍可被第二批覆盖的槽做可见性验算。驱动、日志与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-full-restore-20261216T020722Z-bmjVZS/checkpoint.sha256`）。


### P01 · 带空洞的滑窗：有界 raw K 原位撤销（检查点 269）

从第 268 点的五片整上下文快照恢复位置 319。在 256 槽 raw 环中，仅移除已超出可见范围的旧位置 70、105、150、171，留出四个空洞；保持所有 128 个当前历史位置。先跑 64 Token 原生续接作对照，然后回到同一起点，用现有 `save_ubatch_metadata` / `restore_ubatch_metadata` 跟踪两个 32 Token 微批的计划和游标。故障注入覆盖真实计划的 64 个目标槽（其中 62 个旧行、2 个空洞）在全部 40 层的 raw K 字节。按逆序只撤销元数据时，槽映射恢复，但 2480 个旧张量行仍与原件不同；再原位恢复所记旧行，逐行的 2,539,520 B（2.42 MiB）全部一致，重新规划的两批写槽和原布局相同。用 4 MiB 作为原型缓冲上限，实际预留 2,662,400 B（2.54 MiB）。

随后执行相同 64 Token 续接：与对照的 15,360 项 Top‑6 专家 ID 及权重位、129,280 个 logits 与序列状态逐位相同，每臂读取 38,594,912,256 B。这是原位 raw K 覆盖的故障注入，压缩 KV 与递推张量的实际中止写集还需单独保留和核验。首两次驱动断言修正：该树的 `get_v_storage` 返回 K 指针，且模型原始 hparams 的 MLA 位不等于 DSV4 私有 `hparams_raw`；V 分配口径以构造日志及 `dsv4_make_k_only` 为据，逐 K 层校验 F16/1024 B 行形状。下一片针对压缩写集与递推张量做同样的定向覆盖/撤销对照。复现、五片数据与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-raw-undo-20261216T021120Z-PYUPG2/checkpoint.sha256`）。


### P01 · 两微批压缩写集与递推状态的定向撤销（检查点 270）

延用第 269 点的五片 CPU 快照、256 槽带四处过期空洞、两个 32 Token 微批。V4.1 的 ratio=2 与 ratio=1 层均写共用的压缩 K 存储及相应索引缓存，递推的 K 与 score 张量则分属两套状态；本模型的三层比率 2 owner 与一层比率 1 owner 均纳入。通过原生游标分别读取两批计划，验证 ratio=2 目标 160..175、176..191，ratio=1 目标 320..351、352..383。注意非 reserve 路径的 `get_*_plan(ubatch)` 以当前游标取计划；初版探针读了首批两遍，只覆盖 174 行，覆盖核对器已确认拒绝该历史结果。

最终按底层张量和行号去重：压缩 K 160 行／163840 B，索引 K 160 行／40960 B，ratio=2 递推 12 行／24576 B，ratio=1 递推 2 行／4096 B。共 **334 行、233472 B（228 KiB）**。覆盖注入后 334 行全部偏离原值，整上下文序列化也发生变化；原位撤销后整上下文序列化逐位相同。再执行真实 64 Token 追加，15360 项有序 Top-6 ID 和权重、129280 个末位 logits 及序列状态逐位匹配，专家读取量两臂均为 38594912256 B。与第 269 点 raw K 实测负载相加，本形状的两类备份数据合计为 2772992 B（约 2.64 MiB，另计索引与元数据）。

下一步联结 raw、压缩和递推撤销，在真实 P01 调用的已提交中止路径验证资源归还、原位恢复与重放，然后调整可覆盖过期槽的准入。两批驱动、红绿证据及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-comp-undo-20261216T021438Z-TSCTD5/checkpoint.sha256`）。


### P01 · 回绕后真实中止的两处回归基线（检查点 271）

沿用 320 Token 五片整环快照，在 raw 槽移除 4 个过期位置；两臂中止前的整上下文快照 SHA-256 一致。驱动以标准 `llama_decode` 追加 64 Token（32＋32），配置 P01、1536 MiB 专家区与 16 MiB 检查点；当前回绕守卫令调用落回原生图。用 `cb_eval` 分别在第一批层 37 与第二批层 38 已执行时中止。原生在 38／79 次专家调用之后返回中止码 2，回调观察前沿为 351／383，清理后两臂均为 −1；整状态与原件不同。两臂均无 `ssd.context.logits` 发布事件。第二臂回调命中过名为 `result_output` 的张量，所以是否发布以运行时遥测为准。

源码边界：`llama_memory_context_i::submit_precompute()` 丢弃临时元数据撤销；已提交图中止时，原生路径尝试 `seq_rm` 部分尾部撤销，DSV4 拒绝后转整序列清空。回归驱动返回 10 表示真实中止已观测、但未恢复位置 319 或整状态；恢复成功时才在同一上下文重放 64 Token 并逐位核对先前独立对照。两个中止点均归档为后续检查的预期失败。下一步以两个真实计划保存有界写集，并让 P01 持有跨提交撤销记录；第二批能否提前执行仍单独依据首批可见槽和压缩依赖判定。双中止日志、驱动与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-live-cancel-20261216T021747Z-Dp43r3/checkpoint.sha256`）。


### P01 · 跨两次提交保留元数据撤销所有权（检查点 272）

在 DSV4.1 raw 上下文提供独立撤销句柄，接管 `apply_precompute()` 已保存的 base 与 SWA 记录。普通 `submit_precompute()` 仍会丢弃其自身记录；双微批事务可以持有独立句柄到整窗结束，失败时逆序恢复。恢复校验句柄归属并消费句柄，禁止二次应用。沿用原生 `restore_ubatch_metadata()` 恢复物理位置、过期清理所涉元数据、分配游标与状态标志，未增加重复快照。

五片快照恢复至位置 319 后制造四处过期空洞，分别直接调用一批和两批的真实元数据 apply/submit API，确认通用取消在提交后拒绝。独立句柄逆序撤销后，原物理槽、相同计划写槽和整上下文状态逐位，前沿恢复至 319，并拒绝重复消费。随后同上下文真实续接 64 Token，和第 269 点独立对照的 15360 项 Top‑6 及权重、完整 logits、序列状态逐位。这个验证针对元数据提交；下一片将它与张量行撤销合并进 P01 前向的真实中止路径。定向 CTest 6/6、红测缺接口、三文件累计补丁正反向 dry-run 均留档（补丁基准 `p01-dual-entry`）。补丁、五片数据与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-metadata-lease-20261216T021957Z-ERftrT/checkpoint.sha256`）。


### P01 · 回绕后真实成对前向的有界原位恢复（检查点 273）

`INFERSSD_P01_TAIL_PAIR_UNDO=1` 实验路径在已有历史上启用按行撤销，沿用 `INFERSSD_P01_TAIL_PAIR_STATE_MIB` 预算。两批计划写槽仍须互不相交；占用槽只允许单序列自己的位置，且须从首批最早查询的滑窗中退出。成对执行继续要求原生 I32 稀疏视图与压缩依赖检查。每批在 apply 前按真实计划保留 raw K（仅已有值）、压缩与索引 K、递推 K/score 行，在提交后持有该批原生 base/SWA 元数据撤销。失败等计算同步、释放专家缓冲，再按相反批序回补；有效性检查包含布局世代及恢复位置。

将第 271 点两个真实中止案例转绿。256 槽环、四个过期槽空洞、320 Token 历史、物理 32+32。在 38/78 次专家调用后分别于两处中止，返回码 2、前沿 351/383→319、无中止臂 logits 发布。回滚前后整上下文字节逐位一致，报告保留 1,466,368／2,932,736 B（张量数据与行描述符，元数据另计）。两臂均在同一上下文重新提交 64 Token，真实命中成对调度并完成双层专家复用；与第 269 点独立基线的 15,360 项 Top‑6 ID 与权重、完整末位 logits、续接状态逐位。定向 CTest 6/6，六文件累计补丁可正反向 dry-run。复现：`INFERSSD_P01_TAIL_PAIR_UNDO=1 P01_WRAP_CUT=prefix bash run-p01-wrap-live-cancel.sh`，再将 `prefix` 改为 `tail`。

下一步用相同预算的短多窗工作负载比较净耗时与专家读量，加入预算拒绝用例，再扩展至 2K/4K/8K 消融。两处中止、补丁及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-live-cancel-20261216T022255Z-FqVqQe/checkpoint.sha256`）。


### P01 · 两档真实撤销预算的拒绝与续接（检查点 274）

使用与第 273 点相同的五片 CPU、320 Token 存量历史、带四处空洞的 256 槽环及 32＋32 的续接。`STATE_MIB=1` 小于第一批约 1.40 MiB 的需求，成对路径在提交前退出，原生执行完整 64 Token；路由顺序为原生，读取 38,594,912,256 B，未发生失败专家调用。`STATE_MIB=2` 可容纳第一批、无法容纳两批，在第一批提交后拒绝第二批，返回 −3，清理后恢复位置 319，整上下文字节与原件逐位相同。失败尝试执行了 38 次专家调用、读取 17,684,819,968 B，无 logits 发布，所有读均排空。

随后在同一上下文将上限调至 16 MiB 并立即重试，实际成对执行，两层均复用专家，读量 37,498,941,440 B，较原生少 1,095,970,816 B（2.84%）。两个预算臂的最终路由 15360 项、末位全词表 logits 及续接状态均逐位匹配第 269 点独立基线。2 MiB 情形的浪费提示需要把两批写集的容量判定提前：在首次提交之前检查整个窗口的预算，安全利用不相交 raw 写槽，并可对重复递推行做联合去重。下一片将用多窗固定任务 A/B 测得净收益，再据实判断预算预检的优先级。两档预算、复现及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-budget-20261216T022449Z-Hmqmo4/checkpoint.sha256`）。


### P01 · 320 Token 已有历史上的连续三个回绕窗口（检查点 275）

同一五片 CPU、8 线程、256 个物理 raw 槽、相同前缀与四处过期空洞。两臂均用 16 MiB 撤销上限及相同组宽，原生关闭 P01，候选启用 1536 MiB 按需专家缓冲。按原生→候选顺序各运行一次，连续三个公共 API 追加窗口（位置 320、384、448，每窗 32＋32）并追加一个固定 Decode token（位置 512）。

| 窗口起点 | 原生 / P01 wall s | 原生 / P01 专家读取 GB | 复用专家 |
|---:|---:|---:|---:|
| 320 | 15.068 / 15.106 | 38.595 / 37.499 | 129 |
| 384 | 15.875 / 16.002 | 41.213 / 40.233 | 115 |
| 448 | 15.229 / 15.397 | 39.088 / 37.851 | 145 |

三窗实际成对提交，共少读 3,312,091,136 B（2.786%）；累计 Prefill 46.172→46.505 s（+0.721%，4.158→4.129 tok/s）。候选撤销准备合计仅 2.146 ms。此次串行 A/B 观察到减读但耗时略增，末两层复用在该宽度下带来的时间收益尚不明确。全部 46080 项有序 Top‑6 ID 和权重、三窗及续接 logits、各窗状态和固定 Decode 的专家读取均匹配。下一片提高微批宽度或扩大复用覆盖，继续以同输入同形状实测，选出值得放大至 2K/4K/8K 的候选。逐窗工件和校验（本地记录 `benchmarks/wsl-baseline/p01-wrap-multiwindow-20261216T022653Z-ig8lZT/checkpoint.sha256`）。


### P01 · 64＋64 宽窗口的连续两窗消融（检查点 276）

沿用第 275 点的五片 CPU、8 线程、320 Token 历史、256 槽滑窗与四个过期空洞。两臂固定 16 MiB 撤销预算与物理宽度 64，先原生、后 P01 按需保留上限 1536 MiB，分别追加两窗 128 Token 和位置 576 的固定 Decode。

| 窗口起点 | 原生 / P01 wall s | 原生 / P01 专家读 GB | 复用专家 |
|---:|---:|---:|---:|
| 320 | 22.418 / 22.639 | 51.083 / 49.838 | 147 |
| 448 | 22.293 / 22.191 | 48.744 / 47.428 | 156 |

两窗均实际执行双层复用。总读量少 2,561,773,568 B（2.566%），累计 44.711→44.830 s（+0.266%，5.726→5.710 tok/s）；撤销准备合计 2.281 ms。61,440 项有序 Top-6 与权重、两窗及随后 Decode 的三行词表 logits 与状态逐位。两种微批宽度的观测均把 P01 端到端收益约束在近持平区间。下一步以物理 64 作为已验证入口，推进更长样本并扩大专家复用覆盖的消融；优先实际验证 2K 后再推至 4K/8K。两窗工件及 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-width64-20261216T022937Z-Z0tbnH/checkpoint.sha256`）。


### P01 · 五片候选连续推进到 2,048 Token（检查点 277）

沿用五片 CPU、8 线程、物理微批 64、256 个 raw 槽、16 MiB 撤销上限、1536 MiB 按需专家保留区。本次以同一 320 Token 前缀起步，实填 1,728 Token：位置 320 的 64 Token 单批，随后位置 384–1920 的 13 个 128 Token 窗口。候选 13 窗均实际成对提交，位置 2048 的固定 Decode 成功。全部 1080 个 Prefill 逐层调用与 40 个 Decode 逐层调用 I/O 已排空；收集有序 Top‑6 项 414720，15 行全词表 logits 有限，状态工件已存。

续填耗时 300.887 s（5.743 tok/s），读 609.847 GB，成对缓存记录复用 15.989 GB。这里计量的是候选单臂，后续以同脚本 `bash run-p01-wrap-2k.sh 0` 固定原生同形状对照，核验逐位结果与净吞吐。候选遥测再按各层专家 ID 交集与第二批平均对齐字节重放：末 2/4/8/20 层及全 40 层的理想复用读量分别约 15.99/27.51/57.78/133.10/241.66 GB。估算固定已观测路由，假设调度依赖与容量均可满足；扩层顺序优先审查末 4 和 8 层的依赖。 逐窗记录、层覆盖估算与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-2k-20261216T023122Z-2SOisQ/checkpoint.sha256`）。


### P01 · 2K 原生与成对复用完整消融（检查点 278）

固定五片 CPU、8 线程、物理宽度 64、320 Token 同一快照，实际续填 1728 Token 至 2048，再强制 Decode 一步。候选→原生各运行一次，13 个双批窗口全部按预期调度。414720 项有序 Top‑6 专家 ID 及权重位、14 个 Prefill 末位 logits 和 1 个 Decode logits、对应序列状态均逐位一致；逐层少读与复用字节/请求数对账一致。

原生→P01：专家读取 625.836→609.847 GB（−15.989 GB，−2.555%），累计 Prefill 298.278→300.887 s（+2.609 s，+0.875%；5.793→5.743 tok/s）。13 个成对窗口中 1 个耗时缩短，时差中位约 +209 ms。第 38–39 层专家等待计数合计 5.656→2.992 s，专家计算约 6.91 s 持平，但两层调用壁钟累计 12.594→13.754 s。候选撤销准备总计 16.58 ms，图预留 395.08 ms；分项计时边界嵌套，不能按等待降幅直接推导端到端时间。

现有末双层实现保留为正确性基线。扩层从层 36 开始的源码边界已定位：`deepseek41.cpp` 的阶段入口目前固定最后一层，`shared_index` 只在倒数第二层提供；若成对覆盖末四层，层 36 的每批实际索引输出须原样交接到 37–39，各层维持 A/B 的原始依赖与物理写入顺序。2K 轨迹估计末四层能复用 27.51 GB，作为扩层实验选择依据。 双臂数据、分项、逐位验证和 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-2k-20261216T023700Z-c7Yykh/checkpoint.sha256`）。


### P01 · 在层 36 切口提前导出共享稀疏索引（检查点 279）

真实 1214 的层 36 生成供后续层消费的共享索引。旧导出只在倒数第二层命中；先以标准五片托管测试运行层 36 切口，构图在缺少共享掩码的指定断言失败。现允许在最后一层之前、索引源已计算的切口导出。同一五片、8 CPU 线程、17 Token 输入，实际执行层 36 和层 38 两个切口的前缀计算。9/8 行两个微批导出的 I32 掩码分别 3456/3072 项，合计 26112 B；索引源 36、形状、raw 宽度、计数和每一个字节完全一致；定向 CTest 6/6、累计补丁正反向 dry-run 均验证。下一步在保持每批冻结视图的前提下，接入层 37 的注意力/路由输入以及下游状态交接。红绿、补丁与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-index-cut-20261216T024425Z-Tgdguz/checkpoint.sha256`）。


### P01 · 层 37 独立图的注意力及路由交接（检查点 280）

为中间层增加单层导出构造入口：接收上一层的 FFN 输出、混合流和共享索引，执行本层的注意力及完整 Top‑6 路由，导出本层专家执行所需字段。现有末层入口沿用原先形式。红测为缺少对应构造器。

真实五片、8 线程、17 Token、两批 9＋8。对照直接运行至层 37 的路由切口；候选真实执行层 36 前缀、独立 FFN，再传入层 37 独立图。两个微批的七种字段（激活、残差、混合参数、102 项专家 ID 及权重）及 6528 个 I32 共享索引全部逐位，822420 B 序列状态也逐位。CPU 构建与定向 CTest 6/6，三文件累计补丁正反向 dry-run。下一步让两批交错复用层 36–39 的专家，保留每批冻结的视图、共享索引与出错恢复。五片双臂、补丁与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-index-chain-20261216T024630Z-APJObB/checkpoint.sha256`）。


### P01 · 末四层实际成对复用的回绕两窗（检查点 281）

显式开启 `INFERSSD_P01_TAIL_PAIR_LAYERS=4`，沿用双层预算、撤销路径、原生每批注意力和完整 Top‑6 计算。层 36 的共享索引在各批元数据失效前转入后续层的独立图；从 36 到 39，各层内仍依次推进 A、B，复用并释放每层专家缓冲。对共享索引源与接收层依赖增加准入；未设置时选择两层。用第 276 点的原生臂和同一份 320 Token 历史，物理 64＋64，256 槽环，实际追加两窗（320/448）和一个固定 Decode。

两窗均确认四层成对提交，专家复用 275/269 项，相对归档的原生读量从 99.827 降至 95.419 GB（−4.408 GB、−4.416%），与第 277 点的复用估算方向一致。61,440 项有序 Top‑6 ID 及权重、两窗和 Decode 的全词表 logits 及状态逐位。对照累计耗时为 44.711→46.141 s（+3.198%），两臂来自不同轮次；后续以交错对照分离段间构图、复制和计算开销。旧双层日志无法通过四层拓扑回归，候选五片转绿，定向 CTest 6/6。下一步先压缩段间预留与搬运，再验证四层真实中止和 4K/8K。 复现、补丁、两窗数据与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-width64-20261216T025021Z-FzxSEP/checkpoint.sha256`）。


### P01 · 末四层真实计算中止与原位重放（检查点 282）

重用五片 CPU、320 Token 历史、物理 256 槽和四个过期空洞，以 32＋32 执行 64 Token。末四层路径分别在首批层 35 完成后和第二批层 37 完成后注入中止，已执行 36／76 次专家调用，前沿分别为 351／383。均返回中止码 2，没有发布 logits，回到位置 319，整上下文状态逐位；撤销记录分别预留 1,466,368／2,932,736 B。所有已提交专家 I/O 排空。

两臂随后均在同一上下文重放完整的末四层成对调度；与第 269 点独立原生对照，15360 项有序 Top‑6 专家 ID 与权重、129280 个末位 logits 及续接状态逐位。四层各实际命中专家复用，每次完整重放读 36,648,476,672 B，比原生少 1,946,435,584 B。该回归现在单命令可复现两类中止。下一步采集四层与双层的跨图搬运和工作区准备计时，定位减少端到端开销的下一改动。驱动、双臂日志与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-four-cancel-20261216T025213Z-WpsqUF/checkpoint.sha256`）。


### P01 · 末两层/末四层同固件 ABBA 分项对照（检查点 283）

五片 CPU、320 Token 同一快照、回绕 256 槽、物理宽度 32、续填 64 Token 并强制 Decode 一步。固定预算，按 2→4→4→2 层顺序运行。新增仅在 profiling 模式输出的 `prefill_tail_pair_work`，将执行时间拆为前缀、含专家的分段、纯注意力分段，并单计显式跨图复制。红测确认旧日志缺少新计量，最终四臂的 15360 项 Top‑6、Prefill 和 Decode 两行 logits、各阶段序列状态逐位；定向 CTest 6/6。

| 指标，每臂均值 | 末两层 | 末四层 |
|---|---:|---:|
| 端到端 Prefill | 15.190 s | 15.072 s |
| 专家读取 | 37.499 GB | 36.648 GB |
| 显式跨图复制 | 20 次，11.971 MB，0.492 ms | 60 次，35.912 MB，1.639 ms |
| 构图＋图预留 | 26.822 ms | 43.894 ms |
| 前缀/专家图/独立注意力图 | 14.153/1.001/0 s | 13.461/1.443/0.114 s |

四层每臂少读 850,464,768 B；同一 ABBA 对照内两对时间差分别为 +59 ms、−296 ms，平均 −118 ms，收益方向需更多样本确认。复制和图准备的合计增量 18.22 ms，量级不足以解释第 281 点跨轮次的 1.43 s 差异。下一步优先随原生配置测更宽窗口的读盘与计算占比，再扩 4K/8K；单纯消除显式复制的收益按实测量级归档。四臂数据、计时补丁和 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-depth-profile-20261216T025447Z-5eLCqp/checkpoint.sha256`）。



### P01 · 五片 128＋128 成对准入反例（检查点 284）

同一 CPU 构建、8 线程、五片实权重，从归档整状态恢复 320 Token 历史后追加 256 Token（原生 128＋128）并强制一步 Decode。两臂均使用 `swa_full=true` 的 2048 物理槽、模型原有的 128 注意力窗口；候选启用末四层、1,536 MiB 成对专家预算与 16 MiB 撤销上限。两个进程退出码均为 0。严格候选验收按预期捕获拓扑不符：两臂均为原生执行。独立回退校验确认每臂 61,440 项有序 Top‑6 ID 和权重、两行全词表 logits 和各阶段序列状态逐位；Prefill 专家读取均为 62,124,548,096 B，后续 Decode 均为 1,803,366,400 B，I/O 排空。两轮窗口耗时 36.490／36.926 s，只作为该形状回退对照。

使用同一快照的无前向预检，直接枚举内存规划的原生写槽，前后序列状态逐位。两批各 128 个不同槽且写槽集合互斥；但第二批原生规划会重用位置 193–255 的 63 个前缀槽。原生规划先模拟提交首批，再按更新后的前沿选择第二批槽位（`llama-kv-cache.cpp::find_slot`），自然接受此时已过期的旧行；P01 延后首批末层注意力，首批早期查询仍可能引用这些旧行，所以准入守卫正确拒绝。2048 物理槽有空闲并不意味着分配器优先使用空槽。压缩侧独立通过：首批可见上界 448、padding 512、第二批写槽为 448–575。在真实执行上下文中压缩计划访问器依赖游标；采集必须先 `next()`，否则会把首批写槽误作第二批。

优先做可准入的同形状试验：先用独立的全尺寸物理布局制作或恢复 320 Token 前缀，预检原生两批槽位是否避开首批可见集合，并以相同布局跑原生/四层对照。现有快照继续作为反例；通用设计可在规划阶段预留不覆盖保护集合的槽位，或为晚执行的首批保留实际引用的 raw K 行（63 行、末四层 F16 数据下限 258,048 B，不含元数据与改图成本）。先验证完整 Top‑6、路由、logits、状态与中止恢复，再进入 4K/8K。这轮未改推理引擎源码。对照、槽位预检及 52 项 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-wrap-width128-20261216T025743Z-2A6vLx/checkpoint.sha256`）。


### P01 · 原生全尺寸前缀下 128＋128 末四层首次通过（检查点 285）

同一 CPU 构建、8 线程、五片 UD-IQ1_S，`n_ctx=2048`、`swa_full=true`。先以原生 Prefill 实算 320 Token（44.278 s），保存序列状态。恢复后再序列化与源快照逐位，两臂及无前向预检状态相同。原生规划为两批分配 128–255、256–383，均为空槽，raw、压缩侧及总准入均通过。与第 284 点的旧整状态快照相比，这是不同的同模型前缀布局；该反例仍有效。本轮只增加实验驱动，未改引擎源码。

| 窗口 320–575，随后强制位置 576 | 原生 | 末四层 P01 |
|---|---:|---:|
| 256 Token Prefill | 37.274 s | 37.424 s |
| Prefill 吞吐 | 6.868 tok/s | 6.841 tok/s |
| 专家读取 | 62.316 GB | 59.560 GB |
| 专家读取请求 | 24,717 | 23,691 |
| 累计专家 I/O 等待 | 6.772 s | 6.429 s |

实测候选仅在第二批第 36–39 层复用 80／81／89／92 个专家，少读 2,755,923,968 B（4.422%）、少发 1,026 个请求；每项均按层与原生实际读取差对账，全部 I/O 排空。61,440 项有序 Top‑6 ID 和权重、Prefill 与 Decode 各一行完整 logits、各阶段状态逐位；Decode 专家读取相同（1,803,448,320 B）。候选构图与预留共 139.559 ms，显式跨图复制 60 次、143.647 MB、9.342 ms；累计专家等待降低 343.174 ms，墙钟增加 149.756 ms（+0.402%）。等待计数与墙钟范围不同，单对时间只反映该顺序下的局部观测。阶段判断：优先测重复窗口是否持续准入、是否值得增加实际复用覆盖；对当前四层单窗不宣称净提速。

首次驱动编译因 `-llama` 拼写未找到库，改为 `-lllama` 后全流程通过。最低 `MemAvailable` 23.140 GiB。64 个工件 SHA‑256 验证，构建目录无临时 GGUF。驱动、预检、双臂与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-width128-fresh-20261216T030306Z-wpGsXJ/checkpoint.sha256`）。


### P01 · 128＋128 连续两窗保持准入（检查点 286）

沿用第 285 点的 320 Token 序列快照、全尺寸 2048 槽、同一 CPU 构建与 8 线程。交换运行顺序（末四层→原生），每臂连续续填两窗共 512 Token，再用位置 832 的固定 Token 做一步 Decode。两窗分别在 320、576 开始，无前向预检与正常执行在同一进程完成；两臂写槽布局逐项相同，每个微批各得 128 空槽，首窗槽 128–383，次窗 384–639。raw 与压缩侧均准入，两窗都按预期提交末四层成对执行。

| 512 Token 的两窗对照 | 原生 | 末四层 P01 |
|---|---:|---:|
| 窗 320 耗时 | 37.047 s | 36.991 s |
| 窗 576 耗时 | 35.902 s | 36.158 s |
| 两窗合计 | 72.949 s | 73.149 s |
| 专家读取合计 | 116.486 GB | 111.322 GB |
| 两窗吞吐 | 7.019 tok/s | 6.999 tok/s |

共复用 640 个专家、少读 5,164,433,408 B（4.434%）、少发 1,920 次请求，累计 I/O 等待少 0.409 s，两窗总墙钟增加 0.200 s（0.273%）。122,880 项有序 Top‑6 ID 与权重、三行全词表 logits 和各阶段状态逐位；每臂 Decode 专家读取 1,803,333,632 B。最低 `MemAvailable` 23.093 GiB，连续两窗严格校验通过，验证器会拒绝单窗归档。43 个工件 SHA‑256 核验，构建目录无临时 GGUF。

后续选型：目前 128＋128 的 CPU 四层候选适合做精确性参考。按两窗原生吞吐线性估算，4K/8K 的后续输入每臂约 9／19 分钟，实际可能随上下文继续变慢。扩到 4K 前，优先检查更长位置及物理边界的准入覆盖，或选择能扩大复用层数、叠加有独立收益的 Prefill 路径的候选，再投资实机长跑。两窗日志、预检与 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-width128-two-window-20261216T030619Z-koKjqn/checkpoint.sha256`）。


### P01 · 长文 U128 的复用深度与保留区联合重放（检查点 287）

从现有 64K 完成臂与原版 128K 归档中各取窗口 `[46720,55680)`（8,960 Token）和 `[55680,61824)`（6,144 Token），共 236 个真实 U128 微批、9,440 个逐层放置事件。根据五片 GGUF 的三角色偏移和 4 KiB 对齐逐事件还原读取量，保持原路由、VRAM 命中标签、微批次序和完整 Top‑6。对每对微批模拟当前 `pair_fits`：依原首批冷专家顺序，有空间就保留；仅计入第二批冷专家重叠部分。另输出理想无上限复用量及包含不可拆分项松弛的事后字节上界。先用检查点 286 的两个 CPU 实测窗口校准：8 项逐层复用字节全部精确相同，总计 5,164,433,408 B。

| 末端覆盖层数 | 512 MiB 重放少读 | 1,536 MiB 重放少读 | 首批冷载荷峰值 |
|---|---:|---:|---:|
| 4 | 3.69%–3.71% | 4.72%–4.75% | 0.936 GiB |
| 8 | 7.28%–7.31% | 9.30%–9.44% | 0.953 GiB |
| 12 | 10.80%–10.87% | 14.38%–14.50% | 1.098 GiB |
| 20 | 17.11%–17.35% | 22.11%–22.28% | 1.098 GiB |
| 40 | 34.25%–34.69% | 41.34%–41.66% | 1.098 GiB |

1,536 MiB 保留区在这四个片段已经达到所有档位的无上限字节收益；1,024 MiB 下末八层也没有触顶。表中的容量只计首批冷专家缓冲，独立图、KV、快照、读环及运行时内存另计。末八层相较四层额外少读约 4.58–4.70 个百分点。若对每个第二批按复用字节比例分摊该层实测 I/O 等待，八层额外可减少的等待代理量约 1.08–1.14 ms/输入 Token（由片段计时归一化），适合用于定短周期消融门槛；它取决于原计时与字节是否成比例，无法替代端到端墙钟。

源码首选扩到第 32 层。模型的索引源为 32 与 36，压缩 KV 最近来源仍为 20。`prefill-tail-pair.inc` 的单一索引源守卫、`deepseek41.cpp` 的输入前置断言及跨图 `exported.shared_index` 传递均需适配 35→36 的新索引来源。计划先验证 36 独立图不接收旧索引、从原隐状态重算新索引并导出供 37–39 各自微批消费；优先在 4K/8K 下验收，其中仍须检查实际 `n_comp`。长上下文中 `n_comp > 16384` 时 `build_indexer_mask` 会读取源层 20 的 per-query candidate block，跨图需额外带入，不能假定当前四层或新增八层的长文执行等价。先用短五片对照验证源切换的逐位数据、实际调度和尾窗净收益，再用同形状推进 4K/8K；保持更深覆盖为离线参考。

逐档 JSON 与 13 项 SHA-256（本地记录 `benchmarks/wsl-baseline/p01-depth-budget-20261216T031007Z-EAgoZI/checkpoint.sha256`）。`replay-p01-depth-budget.py` 的参数为研究根、检查点 286 目录，以及四个 `--run 目录 请求长度 开始 结束`；目录与范围见结果 JSON。


### P01 · 第 32 层索引导出与第 36 层切换（检查点 288）

构图切口现按下一层的实际索引来源选择导出张量：源已生成时导出；若下一层是新源，由下一层图重算。五片 CPU 固定 17 Token，物理 9＋8。第 32 层导出在旧构图进入预期断言（退出 134）；改动后，两微批共导出 6,528 项 I32 索引。第 35 层 FFN 与第 36 层注意力分别执行，35→36 的索引输入为空；第 36 层重算索引后，与直接运行到第 36 层的 6,528 项索引、七种交接字段（含 102 项有序 Top‑6 ID 和权重）以及 822,420 B 序列状态逐位。既有直达第 37 层与 36→37 分图对照同样逐位。五臂通过，定向 CTest 6/6；增量补丁正反向校验通过。

独立审查确认当前末两层及末四层的索引来源保持一致。接入末八层时，先验证第 33 层真实消费源 32，再逐微批绑定 `32 → 空 → 36` 的索引交接，并覆盖有历史状态的连续运行。候选块激活形状仍需把第 20 层提供的候选数据单独接入。可复用的导出对象还需明确为每次构建新建，或显式清理可选字段。红绿日志、补丁和 SHA‑256（本地记录 `benchmarks/wsl-baseline/p01-index-switch-green-20261216T031227Z-jNKoOZ/checkpoint.sha256`）。


### P01 · 五片末八层实际成对，首个 128＋128 同构消融（检查点 289）

显式 `INFERSSD_P01_TAIL_PAIR_LAYERS=8`，320 Token 同一快照，CPU 8 线程，1,536 MiB 专家保留、16 MiB 撤销。限定 40 层目标结构、相同压缩历史源及比例、CSA 容量不超过 16,384 行；保留现有槽位与撤销准入。阶段图在实际生产结束后把索引交给本微批下一层；第 32 层索引服务 33–35，第 36 层不读旧选择并生成 37–39 所需索引。红测旧执行器的八层拓扑验收失败；绿测按原生→八层→四层的顺序串行，每臂续填 256 Token 再真实执行固定 Decode。

| 固定窗口 | 原生 | 末四层 | 末八层 |
|---|---:|---:|---:|
| Prefill 墙钟 | 37.006 s | 41.297 s | 37.159 s |
| 专家读取 | 62.316 GB | 59.560 GB | 56.535 GB |
| 专家读取请求 | 24,717 | 23,691 | 22,656 |
| 逐层 I/O 等待合计 | 6.704 s | 9.839 s | 5.925 s |

八层候选第二批在 32–39 全部复用，共 687 项；少读 5,781,082,112 B（9.28%），比四层再少 3,025,158,144 B。三臂 61,440 项完整有序 Top‑6 ID 和权重、两行全词表 logits、各阶段状态逐位；末四层共享范围的复用量逐层相同，三臂 Decode 均读 1,803,448,320 B，I/O 全部排空。八层端到端比原生多 153 ms（约 0.41%）；四层这轮的累计专家等待比原生多 3.135 s，不把单次八层对四层的耗时差当作可重复的净收益。八层构图及预留约 306 ms，138 次显式复制共 334.520 MB、21.820 ms；专家算子累计计算与原生相差约 −4.6 ms。最低 `MemAvailable` 22.110 GiB。CTest 6/6、增量补丁正反向核验、53 项清单通过。

下一步：用固定窄窗验证八层在第二批预留拒绝与已提交计算中止时的原位恢复，再以连续宽窗和交错顺序排除 I/O 波动，优先选择能与其他已验证 Prefill 路径联合、带来持续净收益的 4K/8K 候选。红绿对照、补丁及校验（本地记录 `benchmarks/wsl-baseline/p01-tail8-green-20261216T031553Z-5WRwJj/checkpoint.sha256`）。


### P01 · 末八层的第二批预算拒绝与中止恢复（检查点 290）

五片 CPU、8 线程、320 Token 同一整状态、带四处过期空洞的 256 槽 raw 环，32＋32 Token，1,536 MiB 专家保留。恢复验证使用同一上下文，不重新加载快照。对照为第 269 点独立原生续接。

| 注入点 | 返回码 | 失败尝试的专家调用／读取 | 撤销记录 |
|---|---:|---:|---:|
| 2 MiB 撤销上限，第一批前缀提交后拒绝第二批 | −3 | 32 次／14.130 GB | 1,466,368 B |
| 第二批第 37 层完成后主动中止 | 2 | 76 次／33.359 GB | 2,932,736 B |

两臂全部已提交读取均完成，失败尝试均未发布 logits；逻辑前沿恢复到 319，20,859,666 B 全上下文状态与各自失败前逐位。预算臂将撤销上限升到 16 MiB，中止臂解除回调后在同上下文重试；两臂实际提交 32–39 八层并复用专家。成功重试各读 34,823,364,608 B，逐层合计复用 3,771,547,648 B；15,360 项有序 Top‑6、完整末位 logits 与序列状态对独立原生逐位。最低 `MemAvailable` 23.168 GiB，45 项归档校验通过，本轮只添加实验驱动与校验。

第二批预算问题可在首次前向前预检，因此 14.130 GB 是本反例中可避免的失败路径读取量；生产预检需按原生规划验证两批写槽、已占用行和状态张量，以实际申请量对账。以固定预算的交错宽窗对照作为下一性能门槛。预算／中止日志、校验器与 SHA‑256（本地记录 `benchmarks/wsl-baseline/p01-tail8-recovery-20261216T031919Z-z8Sk0l/checkpoint.sha256`）。


### P01 · 末八层 128＋128 连续双窗 ABBA 对照（检查点 291）

固定五片 CPU、8 线程、320 Token 同一快照、2,048 物理槽、完整 Top‑6、1,536 MiB 专家保留、16 MiB 撤销上限。依次原生→候选→候选→原生，每臂连续续填 512 Token（窗 320、576）及一步固定 Decode。四臂逐窗槽位相同，成对臂两窗均提交第 32–39 层。每臂 122,880 项有序 Top‑6、三行全词表 logits 与续接状态逐位，逐层复用字节及 I/O 请求对账通过，最低 `MemAvailable` 22.113 GiB。

| 每臂两窗 | A1 | B1 | B2 | A2 | 原生／末八层均值 |
|---|---:|---:|---:|---:|---:|
| Prefill 墙钟 (s) | 72.718 | 73.402 | 75.370 | 73.591 | 73.154／74.386 |
| 专家读取 (GB) | 116.486 | 105.588 | 105.588 | 116.486 | 116.486／105.588 |
| 逐层 I/O 等待合计 (s) | 11.605 | 10.046 | 9.984 | 11.376 | 11.491／10.015 |

两对差分别为 +0.684、+1.778 s，平均墙钟 +1.231 s（+1.683%，6.999→6.883 tok/s）。读量稳定少 10,897,641,472 B（9.355%），两窗累计等待平均少 1.475 s，但专家执行累计墙钟未缩短：51.488→51.592 s；专家算子累计 compute 39.897→40.756 s。端到端墙钟减去逐层专家调用累计墙钟的差值增加约 1.127 s；它包含独立图、注意力及其他运行时工作，只用于定位。候选两窗 build+reserve 为 466/657 ms、显式复制 42/93 ms，图准备比复制更值得优先降低。底层 `cpu-sink.cpp` 的 Prefill 来源选择顺序为 VRAM→RAM 只读租约→成对保留→SSD；后续测试与 RAM 叠加时需要区分缓存来源，避免重复计入读量收益。

选型：保留八层作为精确复用对照，下一实验优先缩减每窗重复图预留或加入已有独立收益的 Prefill 路径，再复测 4K／8K；当前配置的线性时间估算为每臂约 9／19 分钟。沿用 320 Token 前缀时，两档分别是 14／30 个 256 Token 窗加一个 128＋64 的尾窗，尾窗必须单独验证。79 项 SHA-256 核验。交错双窗日志与逐层证据（本地记录 `benchmarks/wsl-baseline/p01-tail8-abba-20261216T032057Z-TrBYxC/checkpoint.sha256`）。


### P01 · 五片 128＋64 不等宽尾窗（检查点 292）

同一 CPU 构建、8 线程、五片 UD-IQ1_S、原生 320 Token 快照、2,048 物理槽，从位置 320、448 续填 128＋64，再强制一次位置 512 的 Decode。预算沿用 1,536 MiB 专家保留与 16 MiB 撤销；预检、末八层、原生串行运行。预检两批共写入 192 个互不重叠空槽，压缩历史中第二批写槽为 448–511，避开可见上界 448 以内的受保护槽；预检前后和两臂恢复状态逐位一致。

末八层实际提交 `rows=192 first=128 second=64 outputs=1 reuse_layers=8`，第二批在第 32–39 层复用 598 项。原生→候选专家读取 56,241,074,176→51,202,314,240 B（少 5.039 GB、8.959%），读取请求 22,296→20,502；逐层 I/O 等待 6.812→5.961 s，单对墙钟 29.711→29.383 s（−0.328 s、−1.104%）。两臂 46,080 项有序 Top‑6、两行全词表 logits、各阶段序列状态逐位，I/O 排空，Decode 专家读取均为 1,803,345,920 B。候选构图加工作区预留 223.661 ms，138 次显式复制共 250.890 MB、17.739 ms。最低 `MemAvailable` 22.375 GiB；48 项校验通过。

本次为 4K/8K 尾窗形状门槛，实际前沿只到 512；更长历史的索引宽度、分配地址和墙钟需要另验。将该形状纳入后续减少工作区预留开销的回归，避免按整窗模板错误复用不等宽图。尾窗对照、预检和 SHA‑256（本地记录 `benchmarks/wsl-baseline/p01-tail8-uneven-20261216T032711Z-uzDYVe/checkpoint.sha256`）。


### P01 · 分解图预留与同时存活缓冲（检查点 293）

仅在已有 `INFERSSD_P01_TAIL_PAIR_PROFILE=1` 下采集调度器创建、`reserve_compute_graph` 预留和 `ggml_backend_sched_alloc_prepared` 最终绑定的独立计时。分别累加两批 30 个图的后端缓冲大小；计算同时存活量时，第一批前缀图在第二批开始前扣除，其他阶段图保留至窗结束。红测旧归档缺新增计量。绿测固定五片 CPU、8 线程、同一 320 Token 快照与 128＋64 尾窗；与检查点 292 冻结原生逐项对账，46,080 项有序 Top‑6、两行 logits、状态逐位，实际复用读取仍少 5,038,759,936 B。定向 CTest 6/6。

| 该次 192 Token 尾窗 | 测量 |
|---|---:|
| 调度器创建 | 30 个，14.624 ms（包含于 25.345 ms 构图） |
| 预算检查及工作区预留 `reserve_compute_graph` | 194.699 ms |
| 预留后的实际图绑定 | 0.816 ms |
| 逐图缓冲和／同时存活峰值 | 906.374／835.808 MB |
| 最大前缀图缓冲 | 70.566 MB |

`reserve_compute_graph` 占预留段的 99.58%，包含放置、尺寸探测、预算、后端分配及预触页；目前还需分开计量这些内部步骤。缓冲量是调度器报告的后端图缓冲，此外还有状态、专家缓冲与元数据。下一步优先验证有界的工作区复用，复用后仍逐图检查放置和预算；另用阶段生命周期测算逐层共享缓冲可以降低多少峰值。最终绑定只有 0.816 ms，排在后面。 分项、五片逐位对照和增量补丁（本地记录 `benchmarks/wsl-baseline/p01-reservation-profile-20261216T032958Z-vMUxAS/source-evidence.sha256`）。


### P01 · 图预留内部三段计时（检查点 294）

在末八层实验调用中显式传入可选计量对象。保持原有预算门槛：`ggml_backend_sched_prepare_graph` 负责图放置与尺寸探测，其后到分配前包含主机预算及专家工作区请求，`ggml_backend_sched_reserve_prepared` 负责后端缓冲分配、预触页与后端 scratch。旧归档缺新增计量的红测已复现。绿测使用同一五片 CPU、8 线程、320 Token 快照、128＋64 窗和冻结原生对照；46,080 项有序 Top‑6、两行 logits、各阶段状态逐位，逐层复用仍少读 5,038,759,936 B，定向 CTest 6/6。

| 30 次预留调用合计 | 耗时 |
|---|---:|
| 图放置、尺寸探测 | 4.928 ms |
| 预算仲裁及专家工作区阶段 | 10.117 ms |
| 后端预留、分配与预触页 | 192.672 ms |
| 同一计时范围内未分派给三段 | 0.252 ms |
| 预留总计 `admit_us` | 207.969 ms |

后端预留段占 92.64%，同时存活的调度器图缓冲仍为 835,808,032 B。`ggml-alloc.c` 在新建 host compute chunk 时逐页预触；计量当前合并了内存分配、预触与后端 scratch。下一候选优先保留有上限的已预触缓冲，在每次实际图上重新检查后端放置、所需尺寸和预算，再实测调用次数和增量。按此窗墙钟，整个后端预留段约占 0.66%，它也是在该形状上消除这段开销的收益上限；后续长测仍需公共分项对齐并关注专家计算与尾部图开销。增量补丁正反向校验。五片日志、三段证据与补丁（本地记录 `benchmarks/wsl-baseline/p01-reservation-profile-20261216T033204Z-yaW8Rn/source-evidence.sha256`）。


### P01 · 单窗前缀缓冲复用消融（检查点 295）

新增默认关闭的 `INFERSSD_P01_TAIL_PAIR_PREFIX_ARENA=1`：仅末八层路径生效，首批同步并交接激活、索引后，最多保留 128 MiB 的前缀计算缓冲给第二批。第二批重新构图，按原路径检查放置、尺寸和预算；缓冲生命周期限于该窗。旧日志红测缺复用记录。五片 CPU 8 线程，固定 320 Token 快照后的 128＋64 尾窗，关→开，同一新构建，逐臂对照冻结原生。

| 指标 | 关闭 | 开启 |
|---|---:|---:|
| 创建调度器／预留图数 | 30／30 | 29／30 |
| 从首批借用缓冲 | 0 B | 70,566,272 B；第二批原生预留未要求增长 |
| 同时存活图缓冲 | 835.808 MB | 871.091 MB |
| 后端预留段总耗时 | 179.157 ms | 272.156 ms |
| 窗口墙钟 | 29.396 s | 29.975 s |

两臂各 46,080 项有序 Top‑6、两行 logits 与各阶段状态对独立原生逐位；各读取 51,202,314,240 B，较原生少 5,038,759,936 B。两臂定向 CTest 均 6/6，补丁正反向 dry-run、SHA‑256 验证通过。开启后保留较宽首批的 70.566 MB 替代第二批实际需要的 35.283 MB，因此峰值增加 35.283 MB；单对墙钟增加 0.579 s，且预留段含其余图的分配，现有一对样本不足以归因时差。以当前证据保留默认关闭；下一步优先扩大到长文覆盖不足的形状和有独立净收益的联合路径，单一前缀复用作为低优先级对照。 开启／关闭对照与增量补丁（本地记录 `benchmarks/wsl-baseline/p01-prefix-arena-on-20261216T033600Z-avyLWn/source-evidence.sha256`）。


### P01 · 五片末八层从实填 2K 快照续填到 4K（检查点 296）

五片 CPU 8 线程、4,352 个物理滑窗槽、专家保留 1,536 MiB、撤销 16 MiB、关闭前缀缓冲复用。读取第 278 点原生实填归档中位置 2047 的快照；验证当前输入的前 2,048 Token 与原归档逐位，恢复后重新序列化的前缀亦逐位。本轮实际续填 2,048 Token：先单批 64，随后七次 128＋128，最后位置 3904 的 128＋64，再强制执行位置 4096 的一步 Decode。

八个双批窗口全部准入并实际由第 32–39 层复用专家；尾窗第二批压缩写槽 4032–4095，raw 两批合计使用 192 个互不重叠空槽。共完成 680 次 Prefill 层调用与 40 次 Decode 层调用，I/O 排空，采集 491,520 项完整有序 Top‑6 和 10 行全词表 logits。候选续填耗时 300.921 s，6.806 tok/s；专家实际读 404,618,252,288 B，逐层累计复用 39,461,109,760 B；尾窗耗时 30.069 s、复用 4.778 GB。最低 `MemAvailable` 21.609 GiB，42 项 SHA‑256 核验。本轮已验证 4K 实际填充、调度和 Decode 续接，跨臂逐位及性能差由同形状原生对照验证；已备 `compare-p01-tail8-to4k.py`。 实机结果、驱动与 SHA‑256（本地记录 `benchmarks/wsl-baseline/p01-tail8-to4k-8-20261216T033740Z-CDNEiK/checkpoint.sha256`）。


### P01 · 2K→4K 同快照完整消融（检查点 297）

同一五片 CPU 构建、8 线程、4,352 物理槽、相同 2K 实填原生快照及 2,048 个继续输入位置，候选→原生串行，各做位置 4096 的一次固定 Decode。候选八个双批窗口均实际提交，所有窗口槽位匹配。两臂的 491,520 项有序 Top‑6 ID 及权重、十行全词表 logits、23 个输入和状态/输出文件逐位；逐层读量和请求差全部归因于专家复用，Decode 读取相同（1,803,325,440 B）。

| 指标 | 原生 | 末八层 |
|---|---:|---:|
| 续填墙钟 | 299.219 s | 300.921 s |
| 续填吞吐 | 6.844 tok/s | 6.806 tok/s |
| 专家读取 | 444.079 GB | 404.618 GB |
| 专家读取请求 | 176,526 | 162,504 |
| 逐层 I/O 等待合计 | 40.400 s | 36.368 s |

末八层少读 39,461,109,760 B（8.886%）、少 14,022 个请求，墙钟加 1.702 s（0.569%）。七个等宽窗的候选墙钟均稍长，不等宽尾窗快 0.221 s。专家计算计数合计 160.442→160.484 s。候选八个复用窗构图与预留合计 1.735 s、显式复制 0.493 s、后端图缓冲峰值 1.339 GB。逐层 I/O 等待比原生少 4.032 s，计时范围与端到端不同。CPU 末八层配置保留为精确减读参考。按本轮原生速度线性估算，从 4K 实填到 8K 约需 10 分钟/臂；下一门槛先用同任务短实验评估有实测收益的路径及资源叠加，随后进行 8K 对照。现成 4K 双臂工件与跨臂比较 SHA‑256 已核验。 双臂消融与逐位证据（本地记录 `benchmarks/wsl-baseline/p01-tail8-to4k-0-20261216T034325Z-BvlBly/comparison.sha256`）。


### D02 · 8K 预填与解码联合筛选及验收修订（检查点 298）

`smoke-cpu.sh` 的 D02 CUDA 门槛新增 opt-in 的 `prefill8192` 长任务路径（`DS1214_D02_LONG_PAIR=1`，固定 U=B=512、8 个普通层、CUDA0、VRAM 预算 0 或 2048 MiB/384 槽），`run-d02-long-pair.sh` 支持 00/10 与 01/11 正反序；新增 `verify-d02-long-pair.py`。验收器初版把 SSE 累计 token 与终止事件的 `final['tokens']` 相等作断言，但真实 8K 流式响应终止事件 tokens 为空；改为与客户端归档逐项一致，并以归档原生 8K 工件离线回归（32 输出、1,240 行 Decode 路由、640 个 Prefill 层事件、698,831,261,696 B 读取、逐层并集与需求字节）后才实机运行。门槛测试 4/4，原 D02 混合门槛/预取回归各 3/2 通过。改用 VRAM 384 槽与 2 GiB 预算是因为首轮关闭 VRAM 专家预算的初步臂实测 Prefill 约 9 tok/s（5 个完整微批、2,560 Token、290 s、235.25 GB），低于冻结 8K 基线 30.1 tok/s，按预期提前终止；该初步臂与摘要保留为反例。

正式 8K 对照：同一候选构建 `58eb0085…`（与 D02-B13 相同）、软件主机预算 12288 MiB、U=B=512、`-ngl 8`、384 槽/2 GiB 显存专家池、零预取，按 01→11 顺序串行，各输入 8192 Token、输出 32 Token。两臂均正常完成，32 个输出 Token 完全相同（SHA-256 `178a532e…`），资源无换页。但动态 GPU 专家分流使路由不稳定：640 个 Prefill 层的专家并集仅 20 层相同，1,240 行 Decode 有序 Top-6 仅 310 行相同，需求字节仅 53 层相同；这是 P03-39/B4 已定位的同输入不同分派现象，并非 RAM 关闭/开启造成。因此该对是“同任务输出、非同路由”的性能筛选，不进入逐位验收。

| 指标 | 01（RAM 关） | 11（RAM 1280 MiB） | 差值 |
|---|---:|---:|---:|
| Prefill s / tok/s | 270.339 / 30.303 | 284.233 / 28.821 | +13.894 s（+5.14%） |
| Decode s / tok/s | 27.574 / 1.161 | 28.254 / 1.133 | +0.680 s（+2.46%） |
| 请求墙钟 s | 297.919 | 312.493 | +14.574 s（+4.89%） |
| Prefill 读取 GB（命中） | 700.389（0） | 691.742（1002 专家 / 7.576 GB） | −8.647 GB（−1.23%） |
| Decode 专家读取 GB（RAM/VRAM 命中） | 34.971（0/2795） | 32.458（893/2250） | −2.512 GB（−7.18%） |
| Prefill wait / compute s | 98.743 / 132.883 | 107.768 / 136.745 | +9.025 / +3.862 s |

1280 MiB RAM 缓存只让 8K Prefill 少读约 1.2%（1,966,080 条路由中 21,399 条由 RAM 服务，占 1.09%），且读量差 8.647 GB 中包含 1.071 GB 需求字节的路由差；Decode 31 个前向少读约 7.2%，但两臂需求字节不同（11 臂 39.117 GB 对 01 臂 34.971 GB），局部命中差异被路由漂移放大。两臂路由与 GPU/CPU 分流不同，时差处于动态分派噪声内，不能据此宣称 RAM 对 8K 的净时间收益。可以确认：仅增加 1280 MiB 逐层 RAM 缓存不足以显著改变 8K Prefill；要和 GPU 池做严格逐位对照，必须固定 GPU 临时分派或使用 VRAM 关档（该组合 8K 需把客户端/请求超时由 660/720 s 上调到约 1,500 s）。按用户建议，D02 有代表性的缓存/预取实验到此归档，下一步转向 P03 长上下文注意力与放置收益（32K `off`/`flash-float` ABBA），再推进 P01/P02/D05 的联合。

8K 双臂与验收（本地记录 `benchmarks/wsl-baseline/d02-long-pair-20261216T150217Z-WlcM3U/checkpoint.sha256`） · 提前终止的 VRAM 关档初步臂（本地记录 `benchmarks/wsl-baseline/d02-long-pair-20261216T145100Z-nvxOXc/aborted-summary.json`） · 离线回归与门槛日志（本地记录 `benchmarks/wsl-baseline/d02-long-verifier-offline.log`） · 验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-long-pair.py`） · 启动器（本地记录 `benchmarks/wsl-baseline/run-d02-long-pair.sh`）


### P03 · 32K 检索 off 与 flash-float 配对实测（检查点 299）

固定原版 CUDA 构建、`-ngl 8`、CUDA0、U=B=512、VRAM 专家池 2048 MiB/384 槽、零预取、检索 32768→48；两臂唯一配置差异为 `-fa off` 与 `-fa on`（均设 `GGML_FA_SPARSE_IDX=0`），顺序 off→flash-float，各在实验锁内独占运行。`verify-p03-attention-pair.py` 返回 0：请求与 SSD 设置一致、两臂检索内容均 4/4、`task_gate=true`。两臂 Token 序列不相同（`shared_prefix_tokens=0`，off 以 `662141,` 直接作答，on 输出规范的 `QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046. Output: ...`）；这是长上下文下 Flash 路径与前向舍入差异，不能宣称为逐位等价，后续需用固定输入比较 FA 入参、logits 与 Top-6。

| 指标 | off | flash-float | 差值 |
|---|---:|---:|---:|
| Prefill ms / tok/s | 1,281,996.491 / 25.560 | 943,802.925 / 34.719 | −338.194 s（−26.38%），吞吐 ×1.358 |
| Decode ms / tok/s | 56,419.289 / 0.8508 | 39,622.387 / 1.2114 | −16.797 s（−29.77%），吞吐 ×1.424 |
| 请求墙钟 / TTFT s | 1,338.430 / 1,282.004 | 983.440 / 943.811 | −354.990 s（−26.52%） |
| Prefill 读盘 GB | 2,730.139 | 2,441.475 | −288.664 GB（−10.57%） |
| Decode 读盘 GB | 47.285 | 48.974 | +1.689 GB |
| Prefill 微批直方图 | `{512:41, 384:21, 128:1, 320:11, 64:1}` | `{512:64}` | 首次切换：无 |
| 最低空闲显存 / 峰值占用 MiB | 673 / 7,276 | 2,285 / 5,664 | 空闲 +1,612 MiB |
| 峰值 RSS / 最低 MemAvailable GiB | 6.197 / 23.266 | 6.050 / 23.411 | — |

机制证据：off 臂 `server.log:11014,16472` 出现两次 `process_ubatch: failed to allocate graph`，CUDA0 需 3,366,930,432 B 而只有 4,186 MiB 空闲且需保留 1024 MiB，命中 `ggml_cuda_reserve_memory` → 回退到 384/320/128/64 微批；flash-float 臂无分配失败，64 个 512 微批全部保持，读取量因此减少 10.57%。专家预填计时合计：off 3,000 层事件 `measured 935.48 s / cpu 534.23 s / drive 887.42 s / gpu 66.27 s`，flash 2,560 层事件 `measured 825.89 s / cpu 471.77 s / drive 787.94 s / gpu 71.40 s`；其余约 228 s 的端到端下降来自非专家图（注意力、投影与跨设备搬运）。与归档原版 32K（未指定 `-fa`，自动禁用，1,188.580 s / 27.569 tok/s / 2,738.599 GB）相比，flash-float 快 20.58%、少读 10.85%，但同晚 off 臂比归档原版慢 7.9%，跨时段数值需保留这一运行态差异。下一步：在所有后续候选对照中固定 `-fa on`，并用 2K 诊断的 `GGML_SCHED_DEBUG=2` 检查是否还存在 CPU 层 FA 跨设备往返；D05 IQ1_S 2x/4x 内核已在独立源码树完成逐位微基准，进入 2K 整模型配对。

32K 配对封存（本地记录 `benchmarks/wsl-baseline/p03-attention-32768-20261216T152316Z-j8tnjk/checkpoint.sha256`） · 验收 JSON（本地记录 `benchmarks/wsl-baseline/p03-attention-32768-20261216T152316Z-j8tnjk/verified.json`） · off 臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261216T152316Z-FUx7um`） · flash-float 臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261216T154540Z-5CMdjZ`）


### D05 · IQ1_S 2x/4x 共享权重解码内核与 2K 整模型消融（检查点 300）

在隔离树 `d05-iq1s-fused-engine` 实现 `ggml_vec_dot_iq1_s_q8_K_2x/4x`（`arch/x86/quants.c`，PDEP 与非 PDEP 双路径，复用单列内核每块归约顺序以保持逐位），`cpu-prefill.cpp` 按角色比较类型表函数指针选择 IQ1_S 快速路径，并把 `parallel_rows` 的 `tile` 从仅 MXFP4/BF16 扩到 IQ1_S 角色（初版漏改 `tile` 导致内核未触发，调试日志确认后修复）。微基准对第三片真实权重 expert0（层20 ffn_up `[5120,2304]`、层19 ffn_down `[2304,5120]`，各 2,304,000 B）做 1–17 Token 与 2304/5120 行全量逐位比较：**296,960 个输出与单列内核逐位相同**；单线程 2x 提升 1.23–1.29×，4x 提升 1.64–1.74×（n=5120 的 4x 155–163 ns/行-token 对 262–268 ns；n=2304 的 4x 69.5–72.9 ns 对 120–123 ns）。

整模型 2K 检索（同 `-fa on`、U=B=512、CUDA0、VRAM 2048 MiB/384 槽、零预取，`run-d05-pair.sh`，`verify-d05-pair.py`）结果不理想：

| 轮次 | baseline Prefill ms / tok/s | D05 Prefill ms / tok/s | baseline Decode ms / tok/s | D05 Decode ms / tok/s | 输出 |
|---|---:|---:|---:|---:|---|
| pair1（tile 修复前，内核未触发） | 67,786.397 / 30.213 | 68,101.467 / 30.074 | 35,461.889 / 1.3536 | 35,790 / 1.3396 | 48/48 逐位一致 |
| pair2（tile 修复后，内核触发） | 67,424.728 / 30.375 | 68,226.427 / 30.018 | 36,051.811 / 1.3314 | 35,728.101 / 1.3155 | 47 vs 48，首差在第 47 token 句点；内容均 4/4 |

pair1 候选整体慢 0.48 s（+0.46%）；pair2 慢 0.80 s（+1.19%），读量多 1.082 GB，`cpu_us` 34.449→35.379 s（+2.7%）；pair2 末句点差异来自动态 GPU 临时专家分派改变运算顺序，不是内核数值错误（内核微基准逐位一致）。同二进制调试对照（`INFERSSD_D05_DEBUG=1`，加速 vs `INFERSSD_D05_DISABLE=1` 强制标量）汇总 160 个 512-token 层：`up_gate_us` 21.721 vs 22.138 s（−1.9%）、`down_reduce_us` 13.789 vs 12.202 s（+13%）、`compute_us` 36.319 vs 35.093 s、`wait_io_us` 25.358 vs 25.858 s、`total_us` 62.375 vs 61.662 s；两臂 `prompt_ms` 68,556.3 vs 67,907.5（+0.95%）。结论：IQ1_S 2x/4x 内核逐位正确、孤立单核有效，但当前 2K/长文预填中专家 SSD 读取（drive 58.5–58.9 s，`wait_io` ≈25 s）与内存延迟主导，CPU 计算与 I/O 重叠，不能转化为端到端收益；且真实调用下 4x 的 q8 输入多列分散访问抵消了解码复用。保留为可嵌入未来自研引擎的逐位内核（默认不纳入当前部署），待 P02/P04/P01 降低 I/O 或 CPU 计算成为关键路径后再复测。下一步转向 P02 后半多层裁剪（已在隔离树中组织研究组开发原型）与 P03 的 FA 本地放置补丁。

D05 微基准日志（本地记录 `benchmarks/wsl-baseline/d05-iq1s-microbench.log`） · patch（本地记录 `benchmarks/wsl-baseline/d05-iq1s-2x4x.patch`） · microbench test（本地记录 `benchmarks/wsl-baseline/test-ssd-iq1s-gemm.cpp`） · pair1 封存（本地记录 `benchmarks/wsl-baseline/d05-pair-retrieval2048-20261216T161012Z-s39zy8/checkpoint.sha256`） · pair2 封存（本地记录 `benchmarks/wsl-baseline/d05-pair-retrieval2048-20261216T161858Z-aZM8OI/checkpoint.sha256`） · 加速调试臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261216T162612Z-GI6XhI/checkpoint.sha256`） · 标量调试臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261216T162802Z-kmvkIw/checkpoint.sha256`）


### P03 · CPU 层 Flash Attention 本地放置 2K 配对（检查点 301）

隔离树 `p03-fa-cpu-local`（仅改 `engine/src/llama-context.cpp` 的 `graph_get_cb()`）新增默认关闭开关 `INFERSSD_FA_CPU_LOCAL=1`：当 DeepSeek 4.1 的某模型层位于 CPU 且启用 `-fa on` 时，把该层的 `GGML_OP_FLASH_ATTN_EXT` 显式绑定到 CPU backend；候选 `libllama.so.0.0.0` SHA-256 `ff24c281…`，其余库与 server 同固定原版 CUDA 构建。运行 `run-p03-fa-local-pair.sh 2048 base,local`（两臂均 `-fa on`、`GGML_FA_SPARSE_IDX=0`、U=B=512、CUDA0、VRAM 2048 MiB/384 槽、零预取）：

| 指标 | baseline | p03-fa-cpu-local | 差值 |
|---|---:|---:|---:|
| Prefill ms / tok/s | 68,794.892 / 29.770 | 90,828.136 / 22.548 | +22,033 ms，×0.757（−24.3%） |
| Decode ms / tok/s | 38,727.232 / 1.2394（48 tok） | 29,489.176 / 1.5938（47 tok） | −9,238 ms，×1.286 |
| TTFT / wall s | 68.797 / 107.526 | 90.831 / 120.321 | +22.033 / +12.795 |
| Prefill / Decode 读盘 GB | 184.147 / 53.237 | 183.440 / 47.582 | −0.708 / −5.655 |
| 峰值显存 / 最低空闲 MiB | 5,683 / 2,266 | 5,642 / 2,307 | — |
| 内容 / Token | 4/4 / 48 | 4/4 / 47 | shared_prefix=32，`tokens_exact=false` |

机制与判定：显式 `-fa on` 下 33 个 CPU 层被固定到 CPU 后，512 行微批上的浮点 mask 稠密注意力在 CPU 上计算，实测 Prefill 慢 22.03 s（+32% 时延），远大于消除跨设备 Q/FATTN 输出往返的条件上界（分组实验 估算约 2.63 s）；CPU/CUDA FA 的舍入差使输出在第 32 个 Token 后分叉（`tokens_exact=false`），两臂 Prefill 路由集合与 Decode 读量因此不同，Decode 的 1.286× 不能归因于放置本身（且少 1 个 Token）。按预先停止条件终止该路线，不进入 8K/32K、不纳入默认构建。产物封存于 `p03-fa-local-2048-20261216T164247Z-mBRtTC`。

2K 配对封存（本地记录 `benchmarks/wsl-baseline/p03-fa-local-2048-20261216T164247Z-mBRtTC/checkpoint.sha256`） · 验收 JSON（本地记录 `benchmarks/wsl-baseline/p03-fa-local-2048-20261216T164247Z-mBRtTC/verified.json`） · 基线臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261216T164247Z-fJZ820`） · 候选臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261216T164443Z-yi9MdO`）


### P02 · 层 38–39 多层裁剪原型与 CPU 合成夹具（检查点 302，部分通过）

研究组在隔离树 `p02-multilayer-engine`（基于 `p02-owner-split`，增量补丁 `p02-multilayer-prototype.patch` 263 行，SHA-256 `d29641ae…`）实现默认关闭的 `INFERSSD_P02_MULTI_LAYERS=1` 原型：层 0–37 全宽；层 38 保留完整 Attention、FFN 归一化和路由投影，只对末 129 行（两条尾查询的 128 行滑窗并集）执行共享专家、routed 专家及 HC 输出合并；层 39 在对应绝对位置的槽写入 129 行 raw KV（被跳过槽位先填零，提交后 `forget_raw_prefix` 清除被省略前缀元数据），执行末 2 行 Attention、两行共享 FFN 和末行 routed FFN。准入限全 CPU、关闭图复用、冷启动、位置连续的单序列单微批、仅末位 logits、无 embedding/层级 tap/图内 sampler/SSD lookahead。

六层合成模型（8 选 6、权重缩放 1.5、最后两层为连续 C1 reader）141 行 CPU 夹具，Flash off/on 都确实触发裁剪（层 38 Attention 141 行、FFN/HC 129 行；层 39 Q/KV/Attention/shexp 129/129/2/2、routed FFN 1 行）：

| 对照 | 逐位一致记录 | 首差 |
|---|---:|---|
| 驻留专家：full vs 仅末层模式 3 | 38/38 | 无 |
| 驻留专家：full vs 开启图复用后的多层回退 | 38/38 | 无 |
| 驻留专家：full vs multi | 34/38 | 直接追加 logits：Flash off 第 8 个起 7/128 位差，Flash on 第 5 个起 16/128 位差，最大绝对差 `2.32830643654e-10`（2⁻³²）；追加状态首差偏移 3444（size 181,676） |
| Q8_0 SSD：ssd-full vs ssd-multi | 36/38 | 直接追加 logits 一致；追加状态同偏移 3444 |

129 行边界输入按预期回退全宽（未裁剪）。已证实 Prefill logits/state、最终序列快照、从快照恢复后追加的 logits/state 均逐位一致；唯一未通过项是同一活上下文直接追加一步的 1e-10 级差异（从同一快照恢复的上下文追加逐位一致，说明序列化状态一致而活上下文内部元数据在 `forget_raw_prefix` 后与全宽路径不同，怀疑与 SWA 槽复用/遍历次序或累加顺序有关，首差算子待定位）。下一步定位修复至全项 38/38 逐位，再做五片真实权重（>129 行单微批）验证；本轮未修改 `p02-owner-split`、固定原版树或真实权重，未运行 GPU 推理。

原型补丁（本地记录 `benchmarks/wsl-baseline/p02-multilayer-prototype.patch`） · [研究组报告](agents/wave-06/p02-multilayer-prototype-report.md)


### P01 · 宽聚合与 GPU 化工程路线设计（分组实验 报告归档）

只读源码分析结论：当前 P01 跨两批复用的是权重，两批仍分别计算（`prefill-tail-pair.inc`），256 行间距只来自检查点 297 的 `128+128` 实测档位，源码约束是两批及其 KV 几何而非固定 256。扩充 G 的工程切口是挂起图调度器与 FFN 的交界：每个 ready slice 携带层/原微批/位置/有序 Top-6/视图/版本，按层与专家归并；图缓冲按前沿复用，专家池按最后读者释放。CUDA 侧 `ssd_vram_prefill_api` v12 已支持一次上传消费该专家在整次 pass 中的全部列（`group_engine::compute()` 以 `chunk=256` 循环），整次 launch 限 `nslots≤16`；IQ1_S/IQ2_XXS 可直接接入，每侧 F32 路由 scratch 在 B=1024/2048/4096/8192 约 40.1/80.3/160.5/321 MiB。首要正确性风险是归约顺序：GPU `group_scatter` 按实际专家发射顺序累加，两批各自顺序可能相反，首版须固定逐路由的后端/专家顺序/切分或拒绝冲突合并。建议首个可交付切片是独立单层 CUDA 双批夹具（2×256 → 2×512，验证共享冷专家只上传一次、最后一计算块完成后释放槽位），通过后再做末层/末两层→末八层的端到端候选（目标 `U=512、G=1024`），随后全层前沿与 P02 联合比较 `2048/2560、2560/2560、4096/2560`。离线回放：16K 检索在 P02 尾段 2560 行假设下，`2048/2560→4096/2560→8192/2560` 读量 `211.981→133.238→89.560 GB`；若 β=3 GB/s、α=0.5–1，两步分别有 13.1–26.2 s、7.3–14.6 s 减读机会（未扣成本）。完整报告见 `agents/wave-06/p01-wide-aggregation-gpu-plan.md`。


### P02 · 直接追加位差修复与五片真实权重 141 行验证（检查点 303）

研究组（分组实验）定位了检查点 302 的活上下文直接追加位差根因：旧实现在提交时释放了 12 个过期 raw cell，保留 `head=141` 但把 `used` 从 141 降到 129；`llama-kv-cache.cpp:5142` 的 `find_slot()` 在 `head > used + 2×n_tokens` 时从槽 0 重搜，导致全宽组追加位置 141 写入槽 141、多层组写入槽 0；两臂 dense mask 有效列/索引遍历顺序随物理槽号改变，首个分歧张量为 `attn_out-0`（Flash off 首差第 8 logit、Flash on 第 5 logit，最大绝对差 2⁻³²），追加状态偏移 3444 为首个 raw cell 位置字段（全宽先写位置 14、旧多层先写位置 141）。

修复：移除提前释放逻辑（`llama-kv-cache.{h,cpp}` 恢复与 `p02-owner-split` 逐字节一致），在 `llama-kv-cache-dsv4` 中新增 `raw_valid_begin`（`set_raw_valid_begin`）保留 cell 占用以维持 `find_slot` 行为；`inferssd/state-dsv4.cpp` 的 `state_can_write_at` 要求较早快照完整落在有效窗口内，整上下文保存跳过被裁剪 raw 前缀，读取/清空时重置。合成夹具四组回归均 38/38 逐位（`full vs final/reuse/multi`、`ssd-full vs ssd-multi`），替代 CTest 7/7 通过（含 KV 扩容、稀疏 Flash、Engram、候选、尾部规划、查询视图）；129 行边界回退全宽。

五片真实权重（`UD-IQ1_S` 五片，原版固定 CPU 构建 / 候选默认 / 候选 `INFERSSD_P02_MULTI_LAYERS=1` 三臂；141 token 单微批来自 2K 检索 prompt 前 142 个 token ID，CPU 全层 8 线程、`-fa on`、关闭图复用、SSD 专家零缓存零预取；`run-p02-multilayer-real.sh`，`verify-p02-multilayer-real.py`）全部通过：

| 对照 | Prefill logits / state | Decode 追加 logits / state | 恢复追加 logits / state | 末位 Top-6 ID/权重 |
|---|---|---|---|---|
| 固定原版 vs 候选默认 | 逐位一致 | 逐位一致 | 逐位一致 | 逐位一致 |
| 候选默认 vs 多层裁剪 | 逐位一致 | 逐位一致 | 逐位一致 | 逐位一致 |

宽度验证（多层裁剪臂）：层 38 `attn_out_raw` 141 行，`ffn_shexp/ffn_moe_out/ffn_moe_topk/ffn_moe_weights_scaled` 均 129 行；层 39 `q/kv` 129 行、`attn_out_raw/ffn_shexp` 2 行、`ffn_moe_out/ffn_moe_topk/ffn_moe_weights_scaled` 1 行；默认/原版臂全部 141 行。SSD 遥测：Prefill 总读量 `39,485,808,640 → 38,274,859,008 B`（−1,210,949,632 B，−3.067%）；层 0–37 逐层读量与两基线完全相同；层 38 `996,007,936 → 927,059,968`（−6.89%），层 39 `1,196,810,240 → 54,808,576`（−95.42%）。单次参考墙钟 Prefill 31.24 s（冷）/ 25.63 s（候选默认）/ 25.19 s（多层裁剪），未做 ABBA，仅作方向参考。补丁 SHA-256 `a1419c626daa8eabafa8e0959194738d6abf52c4450f53f74e2207b2b7561462`。当前原型仅支持全 CPU、单微批、冷启动、位置从 0 连续的 141+ 行输入，只裁剪层 38–39；扩展到多微批、更多层（32–39、20–39）需要处理跨微批/前向依赖与状态合同。

五片运行封存（本地记录 `benchmarks/wsl-baseline/p02-multilayer-real-20261216T170831Z-GtqJAq/checkpoint.sha256`） · 验收 JSON（本地记录 `benchmarks/wsl-baseline/p02-multilayer-real-20261216T170831Z-GtqJAq/verification.json`） · 新补丁（本地记录 `benchmarks/wsl-baseline/p02-multilayer-prototype.patch`） · [修复报告](agents/wave-06/p02-multilayer-fix-report.md)


### P01 · 单层 CUDA 双微批共享一次专家上传夹具（检查点 304）

研究组在隔离树 `p01-cuda-dual-upload` 基于现有 `vram_group_compute_api` v5 / `group_engine::compute()`（保留 `chunk=256`）实现单层 CUDA 夹具 `test-ssd-vram-dual-upload`，两片已有所有权的 F32 输入 slice + 完整 Top-6，覆盖 2×256 与 2×512、全 IQ1_S 与 IQ1_S/IQ2_XXS 混合角色及 >256 列热点专家；分片映射、顺序校验与双槽租约置于夹具内，未改服务图/KV/放置。

RTX 4070 Laptop 结果（4 轮暖态 ABBA 均值，逐批 → 共享上传）：

| 微批/格式 | Routes | CUDA 计算链 ms | 权重 DMA ms | 调用墙钟 ms | 峰值显存 MiB |
|---|---:|---:|---:|---:|---:|
| 2×256 全 IQ1_S | 3,072 | 2.506→2.614 | 0.474→0.311 | 4.349→3.991（−8.2%） | 9.57→11.58 |
| 2×512 全 IQ1_S | 6,144 | 3.275→3.316 | 0.478→0.344 | 5.806→5.434（−6.4%） | 11.58→15.60 |
| 2×256 混合 | 3,072 | 2.522→2.302 | 0.506→0.375 | 4.305→3.695（−14.2%） | 9.93→11.94 |
| 2×512 混合 | 6,144 | 3.071→3.439 | 0.509→0.346 | 5.492→5.501（+0.2%，不稳） | 11.94→15.96 |

四个配置都与两次独立 CUDA 调用逐位一致（F32），保留 14 条计算链/26 块；权重读取和 H2D 从 14 次降到 10 次（全 IQ1_S `4,300,800→3,072,000 B`，混合 `4,759,552→3,399,680 B`），共享专家各只读/传一次。红例（交换两共享专家发射顺序）独立调用出现 47,307–95,210 个 F32 位差，共享模式在读取/发射前拒绝合组；设备槽等待最后分片完成事件、ring credit 按 DMA 事件归还、预留 OOM/staging 短读/中止清理均通过，重试逐位。旧 `test-ssd-vram-group` 重跑 190 项通过（首跑因 Qwen 用例选中 0 个 GPU 冷专家触发旧夹具断言失败，固定库同样失败，单独重跑通过，旧断言未改）。

偏差与下一步：生产 v12 worker / SSD ring 的双批集成尚未实现；夹具只用合成文件缓冲 `pread`。下一步按建议推进末层/末两层精确候选：保持 `B=U=512`，让两片已就绪微批共享权重上传，补齐生产 worker 分片边界、顺序准入与事件计数，对照有序路由/完整 logits/状态/固定追加与正反序 TTFT；`B=1024` 单独验证。产物：patch SHA `7ec08048…`、test SHA `023ded1b…`、log SHA `4ad5ff56…`。

补丁（本地记录 `benchmarks/wsl-baseline/p01-cuda-dual-upload.patch`） · 测试源码（本地记录 `benchmarks/wsl-baseline/test-ssd-vram-dual-upload.cpp`） · 日志（本地记录 `benchmarks/wsl-baseline/p01-cuda-dual-upload.log`） · 封存（本地记录 `benchmarks/wsl-baseline/p01-cuda-dual-upload-checkpoint.sha256`） · [研究组报告](agents/wave-06/p01-cuda-dual-upload-report.md)


### P03 · flash-float 与 flash-index（I32 稀疏索引）2K 双向配对（检查点 305）

固定原版 CUDA 构建、`-fa on`、U=B=512、CUDA0、VRAM 2048 MiB/384 槽、零预取，2K 检索（2048→47 Token）两轮 ABBA 正反序：`run-p03-sparse-pair.sh 2048 float,index`（G1reK8）与 `index,float`（HiKeVW），两臂仅 `GGML_FA_SPARSE_IDX=0/1` 不同；server.log 中 index 臂出现 `kq_mask_idx-23 (LIGHTNING_INDEXER_SELECT)` CUDA 预留，确认 I32 稀疏路径确实启用。

| 顺序 | 臂 | Prefill ms / tok/s | Decode ms / tok/s | Prefill / Decode 读 GB |
|---|---|---:|---:|---:|
| float→index | flash-float | 73,025.312 / 28.045 | 37,017.954 / 1.2697 | 183.217 / 47.743 |
| float→index | flash-index | 67,794.546 / 30.209 | 37,967.413 / 1.2379 | 183.645 / 52.212 |
| index→float | flash-index | 68,222.959 / 30.019 | 38,272.301 / 1.2280 | 185.252 / 47.907 |
| index→float | flash-float | 67,619.357 / 30.287 | 39,468.111 / 1.1908 | 183.502 / 51.911 |

两轮顺序中 `index_minus_float` 的 Prefill 吞吐比分别为 1.0772 与 0.9912（方向相反），平均延迟优势 3.3% 完全由第一轮 float 的 73.0 s 慢尾（同类运行常见 67.6–68.8 s）驱动；Decode 吞吐比 0.9750 与 1.0312（平均 ≈ 1.00）；两臂输出都在第 32 Token 后分叉且两个输出变体只随“第几个运行”翻转（首跑 = `cc57…` 变体、次跑 = `5227…` 变体，与 attention 模式无关），读量差也无一致方向。内容均为 4/4，`tokens_exact=false`。结论：**2K 下 I32 稀疏索引相对 flash-float 没有可验证的端到端收益**；因长上下文稠密 mask 扫描成本随上下文增长，I32 稀疏索引在 8K/32K 更可能显现收益，留待长上下文定向验证。

配对 A 封存（本地记录 `benchmarks/wsl-baseline/p03-sparse-2048-20261216T171756Z-G1reK8/checkpoint.sha256`） · 配对 B 封存（本地记录 `benchmarks/wsl-baseline/p03-sparse-2048-20261216T172313Z-HiKeVW/checkpoint.sha256`）


### P03 · flash-float 与 flash-index 8K 检索配对（检查点 306）

固定原版 CUDA 构建、`-fa on`、U=B=512、CUDA0、VRAM 2048 MiB/384 槽、零预取，8K 检索（8192→48 Token，`float→index`）：`run-p03-sparse-pair.sh 8192 float,index`（VXwKVY）。index 臂日志有 14 条 `kq_mask_idx-… (LIGHTNING_INDEXER_SELECT)` CUDA 预留，确认 I32 稀疏路径启用。

| 臂 | Prefill ms / tok/s | Decode ms / tok/s | TTFT / wall s | Prefill / Decode 读 GB | 内容 / Token |
|---|---:|---:|---:|---:|---|
| flash-float | 250,715.334 / 32.675 | 40,680.854 / 1.1799 | 250.719 / 291.402 | 621.717 / 48.357 | 4/4 / 48 |
| flash-index | 248,667.281 / 32.944 | 40,987.994 / 1.1711 | 248.671 / 289.661 | 624.065 / 48.944 | 4/4 / 48 |

`index_minus_float`：Prefill 吞吐比 1.00824（+0.82%，TTFT −2.05 s）、Decode 0.99251（−0.75%）、墙钟 −1.74 s；输出 48 Token 逐位一致（`tokens_exact=true`，文本相同）；Prefill 读量 +2.35 GB、Decode +0.59 GB（动态路由/分派差异）。结论：8K 上 I32 稀疏索引相对 flash-float 只有 <1% 的噪声级差异，无可验证净收益；不再投入 32K 稀疏索引配对（flash-float 已把长上下文注意力瓶颈大幅压缩，此前 32K flash-float 相对 off 为 +35.8%/+42.4% 吞吐）。后续方向固定 `GGML_FA_SPARSE_IDX=0` + `-fa on` 作为长上下文默认。

8K 配对封存（本地记录 `benchmarks/wsl-baseline/p03-sparse-8192-20261216T172813Z-VXwKVY/checkpoint.sha256`） · 验收 JSON（本地记录 `benchmarks/wsl-baseline/p03-sparse-8192-20261216T172813Z-VXwKVY/verified.json`） · float 臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval8192-20261216T172813Z-Bm3hvI`） · index 臂（本地记录 `benchmarks/wsl-baseline/cuda-retrieval8192-20261216T173310Z-iPJFp6`）


### P02 · 层 38–39 多层裁剪 512 行单微批三臂验证（检查点 307）

`run-p02-multilayer-real-512.sh`（驱动 rows=512、tokens=513，来自 2K 检索 prompt 前 513 token ID；`-fa on`、全 CPU、8 线程、关图复用、SSD 专家零缓存零预取、无 VRAM 预算）三臂：固定原版 / 候选默认 / 候选 `INFERSSD_P02_MULTI_LAYERS=1`。

| 对照 | Prefill logits/state | 直接追加 logits/state | 恢复追加 logits/state | 末位 Top-6 ID/权重 |
|---|---|---|---|---|
| 固定原版 vs 候选默认 | 逐位一致 | 逐位一致 | 逐位一致 | 逐位一致 |
| 候选默认 vs 多层裁剪 | 逐位一致 | 逐位一致 | 逐位一致 | 逐位一致 |

- 宽度（多层臂）：层 38 `attn_out_raw` 512 行、`ffn_shexp/ffn_moe_out/ffn_moe_topk/ffn_moe_weights_scaled` 129 行；层 39 `q/kv` 129 行、`attn_out_raw/ffn_shexp` 2 行、`ffn_moe_out/ffn_moe_topk/ffn_moe_weights_scaled` 1 行；两基线臂全部 512 行。
- SSD 遥测：Prefill 总读量 `51,215,253,504 → 49,313,263,616 B`（−1,901,989,888 B，−3.714%）；层 0–37 与两基线逐层完全一致；层 38 `1,218,207,744 → 704,901,120 B`（−42.13%），层 39 `1,443,495,936 → 54,812,672 B`（−96.20%）。
- 单次参考墙钟 Prefill：74.240 s（fixed-base）/ 73.139 s（multi-off）/ 70.039 s（multi-on）；multi-on 相对 multi-off −4.24%（未做 ABBA，仅方向性）。Decode 0.886 / 0.874 / 0.881 s。
- `raw_start=383` 的大前缀零占位与 `raw_valid_begin` 在本例中继续逐位正确；仍仅支持全 CPU 单微批冷启动。下一步按多微批请求级行域设计推进 38–39 多批，再扩 32–39 / 20–39。

512 三臂封存（本地记录 `benchmarks/wsl-baseline/p02-multilayer-real-512-20261216T173850Z-0aZzNn/checkpoint.sha256`） · 验收 JSON（本地记录 `benchmarks/wsl-baseline/p02-multilayer-real-512-20261216T173850Z-0aZzNn/verification.json`）


### P01 · 生产 CUDA prefill worker 双微批共享上传接入（检查点 308）

隔离树 `p01-cuda-dual-upload` 在 `vram-prefill-pair.h:28` / `vram-tier.cpp:3322` 新增默认不启用的 `run_prefill_pair()`，由调用者显式调用；v12 单批 ABI 与默认发射策略保持原样。入口先验证调用者并集顺序在两片上的投影，冲突时在读取/上传前拒绝并保留原输出；复用 `prepare → launch → worker → finish/cancel`、RAM lease、DMA 与设备双槽，host credit 等 DMA、设备槽等两片末块完成事件。

- 实测（RTX 4070 Laptop，暖态 ABBA，每方向 4 轮，逐批→双批）：全 IQ1_S `2×256` 4.464→3.621 ms（−18.9%）、`2×512` 6.420→5.872 ms（−8.5%）；混合 `2×256` 5.526→5.188 ms（−6.1%）、`2×512` 6.801→5.819 ms（−14.4%）。共享专家与整对读取/H2D 次数 14→10，H2D 角色调用 42→30；字节全 IQ1_S `4,300,800→3,072,000 B`、混合 `4,759,552→3,399,680 B`。四档正反序均更快。
- 正确性与回退：四配置 F32 输出与独立 v12 调用逐位一致；顺序冲突红例 20,472–42,062 元素位差、零读取拒绝；预留 OOM、staging 短读、发射后中止均保留原输出并归还 credit，随后逐批重放逐位一致；RAM lease 混用通过；`test-ssd-vram-group` 190 项通过。
- 交付：`p01-cuda-dual-upload.patch`（SHA-256 `82140b5718c9866d89bfadcdeba955c558ad5c5a408d0047858486f4a05ba2ca`，`git apply --check --whitespace=error-all` 通过）、`test-ssd-vram-dual-upload.cpp`（`0276f599…`）、`vram-dual-worker-fixture.inc`（`073dfa40…`）、日志 `p01-cuda-dual-upload.log`（`7edf8b63…`）；汇总见 `p01-cuda-dual-upload-checkpoint.sha256`。夹具内合成文件 `pread` 为调用方 staging，prepare/launch/worker/finish/cancel 与 H2D 走生产 tier 实现。
- 边界：尚未接入服务图双片就绪点与生产 SSD ring 预取/credit 顺序；下一步保持 `B=U=512` 接真实模型单末层（优先于末两层），用真实有序路由、完整 logits/状态/固定追加做逐位对照，再按正反序 TTFT 决定是否扩末两层。


### P03 · 64K 完整检索 flash-float 验证：内容 4/4，Prefill +98.1%、Decode +102.9%

固定原版 CUDA 构建、`-fa on`（flash-float，`GGML_FA_SPARSE_IDX=0`）、U=B=512、CUDA0、`-ngl 8`、VRAM 专家预算 2048 MiB/384 槽、`retrieval65536` 完整 65,536 输入→33 输出 EOS。`run-p03-long-single.sh 65536 flash-float`（`p03-long-65536-flash-float-20261216T174503Z-iXQCbY`，运行目录 `cuda-retrieval65536-20261216T174503Z-2mz3NW`）：

| 指标 | 原生 64K（`nUHErY`） | flash-float（`2mz3NW`） | 变化 |
|---|---:|---:|---:|
| Prefill 耗时 / 速度 | 3,849.314 s / 17.025 tok/s | 1,943.304 s / 33.724 tok/s | −49.5% / +98.1% |
| Decode 速度（33 Token，EOS） | 0.5083 tok/s | 1.0315 tok/s | +102.9% |
| TTFT | 3,849.326 s | 1,943.317 s | −1,906.0 s（−49.5%） |
| 墙钟 | 3,914.257 s | 1,975.318 s | −1,938.9 s（−49.5%） |

- 质量：`content_correct=4/4`（early/boundary/middle/late 全中：`QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046`），`format_ok=false`、严格 `correct=0/4`，与原生长档一致；最终输出 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`。
- 遥测：Prefill 专家读取 `4,761,604,833,280 B`（4.762 TB）、Decode `34,506,661,888 B`；128 个 512 行微批；Top-6 路由 `15,728,640`（`layer_events=5120`）；`prefill_microbatch_histogram={"512":128}`（无微批回退）。峰值显存 `5,806 MiB`、最低空闲显存 `2,143 MiB`、峰值温度 `72°C`、峰值 RSS `6.240 GiB`、最低 MemAvailable `23.216 GiB`。
- 说明：这是固定 flash-float 的完整验证，不是逐位配对（长上下文 FA 舍入路径不同）；与 32K off/flash-float 配对的 +35.8%/+42.4% 方向一致，且在 64K 上收益更大。后续 128K 可沿用同一入口 `run-p03-long-single.sh 131072 flash-float`，但优先将实际 64K 优化引擎（P02 多微批/P01）接入后再跑 128K。封存：arm.log、verified.json 与 SHA（本地记录 `benchmarks/wsl-baseline/p03-long-65536-flash-float-20261216T174503Z-iXQCbY/checkpoint.sha256`）。

### 检查点 310 · P02 层 38–39 多微批在线后缀裁剪（512/600/1024）三臂逐位通过

隔离树 `p02-multilayer-multibatch` 在固定原版之上实现默认关闭的 `INFERSSD_P02_MULTI_LAYERS=1`，支持单微批与任意多微批连续预填（`n_tokens>=2`、单序列因果、`pos`/`batch_idx` 连续、仅末位 logits 或全无输出）。每批在线决定尾窗，不预知请求终点：

- 层 38：`raw=min(U,257)`、`query=min(U,129)`；HC/Attention/FFN 仅计算末 `min(U,129)` 行。
- 层 39：有输出批 `raw=min(U,129)`、完整 Attention 2 行（`split_shared` 精确 2 行共享 + 1 行 routed FFN）；无输出批只写末 `min(U,129)` 行原始 KV（新增 `build_raw_write_v41`），跳过层 39 Attention/FFN。
- 层 0–37 全宽不变；`res->dsv41_raw_prefix_end = max(0, pos[n-1]-128)`；移除 `is_single_ubatch()` 准入限制；`build_attention_v41` 的 `final_query_only` 宽度断言放宽为 `query_rows>=1 && <=full_rows`。旧单层路径（`trim_final`）保留。
- 补丁：`p02-multilayer-multiubatch.patch`（相对固定原版，13 文件 +756/−124，SHA-256 `93162533929833567b3e17ce7ce5edd6402e02f03dc9b6b70dafef978f88654e`）、`p02-multilayer-multiubatch-incremental.patch`（相对 `p02-multilayer-engine`，2 文件 +92/−27，SHA-256 `ee7bd6d9f74aeb999ee6cccf24cbe6859459bd3a0f563cd68a1549d62dff5eec`），均通过 `git apply --check --whitespace=error-all`。

三档真实权重三臂（全 CPU、`-fa on`、8 线程、关图复用、零缓存零预取；`run-p02-multilayer-multiubatch.sh {512|600|1024}`，fixed-base=固定原版 / multi-off=候选默认 / multi-on=多层裁剪）：

| tokens×chunks | Prefill 读量 fixed=off → on | 降幅 | Prefill ms（fixed / off / on） | on 对 off | Decode ms（fixed / off / on） |
|---|---:|---:|---|---:|---|
| 512×1 | 51,215,253,504 → 49,313,263,616 B | −3.714% | 74,484.345 / 71,916.713 / 68,994.263 | −4.06% | 893.758 / 881.281 / 880.620 |
| 600×2（512+88） | 79,060,738,048 → 76,226,875,392 B | −3.584% | 87,913.596 / 89,837.583 / 86,094.257 | −4.17% | 882.772 / 880.420 / 879.249 |
| 1024×2（512+512） | 92,721,778,688 → 89,351,581,696 B | −3.634% | 149,531.592 / 148,822.521 / 143,257.291 | −3.74% | 887.126 / 883.430 / 887.164 |

- 正确性（三档一致）：三臂 8 个文件（`prefill.f32/prefill.state/decode.f32/decode.state/restored.f32/restored.state/last-route.i32/last-weights.f32`）全部逐位一致；宽度门控全过：层 38 `q-38=129`、`kv-38=257`、`attn_out_raw/ffn_shexp/ffn_moe_out/topk/weights=129`；层 39 有输出块 `q-39=129`、`kv-39=129`、`attn_out_raw-39/ffn_shexp-39=2`、`ffn_moe_out/topk/weights-39=1`，无输出块仅 `kv-39=129`（1024 multi-on 事件表 21 条，块 1 只有层 38 与 `kv-39`）。
- 逐层读量：层 0–37 三档三臂完全一致。层 38：512 `1,218,207,744→704,901,120`（−42.13%）；600 `[1,218,207,744, 789,168,128]→[704,901,120, 789,168,128]`（尾块 88 行 <129 不裁剪）；1024 `[1,218,207,744, 1,103,290,368]→[704,901,120, 804,478,976]`（−42.13% / −27.09%，路由差异使两块读量不同）。层 39：512 `1,443,495,936→54,812,672`（−96.20%）；600 `[1,443,495,936, 931,868,672]→[54,808,576]`（块 1 无 MoE 读）；1024 `[1,443,495,936,1,169,403,904]→[54,820,864]`（块 1 无 MoE 读）。
- 说明：单次顺序运行、未做 ABBA；Decode 不变（仅 Prefill 裁剪）；仍限全 CPU 构建（`model.n_gpu_layers()==0`）。下一步按 `agents/wave-06/p02-request-level-20-39-plan.md` 推进请求级 20–39 行域裁剪与 CUDA/hybrid 路径。
- 封存：512（本地记录 `benchmarks/wsl-baseline/p02-multilayer-multiubatch-512-20261216T182954Z-sb09H6/checkpoint.sha256`） · 600（本地记录 `benchmarks/wsl-baseline/p02-multilayer-multiubatch-600-20261216T183349Z-IBHZp1/checkpoint.sha256`） · 1024（本地记录 `benchmarks/wsl-baseline/p02-multilayer-multiubatch-1024-20261216T183835Z-3nuUEC/checkpoint.sha256`）（SHA-256 `94b248483f2b5cf7663b0c5619e84a3c511c6c190a5fe277f773c461baeb6533`）


### 检查点 311 · P02 请求级 20–39 层行域裁剪（512/600/1024）三臂逐位通过，读量 −5.08%～−10.54%

隔离树 `p02-request-tail`（由检查点 310 的 `p02-multilayer-multibatch` 复制）实现默认关闭的 `INFERSSD_P02_REQUEST_LAYERS=20`（允许 20..39，与 `INFERSSD_P02_MULTI_LAYERS` / `INFERSSD_P02_FINAL_QUERY` 互斥）。服务端每批通过 `llama_ssd_prefill_begin_batch(ctx, n_prompt, n_prompt - n_slot_start, n)` 传入请求终点 L，图构建按 `complete[39]=2`、`raw[l]=complete[l]+127`、`complete[l-1]=raw[l]`（`n_swa=128`，`complete[20]=2415`、`raw[20]=2542`）逐层推导行域宽度；当前微批位置 `[p0, p0+U)` 只计算各层行域的后缀 `count(w)=clamp(p0+U-max(p0,L-w),0,U)`。

- 层 20（`req_first`）：输入整批 U 行，对完整 U 行计算 HC/attn_norm，并用完整 norm 显式发布共享主 KV、index K 与压缩器状态（`skip_owner_publish=true` 避免重复发布）；随后按本层 `Rw/Qw` 走后缀 attention 或 raw-only。
- 层 21–39：输入行数 = 上一层 `raw` 的行域；`Qw==0 && Rw>0` 时用 `build_raw_write_v41` 只写末 Rw 行原始 KV 并提前结束（后续层行域严格更小，层 36 块 1 甚至 `Rw==0` 直接结束）；`Qw>0` 时用 `full_norm=norm_tail[Rw]`、查询为后缀 `Qw` 行调用 `build_attention_v41`，注意力后 residual/comb 与 post/attn_pre 切到后 Qw 行。
- 层 39 恒 `split_shared`：共享/attention/HC 在 Qw 行（`Qw=2` 为 full-projection 路径），routed FFN/输出取末 1 行；`n_outputs==0` 时输出头前把 `inpL/pre_mix` 切到末 1 行 dummy，不拷 logits。
- 索引链：索引源层 20/24/28/32/36 记录 `top_k_rows[il]`；读者层若 `top_k_rows[source] != query_rows` 则对 mask 取后缀列（绝对位置锚定批末）；`build_indexer_mask` 支持 `raw_idxs_override`（`final_query_only` 时 `history.mask`/`visible`/`qr`/`raw_idxs` 均切尾 Qw）；层 20 记录 `candidate_rows`，候选消费者按 `(candidate_rows-nt)+i0` 偏移读取 `candidate_blocks`。
- 准入：仅全 CPU（`model.n_gpu_layers()==0`）、关图复用、单序列连续因果文本预填、`n_tokens>=2`、输出仅末位（`n_outputs==1` 且末批）或全无输出；请求中途请求 logits 的批回退普通路径；中间批不设置 `dsv41_raw_prefix_end`（末批才设 `max(0,pos[n-1]-128)`）且不支持中间批快照；全宽回退/不支持路径保留原基线。
- 补丁：`p02-request-tail.patch`（相对固定原版，13 文件 +898/−112，SHA-256 `b963b4af87aecb36a8e6137898a7f42959c4626cc2f28462852fddc582f7064f`）、`p02-request-tail-incremental.patch`（相对 `p02-multilayer-multibatch`，4 文件 +209/−18，SHA-256 `059d0d4458f1c6d849bd02dd2126c40ab38686dbc5c98748dba0e2b566449b73`），均通过 `git apply --check --whitespace=error-all`；`export-p02-request-tail-patch.sh` 可复现导出。设计说明见 `agents/wave-06/p02-request-tail-design.md`。
- 已验证 CPU 库快照：`benchmarks/wsl-baseline/p02-request-tail-lib-cpu311/`（`SHA256SUMS`：`libllama.so.0.0.0` `5933d191…`、`libggml.so.0.10.0` `5f86a02a…`、`libggml-cpu.so.0.10.0` `ed28c381…`、`libggml-base.so.0.10.0` `6cf579ac…`）。

三档真实权重三臂（全 CPU、`-fa on`、8 线程、关图复用、零缓存零预取；`run-p02-request-tail.sh {512|600|1024}`，fixed-base=固定原版 / request-off=候选默认 / request-on=请求级 20–39 裁剪）：

| tokens×chunks | Prefill 读量 fixed=off → on | 降幅 | Prefill ms（fixed / off / on） | on 对 off | on 对 fixed | Decode ms（fixed / off / on） |
|---|---:|---:|---|---:|---:|---|
| 512×1 | 51,215,253,504 → 48,608,387,072 B | −5.090% | 74,915.061 / 71,276.936 / 67,950.388 | −4.67% | −9.30% | 863.785 / 867.876 / 865.701 |
| 600×2（512+88） | 79,060,738,048 → 75,046,998,016 B | −5.077% | 96,251.132 / 88,060.386 / 81,566.642 | −7.37% | −15.26% | 877.383 / 903.971 / 876.650 |
| 1024×2（512+512） | 92,721,778,688 → 82,950,717,440 B | −10.538% | 148,854.009 / 148,636.036 / 132,083.000 | −11.14% | −11.27% | 885.902 / 874.696 / 882.261 |

- 正确性（三档一致，`task_gate=true`）：三臂 8 文件（`prefill.f32/prefill.state/decode.f32/decode.state/restored.f32/restored.state/last-route.i32/last-weights.f32`）全部逐位一致；事件序列与按公式推导的期望完全一致且顺序正确（512 42 条、600 78 条、1024 63 条，`first_mismatch=null`）。
- 观测宽度（request-on）：
  - 512：层 20/24/32/34 全宽 512；层 36 `q=383, kv=510, attn/ffn=383`；层 38 `q=129, kv=256`；层 39 `q=129`（full projection）`kv=129, attn/shexp=2, topk/weights/moe=1`。
  - 600：层 20/24/32 两块均全宽（512/88）；层 36 `q=[295,88], kv=[422,88]`；层 38 `q=[41,88], kv=[168,88]`；层 39 块 1 raw-only（仅 `kv=41`，无 attention/FFN 事件），块 2 `q=88（full projection）, kv=88, attn=2, shexp=2, moe/topk/weights=1`。
  - 1024：层 20/24 两块全宽；层 32 块 1 `q=379, kv=506`、块 2 全宽 512；层 36 块 1 `Qw=0,Rw=0`（整层跳过，无事件），块 2 `q=383, kv=510`；层 38/39 仅块 2 有事件（层 38 `q=129,kv=256`；层 39 `q=129,kv=129,attn/shexp=2,moe=1`）。
- 逐层读量（fixed/off 一致；on 对基线）：全宽层逐层相同（512/600：层 0–34，35 层；1024：遥测可用全宽层 0–30 与 0/19/20/24 等一致，裁剪自层 31 起、观测到的层 32 起）。
  - 512：层 35 `1,394,388,992→1,379,069,952`（−1.10%）；层 36 `1,141,583,872→865,771,520`（−24.16%）；层 38 `1,218,207,744→704,901,120`（−42.14%）；层 39 `1,443,495,936→54,812,672`（−96.20%）。
  - 600：层 35 `2,137,571,328→1,930,723,328`（−9.68%）；层 36 `1,693,233,152→1,325,494,272`（−21.72%）；层 38 `2,007,375,872→1,394,462,720`（−30.53%）；层 39 `2,375,364,608→54,808,576`（−97.69%）。
  - 1024：层 32 `3,170,250,752→2,896,175,104`（−8.65%）；层 34 `3,161,038,848→2,357,096,448`（−25.43%）；层 35 `2,467,028,992→1,064,976,384`（−56.83%）；层 36 `1,923,080,192→658,923,520`（−65.74%）；层 38 `2,321,498,112→804,478,976`（−65.35%）；层 39 `2,612,899,840→54,820,864`（−97.90%）。
- 说明与局限：单次顺序运行、未做 ABBA；Decode 不变（仅影响 Prefill）；请求级模式当前仍限全 CPU 构建（`model.n_gpu_layers()==0`），CUDA/hybrid 路径待在 `p02-request-hybrid` 副本放行 GPU 并实测；中间批快照不支持；请求中途非末位 logits 回退普通路径（已裁剪状态上的回退完整性未作为正式用例）；候选过滤路径（`n_comp > 16384`，32K+）已做行域偏移但未实测；首版固定稠密 FA（`GGML_FA_SPARSE_IDX=0`），稀疏索引 I32 路径已切片未实测；`Qw39=1` 边界（末块仅 1 token 或 L-2/L-1 被批边界拆开）可运行但预期非逐位；测试长度均满足 `Qw39∈{0,2}`。
- 封存：512（本地记录 `benchmarks/wsl-baseline/p02-request-tail-512-20261216T191233Z-nGjtdi/checkpoint.sha256`）（61 条，清单 SHA-256 `41e61577190edcdde63a03ca4f86fbde66660d3b86d5e080993183d23f598b54`） · 600（本地记录 `benchmarks/wsl-baseline/p02-request-tail-600-20261216T191637Z-f3r8zT/checkpoint.sha256`）（61 条，清单 SHA-256 `e26d3ce27b8683cdcea27274e15e1cbcdf7cfe2659121f4b68b2265fe5accce5`） · 1024（本地记录 `benchmarks/wsl-baseline/p02-request-tail-1024-20261216T192114Z-s1CKPp/checkpoint.sha256`）（61 条，清单 SHA-256 `5bc02981e855adc7dd53178a179df8e4645a0ca06b13cb10a3148aa17d96ebbd`）。
- 下一步：在独立副本 `p02-request-hybrid` 增加默认关闭的 `INFERSSD_P02_REQUEST_GPU=1` 放行条件（`model.n_gpu_layers()==0 || req_gpu`）并构建 CUDA 混合服务，先 2K 检索冒烟（baseline / request-off / request-on 内容与逐位对照），再做 8K/32K/64K 真实检索 Prefill 加速与质量对照；同时补 2048 CPU 三臂测试覆盖层 28 起的候选/多块裁剪。

### 检查点 312 · P02 请求级裁剪接入 CUDA 混合服务（2K 检索四臂）：读量 −22.5%、Prefill +28.2%、内容 4/4 一致

隔离副本 `p02-request-hybrid` 由 `p02-request-tail` 复制，新增默认关闭的 `INFERSSD_P02_REQUEST_GPU=1` 放行条件（与 `INFERSSD_P02_REQUEST_LAYERS=20`、`LLAMA_GRAPH_REUSE_DISABLE=1` 同用）。在仓库根用 `linux-cuda` 预设构建 CUDA 混合服务，两个构建坑已定位并写入 `build-p02-request-hybrid-cuda.sh`：(1) 从 `-S engine` 配置会丢失根预设的 `GGML_CUDA_SSD_VRAM_TIER=ON`/`LLAMA_SSD_STORE=ON`/`GGML_OPENMP=OFF`/RPATH，必须用根预设；(2) `gcc14-host` 的 sysroot 使 CMake 探测出 `glibc236-sysroot/usr/lib/x86_64-linux-gnu` 等隐式链接目录，其中 `libm.so` 链接脚本引用宿主不存在的 `/lib/x86_64-linux-gnu/libm.so.6`，需把 `CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES` 收敛为仅 CUDA 目录（与固定原版缓存一致）。

- 服务端集成修复：纯 greedy 请求默认启用 backend greedy argmax 采样（`llama_set_sampler` 把采样链接入图，`params.samplers` 非空），请求级准入门 `params.samplers.empty()` 会静默失败回退全宽（第一次 2K 运行遥测全为 512×40 周期证实）。新增 `server_request_tail_host_sampling()`：设置 `INFERSSD_P02_REQUEST_LAYERS` 时关闭 backend greedy 与 backend sampling、改走主机采样；未设置时行为不变。
- 补丁：`p02-request-hybrid.patch`（相对固定原版，15 文件 +910/−113，SHA-256 `254500c339f7c8c762310b4d3e80dc8d7a7df5cc57a79c5ef7ded3483f4f72ca`）、`p02-request-hybrid-incremental.patch`（相对 `p02-request-tail`，2 文件 +12/−2，SHA-256 `cf4d4120a39f10ac721b5d48ffe3274b7bcf784b11754e2875f1f22822295b52`），`git apply --check --whitespace=error-all` 通过；CUDA 产物 SHA 清单 `benchmarks/wsl-baseline/p02-request-hybrid-cuda.sha256`（`inferssd-server` `9961e52f…`、`libggml-cuda.so` `0afd7296…`、`libllama.so` `38d10b7d…`）。

任务：`retrieval2048`（prompt 2048、生成上限 48；flash-float、`-ngl 8` CUDA0、VRAM 预算 2048 MiB/384 槽、U=B=512、prefetch.depth=0、cache-ram 0、`--defer-experts`、无 warmup；顺序单次、各臂独立端口）。四臂：

| 臂 | 二进制/开关 | Prefill 读量 | Prefill ms | Prefill tok/s | Decode tok/s | 生成 tokens | 4 值内容 | 周期层数 |
|---|---|---:|---:|---:|---:|---:|---|---|
| A baseline | 固定原版 CUDA | 183.414 GB | 67,640.195 | 30.278 | 1.234 | 47 | 4/4 | 40,40,40,40 |
| B hybrid-off | 混合树默认 | 184.540 GB | 68,003.918 | 30.116 | 1.183 | 48 | 4/4 | 40,40,40,40 |
| C hybrid-on | +`REQUEST_LAYERS=20`、`REQUEST_GPU=1`、`LLAMA_GRAPH_REUSE_DISABLE=1` | **142.356 GB** | **53,267.520** | **38.447** | 1.257 | 47 | 4/4 | **27,31,35,40** |
| D hybrid-off-noreuse | 混合树默认 +`LLAMA_GRAPH_REUSE_DISABLE=1` | 183.741 GB | 68,270.777 | 29.998 | 1.219 | 48 | 4/4 | 40,40,40,40 |

- 主对照 C vs D（同二进制、同关图复用，仅开请求裁剪）：Prefill 读量 −22.52%、Prefill 时间 −21.98%（68.271→53.268 s）、Prefill tok/s +28.17%。C vs A（固定原版）：读量 −22.39%、时间 −21.25%、tok/s +26.98%。B vs A 读量 +0.61%、时间 +0.54%（噪声范围）；B 与 D 文本/token 逐位一致。
- 逐块行域（C 遥测 `ssd.prefill.layer` 有效周期 27+31+35+40=133 事件，另有 2×40 预热；与公式逐项一致）：块 1 层 0–22 全宽 512、23:498、24:371、25:244、26:117（层 27–39 跳过）；块 2 层 0–26 全宽、27:502、28:375、29:248、30:121（31–39 跳过）；块 3 层 0–30 全宽、31:506、32:379、33:252、34:125（35–39 跳过）；块 4 层 0–34 全宽、35:510、36:383、37:256、38:129、39:1（routed FFN 单行）。
- 逐层读量 B→C：层 0–23 在 ±3.5% 缓存/路由噪声内；层 24 −10.13%、25 −8.48%、26 −13.60%、27 −28.54%、28 −32.01%、29 −35.05%、30 −35.98%、31 −51.50%、32 −54.10%、33 −55.59%、34 −58.91%、35 −73.54%、36 −75.16%、37 −75.37%、38 −76.73%、39 −98.97%。
- 正确性：四臂 4 个检索值内容全部正确（`content_correct=4/4`），SSE 输出与计分文本一致；A 与 C 的 47-token 序列逐 token 相同（无末尾句点，`correct=3/4`），B 与 D 的 48-token 序列逐 token 相同（末尾多一个 `.`，`correct=2/4`）；C 与 B/D 仅差末尾可选句点/EOS 1 个 token，全部数值相同；严格格式四臂均 false。Decode tok/s 单次测量（1.18–1.26）有 ±3% 漂移，本实验不归因。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-2k-20261216T200840Z-gMbGJg/`（`pair-BC.json`、`pair-BD.json`；各臂 run 目录 `cuda-retrieval2048-20261216T200840Z-oGmWUb`(A)、`…201034Z-M5c0HA`(B)、`…201230Z-fyE26Z`(C)、`…201409Z-bmwxBz`(D)）。
- 下一步：8K 四臂、32K/64K C vs D 实机长文对照，并补 CPU 2048 三臂覆盖候选路径。

### 检查点 313 · P02 请求级裁剪 CUDA 混合 8K 检索四臂：Prefill 读量 −47.0%、时间 −45.0%、tok/s +81.9%，48 token 逐 token 一致

任务 `retrieval8192`（flash-float、ngl 8 CUDA0、VRAM 2048 MiB/384 槽、U=B=512、prefetch.depth=0、cache-ram 0、`--defer-experts`、无 warmup；四臂顺序单次，端口 18410–18413）。臂定义同检查点 312（A=固定原版、B=混合树默认、D=混合树默认+关图复用、C=混合树+请求裁剪+关图复用+主机采样）。

| 臂 | Prefill 读量 | Prefill ms | Prefill tok/s | Decode tok/s | 生成 tokens | 内容正确 | 周期层数 |
|---|---:|---:|---:|---:|---:|---|---|
| A baseline | 619.371 GB | 234,350.1 | 34.96 | 1.190 | 48 | 4/4 | 16×40 |
| B hybrid-off | 620.005 GB | 234,554.1 | 34.93 | 1.135 | 48 | 4/4 | 16×40 |
| D hybrid-off-noreuse | 618.772 GB | 233,899.7 | 35.02 | 1.148 | 48 | 4/4 | 16×40 |
| C hybrid-on | **327.800 GB** | **128,607.0** | **63.70** | 1.252 | 48 | 4/4 | 11×20 + 23,27,31,35,40 |

- 主对照 C vs D：Prefill 读量 618.772→327.800 GB（−47.02%）、Prefill 233.900→128.607 s（−45.02%）、35.02→63.70 tok/s（+81.87%）；C vs B：−47.13% / −45.17% / +82.38%；C vs A：−47.08% / −45.12% / +82.22%。B vs A 读量 −0.10%、时间 +0.09%（在噪声内）。
- 正确性：四臂 `content_correct=4/4`，且四臂 48-token 输出序列与文本**逐位完全一致**（`text_equal=true`、`token_ids_equal=true`；末尾 `\n662` 截断形式与先前固定基线一致，严格格式 0/4 属既有模型行为）。
- 周期与行域：C 16 个 Prefill 周期的层事件数 [20×11, 23, 27, 31, 35, 40] 与公式逐项一致（L=8192、U=512：前 11 块的层 20 行域起点 ≥ 批末，层 20–39 全部无 MoE 事件；尾 5 块逐层出现后缀行域，如末块 35:510、36:383、37:256、38:129、39:1）。合计 20×11+23+27+31+35+40=376 事件（另预热 80），D 为 16×40=640 事件。
- 逐层读量 D→C：层 0–19 在 ±3.6% 噪声内（多数 <1%）；层 20 −68.45%、21 −68.50%、22 −70.64%、23 −74.83%、24 −74.79%、25 −75.32%、26 −76.68%、27 −80.30%、28 −81.75%、29 −83.73%、30 −83.28%、31 −88.10%、32 −87.73%、33 −87.71%、34 −88.14%、35 −92.36%、36 −91.67%、37 −92.08%、38 −93.50%、39 −99.69%。
- 解读：8K 时 20–39 层尾窗（最大 2415 行）仅占 8192 的 29.5%，且多数块整段跳过 20–39 层，因此读量降幅从 2K 的 22.5% 扩大到 47.0%；前 20 层保持不变（±噪声）。Decode 未受请求裁剪影响（1.148 vs 1.252 属单次漂移，不归因）。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-8192-20261216T201912Z-HthIsx/`（`pair-DC.json`；A `cuda-retrieval8192-20261216T203136Z-JukfGi`、B `…202651Z-HavAry`、D `…202206Z-A7tpWI`、C `…201912Z-7uuAnz`）。
- 下一步：32K、64K 检索 C vs D 配对实机验证（32K 已启动）。

### 检查点 314 · P02 请求级裁剪 CUDA 混合 32K 检索 C vs D：Prefill 读量 −54.1%、时间 −53.1%、tok/s +113%，待补候选路径数值核验

任务 `retrieval32768`（flash-float、ngl 8 CUDA0、VRAM 2048 MiB/384 槽、U=B=512、prefetch.depth=0、无 warmup；C=请求裁剪+关图复用+主机采样，D=同二进制默认+关图复用）。

| 臂 | Prefill 读量 | Prefill ms | Prefill tok/s | Decode tok/s | Decode 读量 | 生成 tokens | 检索（content_correct / values_present） |
|---|---:|---:|---:|---:|---:|---:|---|
| D hybrid-off-noreuse | 2,431.578 GB | 965,783.7 | 33.93 | 1.121 | 53.266 GB | 48 | 4/4（文本含正确 QX 键值对，但结尾多一句指令） |
| C hybrid-on | **1,116.016 GB** | **453,412.6** | **72.27** | 1.208 | 29.686 GB | 32 | **0/4**，values_present 4/4（文本 `" 662141, 322526, 207855, 295046\nFinal answer: 662141|322526|207855|295046"`） |

- 性能：C vs D Prefill 读量 2,431.58→1,116.02 GB（−54.10%）、Prefill 965.784→453.413 s（−53.05%）、33.93→72.27 tok/s（+113.0%）；墙钟 ~993 s→480 s。
- 周期与行域：C 64 个 Prefill 周期层数 `[20×59, 23, 27, 31, 35, 40]` 与公式逐项完全一致（L=32768、U=512：前 59 块仅层 0–19 有 MoE 事件，层 20–39 整段跳过；尾 5 块逐层后缀，如尾块 35:510、36:383、37:256、38:129、39:1）；D 为 64×40。公式准确。
- 正确性待办：32K 是层 20–39（HCA ratio=1）`n_comp > 16384` 触发 indexer 候选块路径（`candidate_source_layer=20`、2048 块×8）的首个长度档；C 输出四个检索值全部存在且顺序正确（values_present 4/4、内容语义正确），但未按 `QX-17=... / Output:` 格式输出并在 32 token EOS（content_correct 0），D 为 48 token（content_correct 4）。此前固定原版 32K 两次运行也出现过两种格式漂移（`… Output:` 与裸值+QX 行），故不能仅凭单次输出判定回归；但候选路径此前未实测，须用降低候选阈值（`TOPK_BLOCKS=32`、阈值 256）的 CPU 隔离副本对 request-off / request-on 做逐位对照，验证候选行偏移与后缀对齐无 bug 后再下结论。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-32768-20261216T203654Z-xR4bdA/`（`pair-DC.json`；C `cuda-retrieval32768-20261216T203654Z-e6fmsP`、D `…204503Z-DBtdaI`）。
- 下一步：候选路径 CPU 降阈值逐位验证 → 64K/C vs D 实机（若候选验证通过）。

### 检查点 315 · 候选块路径探针证实（512 逐位）、1024 CPU 逐位与 32K 输出漂移归因

- 隔离树 `p02-request-candtest` = `p02-request-tail` + `DSV41_CANDIDATE_TOPK_BLOCKS` 2048→32（阈值 `n_comp>32*8=256`，使 512/1024/2418 也触发层 20–39 的候选块路径）+ 仅测试树的 stderr 探针（`[candtest] build/pick/reader`，`deepseek41.cpp`）。注意低阈值下 32 块=256 候选位置 < `n_top_k=512`，属于“布线+行偏移”等价性测试而非生产 2048 块选择的完全复刻；生产 2048×8=16384 候选 ≥ 512。
- **512 逐位 + 探针证实候选路径执行**（`benchmarks/wsl-baseline/p02-candtest-512-20261216T211335Z-OZh9Zo/`）：request-off / request-on(20) 8 文件 SHA-256 全部一致，`task_gate=true`（events 42/42）。探针：块 1 层 20 `n_comp=512 n_top_k=512 nt=512`，`pick il=20 blocks=512 rows=512`（candidate_blocks 32×512）；层 24/28/32/36 读者 `cand_row=0 blocks_ne0=32 blocks_ne1=512`；其中 **request-on 层 36 行域 nt=383，读者 `cand_row=129 rows=383`**，即 `candidate_rows - nt + i0` 的 partial 行对齐在候选路径上真实执行且与全宽请求 offset 逐位一致。块 2 `n_comp=1024`；Decode 步层 20 `nt=1`、pick 1 行，读者 24–36 `rows=1 cand_row=0`。
- **1024 CPU 逐位**（`benchmarks/wsl-baseline/p02-candtest-1024-20261216T210519Z-Ohsw6t/`，无探针构建）：request-off / request-on 8 文件逐位一致（`task_gate=true`；events 84/63：off 层 20–39 每层 512+512+1，on 行域裁剪 84→63 条）。Prefill ms 148,962.8 → 132,096.7。
- **2418 边界逐位通过**（`benchmarks/wsl-baseline/p02-candtest-2418-20261216T212156Z-Z79uor/`，probe 改 `cp.n_ctx=max(2048,total+1)`）：request-off / request-on 8 文件 SHA-256 全部一致（`task_gate=true`；events 210/119；Prefill ms 359,043.7→271,531.4，Decode 860.6→858.3）。探针覆盖 partial 源与极窄消费者：块 1 层 20 源 `n_comp=512 nt=509`（起点 3，`complete[20]=2415<2418`）、pick 509 行，层 24 `nt=1` 读者 `cand_row=508 rows=1 blocks_ne1=509`；块 2 层 28 `nt=5 cand_row=507`；块 3 层 32 `nt=9 cand_row=503`；块 4 层 36 `nt=13 cand_row=499`；块 5（370 行尾批）层 20 源 `n_comp=2560 nt=370`、各读者 370 行 `cand_row=0`；Decode nt=1。首轮 `…211618Z-D95fdz` 因 probe `cp.n_ctx=2048` 硬编码在 370 行尾批失败（非算法问题）。备注：本次外层后台命令触发了 600 s 工具超时，但 probe 子进程已自行跑完（stdout `total=2418 chunks=5`、12 产物齐全、stderr 无错），`request-on.exit` 按输出完整性补记为 0，随后 `verify-candtest-dir.py` 逐文件哈希比对通过。
- **32K C 输出漂移归因**：固定原版 32K 的两次运行本身已出现两种输出形态：`cuda-retrieval32768-20261216T154540Z-5CMdjZ`（48 token，content 4，文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046. Output: 662141|322526|207855|295046."`，token 前缀 `[1646,58,15,1002,31,28763,9926,14,1646,58,15,2012,…]`）与 `…152316Z-FUx7um`（48 token，content 4，文本 `" 662141, 322526, 207855, 295046\nQX-17=…"`，token 前缀 `[223,28763,9926,14,223,18462,25423,14,223,13423,30590,14,…]`）。检查点 314 的 D 臂 token 前缀与前者逐 token 相同、C 臂前缀与后者相同（首 12 token 一致），即 **C/D 的首 token 分歧落在原生基线自身跨运行的两种输出形态之内**；叠加候选路径 CPU 逐位通过，可判定 C 的格式漂移不是 P02 行域裁剪引入的新失败模式。原生 32K+ 跨运行不确定性的根因（候选 `top_k` / indexer 数值或 GPU 调度）列为待研究项，不阻塞 64K。
- 下一步：64K C vs D 实机已启动（`P02_BASE_PORT=18430 P02_ARM_TIMEOUT=3600`，C 先 D 后，任务 `本地作业`），结果见检查点 316。

### 检查点 316 · P02 请求级裁剪 CUDA 64K 检索：Prefill 1,888.9→897.8 s（−52.47%）、34.70→73.00 tok/s（+110.4%），33 token 与 D/原版逐位一致（content 4/4）

- 运行：`retrieval65536`，C-hybrid-on（同检查点 312–314 配置：flash-float、ngl 8 CUDA0、VRAM 2048 MiB/384 槽、U=B=512、prefetch.depth=0、`INFERSSD_P02_REQUEST_LAYERS=20`、`INFERSSD_P02_REQUEST_GPU=1`、关图复用、主机采样），run 目录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261216T213258Z-XQisCk`。
- **C 臂结果**：`tokens_evaluated=65536`，Prefill `prompt_ms=897,765.758` → **72.999 tok/s**；`tokens_predicted=33`（EOS），Decode `predicted_ms=33,183.2` → 0.9945 tok/s；检索评分 `content_correct=4/4`（`values_present` 四项全 true），`correct=0`/`format_ok=false`（文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`，33 token 后 EOS，缺 `Copy…Output:` 格式句；四个键值全对）。
- 周期与行域：128 个真实 Prefill 周期，层数分布 `123×20, 23, 27, 31, 35, 40`，与请求裁剪公式逐项一致（前 123 块仅层 0–19 有 MoE 事件；尾 5 块逐层后缀，最后块含层 35:510/36:383/37:256/38:129/39:1 等）。另有 2 个 len=40 nt=1 的 warm/prepare 周期（与 32K 相同）。
- 读量：Prefill 合计 **2,153.990 GB**（层 0–19 = 2,093.788 GB，占 97.2%；层 20–39 = 60.202 GB，候选与尾部行域）；Decode 1,280 条 `ssd.place.layer` 事件合计 **34.869 GB**（32 token 平均 1.090 GB/token，层 0–39 各 32 次）。
- 对比 32K C（453.413 s / 72.27 tok/s）：64K 的 Prefill 吞吐几乎不变（72.999 tok/s），读量 1,116.016→2,153.990 GB（×1.93，略低于 2× 因层 20–39 读量随裁剪省掉）；说明请求裁剪下 64K Prefill 仍由层 0–19 逐 token 线性主导。Decode 0.9945 vs 32K 1.208 tok/s（64K 注意力/候选检索成本上升）。
- **D 臂结果**（`cuda-retrieval65536-20261216T214837Z-oV2K1m`，同二进制关裁剪关图复用）：Prefill 读量 **4,754.507 GB**、`prefill_ms=1,888,885.5` → **34.696 tok/s**；Decode 35.076 GB、1.0122 tok/s；33 token，`content_correct=4/4`。周期 128×40。
- **C vs D**：Prefill 读量 4,754.507→2,153.990 GB（**−54.70%**）、Prefill 1,888.886→897.766 s（**−52.47%**）、34.696→72.999 tok/s（**+110.40%**，2.10×）；Decode 35.076→34.869 GB（−0.59%）、1.0122→0.9945 tok/s（−1.75%）。
- **正确性**：C 与 D **33 token 序列与文本逐位完全一致**（`text_equal=true`、`token_ids_equal=true`、`text_matches_score=true`），双方 `content_correct=4/4`（文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`）；且与 64K 固定原版基线 `cuda-retrieval65536-20261216T174503Z-2mz3NW`（1,943.3 s / 33.724 tok/s / 同样 33 token 文本）完全相同，说明 64K 下 P02 请求裁剪保持 token 级精确，且 64K 原生基线输出是确定的。
- 对固定原版基线：Prefill 1,943.304→897.766 s（−53.80%）、33.724→72.999 tok/s（+116.46%），读量 4,754.507 vs 固定原版未记录同口径（D 为同二进制同配置对照）。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-65536-20261216T213258Z-qaMe9N/pair-DC.json`；下一步：128K C 臂已启动（`P02_BASE_PORT=18450 P02_ARM_TIMEOUT=7200`，任务 `本地作业`，C-hybrid-on 单臂；D 128K 原版预计 >2 h，看时间与价值再决定是否用早停阈值）。

### 检查点 317 · P02 请求级裁剪 CUDA 128K 检索首次完整跑通：Prefill 1,776.45 s / 73.783 tok/s、content 4/4、48 token

- 运行 `retrieval131072` C-hybrid-on（flash-float、ngl 8 CUDA0、VRAM 2048 MiB/384 槽、U=B=512、prefetch.depth=0、请求裁剪 20–39、`INFERSSD_P02_REQUEST_GPU=1`、关图复用、主机采样），run `cuda-retrieval131072-20261216T222118Z-x1Rew3`；臂超时 7200 s，实际约 1,817 s（~30.3 min）完成并退出。**首次对 128K 上下文完成全模型 Prefill 并生成连续文本。**
- 结果：`tokens_evaluated=131072`；`prompt_ms=1,776,454.92` → **73.783 tok/s**；`tokens_predicted=48`（`stop_type=limit`，未 EOS），`predicted_ms=58,031.1` → 0.8271 tok/s；检索评分 `content_correct=4/4`（`values_present` 四项全 true），`correct=2`、`format_ok=false`；文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046\n662141|322526|207855|322"`（48 token 上限截断于最后数值末位）。
- 周期：256 个真实 Prefill 周期，层数分布 `251×20 + 23,27,31,35,40`，与请求裁剪公式逐项一致（`verify` 公式 ub=512，`cycles_ok=true`）；warm cycles 2。行域裁剪结构与 64K 相同（尾 5 块逐层后缀）。
- 读量：Prefill 合计 **4,216.882 GB**（层 0–19 = 4,159.049 GB，占 98.6%；层 20–39 = 57.833 GB）；Decode 1,880 条 `ssd.place.layer` 事件合计 47.508 GB（48 token 平均 0.99 GB/token）。
- 对比：64K C 72.999 → 128K C 73.783 tok/s（吞吐基本持平，符合层 0–19 线性主导模型）；原生固定 128K 基线此前从未在时限内完成（两次尝试：一次早期停、一次到 88,605 token、约 0.337 tok/s、>207 min），C-hybrid-on 将 128K Prefill 压缩到 ~29.6 min 并保持 4/4 内容正确。Decode 0.8271 tok/s（64K 为 0.9945；上下文加倍的注意力/候选成本）。
- 局限：128K 无同二进制 D 对照（D 预计 >1 h，暂未跑）；与 64K 的 C≡D 逐位一致及原版一致性共同支持数值可信，但 128K 原生基线无完整成绩。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-131072-20261216T222118Z-jUcLCn/summary-C.json`。下一步：U=B=1024 宽微批实验（`run-p02-hybrid-ubatch.sh` + `p02-ubatch-plan.md`）。

### 检查点 318 · P02 × 宽微批 U=B=1024（最简 P01 G=1024）：8K +57.1%、32K +63.3%、64K +66.6% Prefill，输出与 U=512 逐位一致

- 目的与配置：利用现有引擎在同一物理微批内对专家并集只读一次/只上传一次的机制，把物理微批 U=B 从 512 提到 1024（等价 P01 固定 G=1024、无跨批租约的版本），不改引擎源码。C-hybrid-on 其余配置不变（flash-float、ngl 8 CUDA0、VRAM 2048 MiB/384 槽、depth=0、请求裁剪 20–39、关图复用）；`smoke-cpu.sh` 检索守卫允许 `batch:ub = 1024:1024`（保留 512:512）；新脚本 `run-p02-hybrid-ubatch.sh`；验证 `summarize-p02-hybrid-single.py RUN SIZE 1024`（周期公式 ub=1024）。
- **8K**（run `cuda-retrieval8192-20261216T225308Z-IZXV0J`，根 `p02-ub1024-8192-20261216T225307Z-Z25FhP`）：Prefill 读量 327.800→**202.030 GB（−38.37%）**，Prefill 128,607.0→**81,870.7 ms（−36.34%）**，63.70→**100.06 tok/s（+57.08%）**；Decode 1.252→1.215 tok/s（单 token，噪声内）；48 token，`content_correct=4/4`，**48 token 序列与文本与 C-512 逐位完全一致**（`text_equal` 对 8K C-512 同名文本）。周期 8 个 `[20×5, 23, 31, 40]`，`cycles_ok=true`。分层：层 0–19 269.633→161.946 GB（−39.94%），层 20–39 58.167→40.084 GB（−31.09%；尾窗变宽）。GPU 峰值 used 5756 MiB（free 2193）。
- **32K**（run `cuda-retrieval32768-20261216T225554Z-panACp`，根 `p02-ub1024-32768-20261216T225554Z-WJ7la9`）：Prefill 读量 1,116.016→**661.912 GB（−40.69%）**，Prefill 453,412.6→**277,671.9 ms（−38.76%）**，72.27→**118.01 tok/s（+63.29%）**；Decode 1.208→1.217 tok/s；48 token（limit），`content_correct=4/4`（values 全对），文本 `" 662141, 322526, 207855, 295046\nQX-17: 662141\nQX-34: 322526\nQX-51: 207855\nQX-68: 295046"`（数值全对，格式属基线已有漂移形态，未做 C-512 逐位比对——C-512 为 32 token 提前 EOS）；周期 32 个 `[20×29, 23, 31, 40]`，`cycles_ok=true`；层 0–19 619.515 GB、层 20–39 42.397 GB。GPU 峰值 5778 MiB（free 2171）。
- 解释：U=B=1024 使每层专家并集覆盖两倍 token，冷读降约 4 成，与离线理想 G=1024 估计（8K 698.83→398.44 GB，−43%）量级相符；端到端 Prefill 加速 +57%～+63% 与读量降幅同步（时间 −36%～−39%），说明仍处读盘主导区。
- **64K**（run `cuda-retrieval65536-20261216T230144Z-PBSjOX`，根 `p02-ub1024-65536-20261216T230144Z-16ukRH`）：Prefill 读量 2,153.990→**1,256.216 GB（−41.68%）**，Prefill 897,765.8→**538,894.2 ms（−39.97%）**，72.999→**121.612 tok/s（+66.59%）**；Decode 0.9945→1.0288 tok/s（34.742 GB）；33 token（EOS），`content_correct=4/4`，**33 token 序列与文本与 C-512 逐位完全一致**（`text_equal=true`、`token_ids_equal=true`）；周期 64 个 `[20×61, 23, 31, 40]`，`cycles_ok=true`；层 0–19 1,216.067 GB、层 20–39 40.149 GB；GPU 峰值 used 5863 MiB（free 2329）。
- 待办：128K C-1024 运行中（端口 18530，超时 7200 s，任务 `本地作业`，预计 ~18 分钟）；若成功，将得到 128K Prefill ~120 tok/s 的完整实机成绩。GPU 峰值 ~5.86/8 GiB，U=2048 需先算内存预算（当前余 ~2.3 GiB，直接加倍大概率不够，可考虑降 VRAM 预算或减 ngl 后再试）。
- 证据：`p02-ub1024-8192-20261216T225307Z-Z25FhP/summary-C1024.json`、`p02-ub1024-32768-20261216T225554Z-WJ7la9/summary-C1024.json`、`p02-ub1024-65536-20261216T230144Z-16ukRH/summary-C1024.json`。

### 检查点 319 · 128K C-1024：Prefill 1,101.8 s / 118.961 tok/s（较 C-512 +61.2%），content 4/4，33 token EOS

- run `cuda-retrieval131072-20261216T231146Z-2uCRQd`，根 `p02-ub1024-131072-20261216T231145Z-Flmt5D`（C-hybrid-on、`-b 1024 -ub 1024`，其余同 317）：`tokens_evaluated=131072`；`prompt_ms=1,101,807.5` → **118.961 tok/s**；`tokens_predicted=33`（`stop_type=eos`），`predicted_ms=40,027.7` → 0.8244 tok/s；`content_correct=4/4`（`correct=0`、`format_ok=false`），文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`。
- 周期 128 个 `[20×125, 23, 31, 40]`，`cycles_ok=true`（ub=1024 公式）；Prefill 读量 **2,462.607 GB**（层 0–19 2,423.261 GB = 98.4%；层 20–39 39.346 GB）；Decode 34.404 GB；GPU 峰值 6017 MiB。
- 对比 128K C-512（1,776.45 s / 73.783 tok/s / 4,216.882 GB / 48 token limit / content 4）：读量 **−41.60%**、Prefill 时间 **−37.98%**、tok/s **+61.23%**；C-1024 在 token 31 前与 C-512 序列一致，随后以句点 EOS（C-512 续写到 48 token 上限），两者 content 均 4/4。
- 综合 64K/128K Prefill（同配置同任务）：

| 档 | 原版固定 | D（同二进制关裁剪） | C-512 请求裁剪 | C-1024 宽微批 |
|---|---:|---:|---:|---:|
| 64K | 33.724 tps / 1,943.3 s | 34.696 / 1,888.9 s | 72.999 / 897.8 s | **121.612 / 538.9 s** |
| 128K | 未完成（>207 min 仅 88,605 token） | 未跑（预计 >1 h） | 73.783 / 1,776.5 s | **118.961 / 1,101.8 s** |

- 64K 相对原版固定 Prefill：1,943.3→538.9 s（**3.61×**）；128K 首次完整 Prefill 全程约 18.4 min（+33 token 解码约 40 s，总 ~19.1 min）。
- 待办评估：U=2048 需显存峰值控制（当前 64K 5863 / 128K 6017 MiB，含桌面 ~1.3 GiB）；可先尝试降 VRAM 预算或先做 8K 试探，若 OOM 则记录为显存约束。
- 证据：`benchmarks/wsl-baseline/p02-ub1024-131072-20261216T231145Z-Flmt5D/summary-C1024.json`。

### 检查点 320 · P02 × 宽微批 U=B=2048：8K 151.2 / 32K 188.2 / 64K 193.4 / 128K 189.6 tok/s，Prefill 较原版最高 5.7×，content 4/4

- 配置：C-hybrid-on + `-b 2048 -ub 2048`（`smoke-cpu.sh` 守卫允许 2048:2048，VRAM 预算仍 2048 MiB；`run-p02-hybrid-ubatch.sh` 支持 `P02_UBATCH=2048` 与 `P02_VRAM_MIB`）。实验脚本 `p02-ubatch-plan.md` 更新；端口 18540/18550/18560/18570。
- **8K**（run `cuda-retrieval8192-20261216T233227Z-82EB6D`，根 `p02-ub2048-8192-20261216T233227Z-bh6RA9`）：Prefill 读量 202.030→**124.032 GB（−38.61%）**，Prefill 81.871→**54.190 s（−33.81%）**，100.06→**151.17 tok/s（+51.08%）**；相对 C-512（327.800 GB / 128.607 s / 63.70 tok/s）：读量 −62.16%、时间 −57.86%、tok/s **+137.3%（2.37×）**。48 token `content_correct=4/4`，**48 token 序列与文本与 C-512 逐位一致**；Decode 1.149 tok/s（48.489 GB）。周期 4 个 `[20, 20, 23, 40]`，`cycles_ok=true`（ub=2048 公式）；层 0–19 94.462 GB、层 20–39 29.570 GB；GPU 峰值 used 5744 MiB（与 U=1024 的 5756 近同，未显著上涨）。
- 观察：U=2048 在本机显存上可行（峰值 free ~2448 MiB），8K 仍在大幅减少读量（已较 512 少 62%）。相对 U=1024 的边际：读量 −38.6%、tps +51.1%（U=1024 相对 512 为 −38.4%、+57.1%）。
- **32K**（run `cuda-retrieval32768-20261216T233430Z-48eyc1`，根 `p02-ub2048-32768-20261216T233430Z-3M92OJ`）：Prefill 读量 661.912→**375.821 GB（−43.22%）**（相对 C-512 1,116.016 GB 为 **−66.33%**），Prefill 277.672→**174.091 s（−37.30%）**，118.01→**188.223 tok/s（+59.50%）**；相对 C-512 72.27 tok/s 为 **+160.4%（2.60×）**。48 token（limit），`content_correct=4/4`（values 全对），文本为基线已有形态 `" QX-17=… Copy their codes in this order. Only give the numbers, separated by |."`；Decode 1.1603 tok/s（53.181 GB，较 C-1024 1.2166 低约 4.6%，待复测确认是否噪声或大 ubatch 对 decode 的轻微影响）。周期 16 个 `[20×14, 23, 40]`，`cycles_ok=true`；层 0–19 345.017 GB、层 20–39 30.804 GB；GPU 峰值 5822 MiB。
- **64K**（run `cuda-retrieval65536-20261216T233835Z-BtGyIC`，根 `p02-ub2048-65536-20261216T233835Z-oO6erx`）：Prefill 读量 1,256.216→**704.892 GB（−43.89%）**（相对 C-512 2,153.990 GB 为 **−67.27%**，相对 D 4,754.507 GB 为 **−85.18%**），Prefill 538.894→**338.875 s（−37.12%）**，121.612→**193.393 tok/s（+59.02%）**；相对 C-512 72.999 tok/s 为 **+164.9%（2.65×）**，相对原版固定 33.724 为 **5.73×**。28 token（EOS），`content_correct=4/4`（`correct=3`、`format_ok=false`），文本 `" 662141, 322526, 207855, 295046\n662141|322526|207855|295046"`；**注意：U=2048 的 64K 输出与 U=512/1024 的 33 token 文本不同**（后者逐位一致），属更大 ubatch 改变浮点归约几何后的格式翻转，但四个值全部正确（4/4）。Decode 1.0235 tok/s（24.558 GB）。周期 32 个 `[20×30, 23, 40]`，`cycles_ok=true`；层 0–19 675.595 GB、层 20–39 29.297 GB；GPU 峰值 5870 MiB。
- **128K**（run `cuda-retrieval131072-20261216T234510Z-7erz8T`，根 `p02-ub2048-131072-20261216T234510Z-LuKhhB`）：Prefill 读量 2,462.607→**1,367.477 GB（−44.47%）**（相对 C-512 4,216.882 GB 为 **−67.57%**），Prefill 1,101,807.5→**691,413.7 ms（−37.24%）**，118.961→**189.571 tok/s（+59.36%）**；相对 C-512 73.783 为 **+156.9%**。33 token（EOS），`content_correct=4/4`，文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`，**token 序列与文本与 128K C-1024 逐位一致**；Decode 0.7787 tok/s（34.383 GB，较 C-1024 0.8244 低约 5.5%）。周期 64 个 `[20×62, 23, 40]`，`cycles_ok=true`；层 0–19 1,338.801 GB、层 20–39 28.676 GB；GPU 峰值 6030 MiB。
- 汇总（同配置同任务 Prefill tok/s；读量 GB）：

| 档 | D 关裁剪 | C-512 | C-1024 | C-2048 | 相对 D | 相对原版 |
|---|---:|---:|---:|---:|---:|---:|
| 8K | 35.02 | 63.70 (327.8) | 100.06 (202.0) | **151.17 (124.0)** | — | — |
| 32K | 33.93 | 72.27 (1116.0) | 118.01 (661.9) | **188.22 (375.8)** | 5.55× | — |
| 64K | 34.70 | 72.999 (2154.0) | 121.61 (1256.2) | **193.39 (704.9)** | 5.57× | **5.73×**（原版 33.724） |
| 128K | 未跑 | 73.783 (4216.9) | 118.96 (2462.6) | **189.57 (1367.5)** | — | 原版未完成（>207 min 仅 88,605 token） |

- 质量与 caveats：8K C-2048 与 C-512 48 token 逐位一致；128K C-2048 与 C-1024 33 token 逐位一致；32K content 4/4；**64K C-2048 为 28 token 的不同文本（四值全对，content 4/4），与 U=512/1024 的 33 token 版本不逐位一致**——说明 U=2048 在部分档位改变浮点归约几何使格式翻转，但答案值正确；U=512/1024 的 64K 输出与原生基线逐位一致这一强等价性在 U=2048 不再保证。
- 显存：峰值 8K 5744 / 32K 5822 / 64K 5870 / 128K 6030 MiB（桌面基线约 1305 MiB，余量 ~2.1–2.4 GiB）；MemAvailable 保持 ~24 GiB。
- 证据：`p02-ub2048-8192-20261216T233227Z-bh6RA9/summary-C2048.json`、`p02-ub2048-32768-20261216T233430Z-3M92OJ/summary-C2048.json`、`p02-ub2048-65536-20261216T233835Z-oO6erx/summary-C2048.json`、`p02-ub2048-131072-20261216T234510Z-LuKhhB/summary-C2048.json`。
- 下一步候选：评估 U=4096 是否可行（先看 2048 的 compute/graph 缓冲开销与显存余量，做 8K 试探）；整理可复现部署说明与解码瓶颈/3–5 tok/s 未达分析。

### 检查点 321 · P02 × 宽微批 U=B=4096：8K 176.26 tok/s（较 2048 +16.6%），显存峰值 5765 MiB；32K 进行中

- 配置：C-hybrid-on + `-b 4096 -ub 4096`（`smoke-cpu.sh` 守卫加 4096:4096:2048；`run-p02-hybrid-ubatch.sh` 支持 4096）。
- **8K**（run `cuda-retrieval8192-20261216T235849Z-NSLll7`，根 `p02-ub4096-8192-20261216T235849Z-hI0NfA`）：Prefill 读量 124.032→**82.364 GB（−33.60%）**，Prefill 54.190→**46.477 s（−14.24%）**，151.17→**176.26 tok/s（+16.59%）**；相对 C-512（327.800 GB / 63.70 tok/s）：读量 **−74.87%**、tok/s **+176.7%（2.77×）**。48 token，`content_correct=4/4`，文本与 C-512 相同（`" QX-17=662141, … Output: …\n662"`）；Decode 1.127 tok/s（48.463 GB）。周期 2 个 `[20, 40]`，`cycles_ok=true`；层 0–19 54.751 GB、层 20–39 27.613 GB；GPU 峰值 5765 MiB（未上涨）。
- 观察：边际收益递减（U=2048→4096：读量 −33.6% 但 tok/s 仅 +16.6%，说明 U=2048 后已逐渐离开纯读盘主导区，进入注意力/计算/同步占比上升段）。
- **32K**（run `cuda-retrieval32768-20261217T000045Z-3K7Vb6`，根 `p02-ub4096-32768-20261217T000045Z-cnjWby`）：Prefill 读量 375.821→**218.001 GB（−41.99%）**（相对 C-512 1,116.016 GB 为 **−80.47%**），Prefill 174.091→**145.616 s（−16.36%）**，188.22→**225.03 tok/s（+19.56%）**；相对 C-512 72.27 为 **3.11×**，相对 D 33.93 为 **6.63×**。46 token（EOS），`content_correct=4/4`（values 全对），文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046. Copy in order. Only give the numbers, separated by |."`；Decode 1.1417 tok/s（51.350 GB）。周期 8 个 `[20×7, 40]`，`cycles_ok=true`；层 0–19 188.930 GB、层 20–39 29.071 GB；GPU 峰值 5920 MiB。8K C-4096 的 token 序列与文本已确认与 C-512 逐位一致（ids/text equal true）。
- **64K**（run `cuda-retrieval65536-20261217T000417Z-zVyOWu`，根 `p02-ub4096-65536-20261217T000417Z-hCId9Y`）：Prefill 读量 704.892→**389.783 GB（−44.70%）**（相对 C-512 2,153.990 GB 为 **−81.90%**，相对 D 4,754.507 GB 为 **−91.80%**），Prefill 338.875→**306.547 s（−9.54%）**，193.393→**213.788 tok/s（+10.55%）**；相对 C-512 72.999 为 **2.93×**，相对原版固定 33.724 为 **6.34×**。33 token（EOS），`content_correct=4/4`，文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`，**与 C-512 的 33 token 序列/文本逐位一致**（`ids/text equal true`）；Decode 0.9870 tok/s（34.654 GB）。周期 16 个 `[20×15, 40]`，`cycles_ok=true`；层 0–19 362.154 GB、层 20–39 27.628 GB；GPU 峰值 5958 MiB。
- **128K**（run `cuda-retrieval131072-20261217T001014Z-SGOflt`，根 `p02-ub4096-131072-20261217T001014Z-dNbnvh`）：Prefill 读量 1,367.477→**740.636 GB（−45.84%）**（相对 C-512 4,216.882 GB 为 **−82.44%**），Prefill 691.414→**635.748 s（−8.05%）**，189.571→**206.170 tok/s（+8.75%）**；相对 C-512 73.783 为 **2.79×**。44 token（EOS），`content_correct=4/4`（`correct=3`），文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046\n662141|322526|207855|295046"`；Decode 0.8250 tok/s（44.274 GB）。周期 32 个 `[20×31, 40]`，`cycles_ok=true`；层 0–19 713.519 GB、层 20–39 27.117 GB；**GPU 峰值 6986 MiB（free ~1206，较 U=2048 的 6030 明显抬高，接近 8 GiB 上限）**。
- **U 档四长度 Prefill 汇总（tok/s；括号读量 GB）**：

| 档 | C-512 | C-1024 | C-2048 | C-4096 |
|---|---:|---:|---:|---:|
| 8K | 63.70 (327.8) | 100.06 (202.0) | 151.17 (124.0) | **176.26 (82.4)** |
| 32K | 72.27 (1116.0) | 118.01 (661.9) | 188.22 (375.8) | **225.03 (218.0)** |
| 64K | 72.999 (2154.0) | 121.61 (1256.2) | 193.39 (704.9) | **213.79 (389.8)** |
| 128K | 73.783 (4216.9) | 118.96 (2462.6) | 189.57 (1367.5) | **206.17 (740.6)** |

- 质量汇总：全部档位 `content_correct=4/4`。U=512/1024 在 64K 与原生基线 33 token 逐位一致；U=4096 在 8K/64K 与 C-512 逐位一致、128K 输出 44 token（与 U=2048 的 33 token 不同，content 4/4）；U=2048 在 64K 为 28 token 变体。U≥2048 不再保证 token 级逐位一致，仅保证检索答案四项正确。
- 推荐：默认用 **U=2048**（Prefill 189–194 tok/s，显存峰值 ≤6.03 GiB、余量足）；追求极限可用 **U=4096**（额外 +9%～+19%，但 128K 峰值 6.99 GiB、free ~1.2 GiB，风险较高）。
- 证据：`p02-ub4096-131072-20261217T001014Z-dNbnvh/summary-C4096.json`；四档全部 summary 位于各 `p02-ub*-{size}-*/summary-C*.json`。下一步：写可复现部署说明与解码瓶颈/3–5 tok/s 未达分析（检查点 322）。

### 检查点 322 · 可复现部署与解码 3–5 tok/s 未达分析（《40》）

- 新增《[40-P02宽微批部署与解码瓶颈报告](40-P02宽微批部署与解码瓶颈报告.md)》：固定环境/树/二进制 SHA、全部开关、`run-p02-hybrid-ubatch.sh` 一键复现命令、四档×四长度 Prefill 与读量表、质量/逐位一致性、显存峰值、Decode 分解。
- 关键汇总：64K Prefill 33.72（原版）→ 73.00（C-512）→ 121.61（U=1024）→ 193.39（U=2048）→ 213.79 tok/s（U=4096，6.34×）；128K 原版未完成 → 73.78 → 118.96 → 189.57 → 206.17 tok/s。全部 content 4/4。
- 解码未达 3–5 tok/s 的测量依据：64K 0.972 s/token（读 1.086 GB/token，按 2.5–3 GB/s 读盘下界 0.36–0.43 s，其余 ~0.5–0.8 s 为计算/注意力/同步）；128K 1.213 s/token（多 ~0.24 s 长上下文注意力/候选成本）。仅靠 P02/宽微批无法改善 batch=1 解码（0.78–1.25 tok/s）；需投机解码（S01/S02）、RAM/分层缓存（D02/D01）、D05/P03 计算路径组合。
- 推荐默认配置：U=2048（189–194 tok/s，显存峰 ≤6.03 GiB）；极限 U=4096（206–225 tok/s，128K 峰值 6.99 GiB）；精确复核 U=512/1024（64K 与原生逐位一致）。

### 检查点 323 · P02 × 宽微批 2×2 消融：关 P02 时 U=2048 单独也能 2.53×（8K），P02 与宽微批近乘性叠加

- 目的：把“宽微批本身（U=512→2048，同层聚合）”与“P02 请求裁剪”的净收益分开。D 臂（关请求裁剪、关图复用）配置其余同 C。
- **8K D-2048**（run `cuda-retrieval8192-20261217T002359Z-2SLuL2`，根 `p02-ub2048-8192-20261217T002359Z-ibZTyF`）：Prefill 读量 618.772→**217.778 GB（−64.81%）**，Prefill 233.900→**92.469 s（−60.47%）**，35.02→**88.592 tok/s（+153.0%，2.53×）**；48 token，`content_correct=4/4`，文本与 C-512 相同；Decode 1.190 tok/s；周期 4×40（无裁剪，符合预期，`summarize` 的 request 公式对 D 不适用属正常）；层 0–19 94.254 GB、层 20–39 123.524 GB。
- **8K 2×2（Prefill tok/s；读量 GB）**：

| | U=512 | U=2048 | 宽微批倍率 |
|---|---:|---:|---:|
| D（P02 关） | 35.02 (618.8) | 88.59 (217.8) | 2.53× |
| C（P02 开） | 63.70 (327.8) | 151.17 (124.0) | 2.37× |
| P02 倍率 | 1.82× | 1.71× | — |

  两者近似乘性（2.53×1.71≈4.33×，实测 151.17/35.02=4.32×）；读量在 D-2048 中仍以层 20–39 为大头（123.5 GB），说明 P02 裁掉层 20–39 的贡献（C-2048 中 L20–39 仅 29.6 GB）与宽微批的层 0–19 聚合互补。
- **32K D-2048**（run `cuda-retrieval32768-20261217T002635Z-oRBIoD`，根 `p02-ub2048-32768-20261217T002635Z-fWumsS`）：Prefill 读量 2,431.578→**809.960 GB（−66.69%）**，Prefill 965.784→**370.997 s（−61.59%）**，33.93→**88.324 tok/s（+160.3%，2.60×）**；48 token（EOS），`content_correct=4/4`，文本 `" QX-17=662141, … Output: 662141|322526|207855|295046."`；Decode 1.101 tok/s；周期 16×40；层 0–19 345.931 GB、层 20–39 464.029 GB（关 P02 时层 20–39 仍占 57.3%）；GPU 峰值 5775 MiB。
- **32K 2×2（tok/s；读量 GB）**：

| | U=512 | U=2048 | 宽微批倍率 |
|---|---:|---:|---:|
| D（P02 关） | 33.93 (2431.6) | 88.32 (810.0) | 2.60× |
| C（P02 开） | 72.27 (1116.0) | 188.22 (375.8) | 2.60× |
| P02 倍率 | 2.13× | 2.13× | — |

  32K 两因素**精确乘性**（宽微批 2.60×、P02 2.13×，合 5.55× = 188.22/33.93）；读量上 D-2048 仍省 66.7%，C-2048 在 P02 之上再降，二者作用在不同层集合上（宽微批压层 0–19 聚合、P02 裁层 20–39 行域）。
- 说明：D-2048 的 64K/128K 未跑（64K 预计 ~30 min、128K >1 h）；由 8K/32K 精确乘性可推 64K/128K 的 D 侧倍率约 2.5–2.6×。时间与价值上未继续补跑，已在《40》中标注为未测外推。
- 证据：`benchmarks/wsl-baseline/p02-ub2048-8192-20261217T002359Z-ibZTyF/summary-D2048.json`、`p02-ub2048-32768-20261217T002635Z-fWumsS/summary-D2048.json`。

### 检查点 324 · 零权重自投机（ngram-simple）8K 实测：−51% Decode；验证读放大 2.71× 给出机制门槛

- 背景：在 p02-request-hybrid 服务（二进制 SHA 见《40》§2.1）启用内置无权重投机解码 `--spec-type ngram-simple`（`engine/common/speculative.cpp`；`common_ngram_simple_draft`，`n_min = size_m`；`slot::get_n_draft_max` 截断为 `min(n_max, n_ctx-prompt-2, n_remaining-1)`，`< n_min` 则整体跳过）。`smoke-cpu.sh` 增加 `DS1214_SPEC_*` 环境转发（默认 `none` 不变；新 SHA `64b2fb0b51ccd2ae2acef6cf04970ed9cd4ad6ee31b893a24c9c76042795eb53`），`ngram-mod` n-min/n-max 转发待需要时再加。
- 参数排查（8K retrieval，n_predict=48，C-1024 配置、C-hybrid-on、flash-float）：
  - 默认 `size_n=12, size_m=48`：run `cuda-retrieval8192-20261217T003630Z-Nvyesi`，`#calls(b,g,a)=1 0 0`、0 draft；`n_remaining-1=47 < n_min=48` 使 `update_batch` 从不调用 draft。Prefill 100.06→100.34 tps、Decode 1.215→1.230 tps（噪声内）。
  - `size_n=12, size_m=16`：run `cuda-retrieval8192-20261217T004215Z-2WRM1c`，draft 调用 31 次、0 非空草稿（12-gram 无匹配），Decode 1.231 tps（同基线）；说明 n 太大时不会产生任何草稿。
  - `size_n=2, size_m=8`：根 `p02-ub1024-8192-20261217T004506Z-3xluHz` / run `cuda-retrieval8192-20261217T004506Z-2MwBEu`；33 次 draft 调用、11 个非空草稿（88 draft tokens）、3 个草稿被接受共 6 token（6.8%）；`timings.predicted_ms` 41,389→80,562 ms、**Decode 1.2149→0.5958 tok/s（−50.96%）**；Decode 读量 48.377→**131.274 GB（2.71×）**，事件 1,880→2,320；Prefill 100.06→99.87 tps 不变；输出 48 token 文本/序列与 C-512 基线一致、content 4/4。
- 离线复算（真实 token 流）：n=12→0 草稿；n=2,m=8 理论 16 草稿/10 接受/38 步（vs 48），实测接受更低（6/88），且每步验证 9 个位置使专家并集读量 2.71×，故净退化。
- 机制：SSD 卸载 MoE 的 Decode 成本由每步专家并集读取主导；k=8 草稿验证读放大 R=2.71，端到端加速 ≈(1+ā)/R；追平需 ā>1.7，64K 达 3 tok/s 需在 R=2.71 下约 87% 草稿接受（或 D02 RAM/VRAM 缓存降低 R）。结论：当前 SSD-MoE Decode 路径上，零权重自投机仅在极高接受率（复制/续写任务）或 D02 缓存协同下可能转正；检索任务不适用。S01/S02 神经草稿需额外权重授权，未加载。
- 报告更新：《40》§2 脚本 SHA 更新；新增 §3.5（固定输出 token 4.42×/5.33×、固定请求 4.61×/5.20× 的 8K/32K/64K 净收益表）；§4.6 自投机实测。证据：`benchmarks/wsl-baseline/p02-ub1024-8192-20261217T004506Z-3xluHz/summary-C1024-spec.json`（vs `p02-ub1024-8192-20261216T225307Z-Z25FhP/summary-C1024.json`）。

### 检查点 325 · MRE DSpark 草稿校验与零权重投机 8K 模板续写（基线/`suffix`/`ngram-simple`）

- MRE 草稿 `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf` 4,139,505,728 B、SHA-256 `7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942` 校验通过；arch dflash、78 张量、block_size=5、taps=[37,38,39]、sample_from_anchor、has_confidence_head、无 has_markov_context。调研：当前树装载器缺 `blk.0.attn_q.weight`（按 qwen4exp），上游 master `dspark.cpp` 匹配 MRE；研究组 `分组实验` 在隔离树 `p02-dspark-port` 移植。
- 新夹具 `run_spec_fixture.py`（copy：prompt_n=9340，96 token GREEDY，`token_ids`/content 评分）与 `run-spec-eval.sh`/`summarize-spec-run.py`；SHA 见《00》检查点 325。
- 8K copy 无投机 `spec-copy8192-none-20261217T011410Z-EBbrLP`：Prefill 95.16 tps、Decode **1.2494 tok/s**、Decode 读 1.0437 GB/token；`suffix` 被 `standalone suffix speculative decoding disabled` 禁用（1.2047 tps）；`ngram-simple n=4,m=8` 接受 81/104（77.9%）但 Decode 0.7469 tok/s（−40.2%）、读 2.043 GB/token（1.96×），`token_ids` 与基线一致。
- 遥测：13 verify 块（rows=9，96.26 GB/36.39 s）+ 95 单行 replay 块（99.90 GB/36.26 s）；每轮 replay 行数 `[9,9,1,9,9,4,9,9,4,9,9,4,10]`，约 8–9 轮全接受仍重放。`p02-spec-fast` 在 `recompute_speculative_prefix` 加全接受早退（`accepted.size()==spec_draft.size()+1`），构建脚本 `build-p02-spec-fast-cuda.sh` SHA `c3f9e84c...`，待实测。

### 检查点 326 · p02-spec-fast 全接受免复算实测：0.747→1.291–1.413 tok/s，token_ids 逐位一致

- `p02-spec-fast`（`server-context.cpp` 全接受早退；二进制 SHA `bd00afa1…`）8K copy `ngram-simple n=4,m=8`：clean run `spec-copy8192-ngram-simple-20261217T015531Z-F1LpUo` Decode **1.2907 tok/s**（74,375.4 ms）、读 111.49 GB（1.1613 GB/token）、prompt 94.78 tps、content 5/6、token_ids 与基线逐位一致；并行构建 run `…015112Z-GwyVby` 1.4130 tok/s、读 113.36 GB。
- audit：accepted 分布 `[8,8,0,8,8,3,8,8,3,8,8,3,8]`，全接受 recompute≈0.002 ms，部分接受 4 块 8.60 s；verify 13×(rows=9)=117 行中 96 有效行，23 rejected rows（19.7%）。
- 对比：未修复 0.7469 tok/s/196.16 GB；快路径 Decode −42.1% 时间、−43.2% 读盘；相对无投机基线 +3.3%～+13.1%，读 +11.3%。后续：部分回放消除（est ~1.46 tok/s）、DSpark 更高接受率、D02 RAM 缓存联合。

### 检查点 327 · MRE DSpark 移植 M1/M2 通过 + 全宽 5/5 接受

- 分组实验 `p02-dspark-port`（补丁 SHA `5fd2ba27…`，二进制 SHA `15456e5b…`）：M1 MRE 加载 2.754 s、峰值 RSS 4.15 GiB；M2 短请求输出与基线 token 一致、接受 6/6；FULL 回放 8.37 s 使 0.546 vs 1.014 tok/s。
- 主代理 copy2048 固定 n_min=n_max=5：`spec-copy2048-draft-dspark-20261217T020647Z-LSykHq` prompt 47.68 tps、Decode 0.693 tok/s（69.31 s/48 token）、读 93.88 GB（1.956 GB/token）；7 块 proposed=5/accepted=5/sampled=6，draft 35/35；recompute 34.80 s（50.2%）、draft 2.533 s。
- 统一树合并：在 `p02-spec-fast` 应用 `p02-dspark-port.patch`（15 文件）+ D02 Linux budget 5 文件（arbiter.cpp、cgroup-view-linux.h、ledger.h、registry.def、cpu-runtime.h），重配 CMake 以纳入新 `dspark.cpp`（file GLOB 需 reconfigure）。
### 检查点 329 · P02 × DSpark 共存：8K Prefill 95.60 tok/s（恢复 1.82×）、Decode 1.289 tok/s

- 补丁 4 文件（脚本 `apply-p02-dspark-coexist.py`）：解除 `request_layers` 的 `none_of(embeddings_layer_inp)` 门禁；tap reshape 用实际 `inpL->ne[2]`；`llama-graph.cpp::set_outputs` 跳过空 tap；`extract_layer_inputs` 空 tap 记 0 行并按 `batch_idx`/`token_offset` 写尾部行；`dflash::process()` 按三 tap 行数最小值过滤，仅注入交集行（8K 为最后 129 个 prompt 位置，正好覆盖草稿 SWA 窗口 `n_swa=129`）。`libllama.so.0.0.0` SHA `ff6341cb…`。
- 8K clean `spec-copy8192-draft-dspark-20261217T024713Z-ev7PmP`：Prefill 97,694.0 ms / 9340 = **95.60 tok/s**（P02-off DSpark `AhAJ6p` 177,789.7 ms / 52.53 tok/s → 1.82×、−45.0%；无投机 P02 `13gScl` 97,432.2 ms / 95.86 tok/s 基本持平）；Prefill 读盘 244.70 GB（P02-off 459.56 GB，−46.8%）。Decode 74,466.6 ms / 96 token = **1.2892 tok/s**，读 107.10 GB（1.1156 GB/token）；接受 74/80（92.5%，13 块全接受 + 3 块部分接受），部分回放 13.10 s（17.6%）；扣除回放约 1.56 tok/s；96 个 `token_ids` 与无投机基线逐位一致。
- 2048 冒烟 `…024522Z-iNYED0`：Prefill 63.68 tps（P02-off 47.68）、15/15 全接受。部分回放批量化补丁已构建（server SHA `f029410d…`，`LLAMA_SPEC_REPLAY_BATCH=0` 回退），8K 复测进行中。
- 门禁审计：`prefill.lookahead≠0 → cpu_sink_prefill_hint=true` 静默关闭 `request_layers`（P02×D02 lookahead 互斥）；`final_query_only`/`multi_layers` 仍门禁 `embeddings_layer_inp`；`prefetch.depth` decode hint 待测。
### 检查点 330 · 批量部分回放 + DSpark×P02 1.5072 + D02 1280 MiB 三级缓存 1.6235 tok/s

- 批量部分回放（server `f029410d…`，默认开，`LLAMA_SPEC_REPLAY_BATCH=0` 回退）：ngram 8K copy `…030026Z-lUZb1g` 接受序列不变 `[8,8,0,8,8,3,8,8,3,8,8,3,8]`，partial 回放 8.60→5.75 s（−33.1%），Decode 1.2907→1.4931 tok/s（+15.7%），读 113.01 GB，token_ids 一致。
- DSpark×P02 复跑 `spec-copy8192-draft-dspark-20261217T025710Z-bbReTj`：Prefill 96.91 tps、Decode 1.5072 tok/s（96 token/63.69 s）、读 89.64 GB（0.9337 GB/token）、75/75 全接受、token_ids 逐位一致、content 5/6；对比 `ev7PmP`（74/80）确认草稿失配是运行间浮点非确定性。
- D02 RAM 缓存 1280 MiB 联合 `spec-copy8192-draft-dspark-20261217T030336Z-5pzf9D`（host 12288 MiB）：Prefill 98.21 tps、Decode **1.6235 tok/s**（+7.7%）、读 **83.41 GB（0.8689 GB/token，−7.0%）**、RAM hits 2,891、admitted 11.12 GB、evictions 1,508、pressure_stops 0、token_ids 一致、content 5/6、VmHWM 8.13 GiB、MemAvailable 最低 22.0 GiB。4096/8192 MiB 档扫描中。
### 检查点 331 · DSpark×P02×D02 三级缓存容量曲线（8K copy）

- RAM 缓存 0/1280/4096/8192 MiB（host 预算 0/12288/14336/18432 MiB）：Prefill 96.91/98.21/99.80/101.78 tok/s（prefill 读 243.56/239.52/234.87/226.96 GB，prefill hits 430/1,224/2,471）；Decode 1.5072/1.6235/1.7966/1.7602 tok/s（8192 档 2 次 partial 批量回放 2.20 s，扣除 ≈1.834）；Decode 读 0.9337/0.8689/0.7205/0.5826 GB/token；RAM decode hits 2,891/5,951/10,446、admitted 11.12/21.45/33.68 GB、evictions 1,508/2,868/4,485、pressure_stops 0；VmHWM 6.87/8.13/10.89/14.86 GiB；所有 `token_ids` 逐位一致、content 5/6。
- 4096 档 + `prefetch.depth=16` 联动实验进行中。
### 检查点 332 · decode 预取联动与 8K copy 联合净收益

- 4096 MiB RAM 缓存 + `prefetch.depth=16` clean `spec-copy8192-draft-dspark-20261217T031651Z-fBytu0`：Prefill 93,272.9 ms（100.14 tok/s）；Decode 96 token / 51,365.6 ms = **1.8690 tok/s**（含 b1/b12 两次 partial 批量回放 2.30 s，扣后 ≈1.957；无预取 4096 1.7966 → +4.0%）；读 **0.5389 GB/token**（无预取 0.7205 → −25.2%）；`token_ids` 逐位一致、content 5/6；VmHWM 10.88 GiB、MemAvailable 19.23 GiB。
- 预取统计：`topk=16 layers=858 predicted=11,908 skip_vram=2,340 skip_cached=2,442 no_slot=555 issued=6,569 ready=5,793 cancelled=776 hits=3,847 unused=1,896 windows=858 window_us_p50=14,861 us`；RAM `hits=10,518 evictions=8,145 pressure_stops=0`。首次预取 run `…031323Z-9XHnVv` 读 0.5621、`hits=3,939 no_slot=562`。
- 联合序列（8K copy Decode tok/s）：1.2494 无投机 → 1.4931 ngram+批量回放 → 1.5072 DSpark×P02 → 1.6235 +RAM1280 → 1.7966 +RAM4096 → **1.8690** +prefetch16（扣回放 1.957）；Prefill 95–102 tok/s。
### 预取口径更正与 depth 扫描（检查点 333）

- 更正：decode 总读 = 需求 D（`ssd.place.layer.read_bytes`）+ 预取 P（`[ssd_cpu_sink_prefetch] reader_bytes`）；`/proc/$pid/io` 验证同条件残差 10.0–10.4 GB。`summarize-spec-run.py` SHA `c5eef5de…`、`analyze-spec-prefetch.py` SHA `48204cee…`。
- depth 8/16/32（4096 MiB、8K copy）：depth8 **1.9107 tok/s**（D 55.22 + P 24.37 = T 79.60 GB/0.829 tok⁻¹，A 1.441，ready 98.2%，hits 2,204/3,287=67.1%，no_slot 0，W 10.02 s）；depth16 1.8690（T 95.88/0.999，A 1.853，88.2%/58.6%，no_slot 4.7%，W 9.90 s，含 2.3 s 回放）；depth32 1.8633（T 90.31/0.941，A 1.898，83.0%/56.1%，no_slot 23.9%，W 9.82 s）；depth0 1.7966（D=T=69.17，W 13.25 s）。
- 模型：Decode≈W+C（C≈40.2 s），预取收益 = W −3.23 s，成本 = P +24.4 GB；depth8 最优；下一步学习型路由预测/成本感知调度。
### 检查点 334 · 验证清单更新（预取价值模型 / readers / 草稿块宽）

- [x] `analyze-prefetch-value.py`（SHA 见下）、`fit-prefetch-wait.py`：对 `VOCegs`/`fBytu0`/`Qyjgza`/`4d34pA` 等复算 W–D 回归、逐 rank 命中率、D/P/T 与单专家边际等待；结果写入 `prefetch-value-analysis.json`。
- [x] `prefetch.readers` 可配置补丁（`apply-prefetch-readers.py`）：`registry.def` + `testing.h` + `cpu-sink.cpp`（`reading[16]`、`prefetch_start`、`configured` 校验 1–16）+ `run-spec-eval.sh` 的 `DS1214_SPEC_PREFETCH_READERS`；增量 CUDA 构建 20 s 通过。
- [x] 实机 A/B：`spec-copy8192-draft-dspark-20261217T034216Z-4d34pA`（8K copy、DSpark n_max/n_min=5、p_min=0、P02=20、RAM=4096 MiB、depth8、readers=6）：exit 0，`[ssd_cpu_sink_prefetch] enabled topk=8 readers=6`，`content_correct=5/6`；与 `VOCegs`（readers=3）按事件归一化 W/D 持平，确认无净收益；默认 readers=3。
- [x] DSpark 草稿 GGUF 元数据核实：`dflash.block_size=5`→`n_max` 上限 5；`has_confidence_head=true`→`p_min` 可提前停止草稿，`n_min` 过大会丢弃短草稿（下一轮测试）。
- [ ] 下一轮：决策（A）`p_min/n_min` 网格压低 partial 重算（1–2 s/次）；（B）按位置 p 与 λ 的自适应预取深度、跨行共识 hint 排序；（C）与 P02/P03/D05 的 Decode 计算时间（step_ms≈44 s、draft≈5.5 s）联合优化。
### 检查点 335 · 验证清单更新（DSpark p_min/n_min 与图捕获）

- [x] `F9MRXW`：8K copy，`DS1214_SPEC_N_MIN=1`、`DS1214_SPEC_DRAFT_P_MIN=0.8`、n_max=5、depth8、readers3、RAM4096、P02=20；exit 0；Decode 51.21 s=1.8748 tok/s；draft 74/74；content 5/6；全量 `summary.json` 已重生成（`decode_total_gb_per_token=0.8155`，A=1.534）。
- [x] `5Njcro`：同配置 `p_min=0.6`；exit 0；55.38 s=1.7335 tok/s；draft 73/73；content 5/6；`decode_total_gb_per_token=0.8279`，A=1.535。
- [x] 审计日志归因：两轮草稿长度序列相同 `[1×3,2×3,3×3,4×3,5…]` → `common_speculative_adapt` 热身（`n_min=1`），非 p_min；每档新行数触发 `sched_reserve`（最长 1.33 s）与 73 张 CUDA graph 捕获（6 个阶段），首块 3.3–5.2 s、同形状块 ~2.0 s。
- [ ] 下一轮候选（按优先级）：(a) CUDA graph cache 支持多 batch 形状保留/预热（利于变长 DSpark 与 P02 微批）；(b) 加 confidence 日志后测 `n_min=n_max=5` all-or-nothing 门控；(c) 预取值函数加 λ 惩罚 + 按位置自适应深度/跨行共识排序并 8K 对照。
### 检查点 336 · 验证清单更新（8/10 GiB 缓存 + depth8 突破；置信度审计）

- [x] `9gBl9d`：8192 MiB RAM（host 18432）、depth8、DSpark 5/5 p_min0、P02=20、readers3、8K copy；exit 0；Decode 50.16 s=1.9139 tok/s；80/74 接受、3 partial；content 5/6；summary 已生成。
- [x] `8o0ot2`：同配置 + `LLAMA_SPEC_CONF_LOG=1`；exit 0；Decode **48.93 s=1.9620 tok/s（新最佳）**；80/75 接受、2 partial（recompute 2.03 s）；D=44.57/P=19.71/T=64.28 GB；MemAvailable min 15.23 GiB；content 5/6。
- [x] `cGQ0Ln`：10240 MiB RAM（host 20480）、depth8、同其余；exit 0；Decode 49.99 s=1.9202 tok/s；75/75 全接受；D=38.69/P=16.95/T=55.64 GB（0.5796/tok）；MemAvailable min 13.23 GiB；content 5/6。
- [x] 置信度日志 patch `apply-dspark-conf-log.py`（`LLAMA_SPEC_CONF_LOG=1`）：`8o0ot2` 80 草稿置信度 min 0.1919、p5 0.7782、p10 0.9036、p50 0.9995；被拒 token 0.6903/0.7782，但有 0.1919 被接受 → 不用硬门控。
- [ ] 后续：(a) 10 GiB 配置下预取自适应的收益与读量优化；(b) sink 外 ~21 s 的 GPU/注意力/CPU 时间剖面与 P03/D05 联合；(c) 8192/10240 重复测以分离 ±2% 运行噪声；(d) 12 GiB 边缘容量只在内存监控下尝试。
### 检查点 337 · Prefill/Decode 双向源码研发：阶段感知 CPU FA 生效，Prefill 保持 GPU

- 旧 p03 树曾验证 `INFERSSD_FA_CPU_LOCAL=1` 全批绑定 CPU FA 会拖慢 Prefill（2K 检索 Prefill −32%），故一直未合入。本轮在 `p02-spec-fast` 的 `graph_get_cb()` 实现 **阶段感知** 版本：仅 `ubatch.n_tokens <= 8`（decode 验证批 1–6）且 `model.dev_layer(il)==backend_cpu` 的 FA 节点保持 CPU；Prefill（ub=1024）仍 GPU。
- 实测 nsys：Prefill kernels 68,481→68,367、3,507→3,775 ms、memcpy 65.52→63.54 GB / 6.81→7.20 s（基本不变）；Decode H2D 17.76→4.59 GB、sync 9.18→4.72 s、graph instantiate 1.70→0.02 s。
- 8K copy 端到端：Decode 50.0→**46.58 s（2.0609 tok/s，+7.3%）**；Prefill 93.7–97.6 s（95.7 t/s，噪声内）。
- 后续 Prefill 方向仍是 P01 跨微批专家聚合 GPU 化、P02 后半多层裁剪、P03 稀疏注意力；Decode 方向是剩余 API（poll/pin）与未绑定算子的 H2D。
### 检查点 338 · P02 预填尾部裁剪的实测遥测与下一步

- `HASIOz` 的 `ssd.prefill.layer` 按层聚合：L0–L19 每层 9,342 token（各 6.70–13.50 GB），L20 2,417（1.80 GB），L21 2,290，…，L38 131（1.10 GB），L39 仅 3 token（0.16 GB）；prefill 总读 221.72 GB。P02 请求级尾部裁剪在 `INFERSSD_P02_REQUEST_LAYERS=20` + `INFERSSD_P02_REQUEST_GPU=1` 与 DSpark 联合下真实生效；`final_query_admission` 日志不出现是因为走 `request_layers` 而非 `final_query_only` 路径。
- 目前 Prefill 93–103 s（约 90–100 tok/s，波动较大）仍受 L0–19 全量专家读取制约（约 154 GB，占 prefill 读量 69%）；P01 跨微批聚合在末 8 层的精确验证尚未扩展到末 20 层/GPU，宽聚合和 GPU 化是接下来的 Prefill 主攻方向。
### 检查点 339 · 草稿卸载对 Prefill 的连带影响

- NGL=1 时 Prefill 88.75 s=105.2 t/s（输出层上 GPU 不占显存压力）；NGL=2 时 GPU free min 492 MiB，Prefill 退化到 152.45 s=61.26 t/s（−42%），说明 WSL2 8 GiB 显存下草稿重复层（1.25 GiB）不可行。
- P02 预填裁剪与草稿输出层卸载可共存；后续 Prefill 优化仍靠 P01 GPU 化/更宽聚合与 P02 进一步裁剪。
### 检查点 340 · Prefill 与显存边界（-ngl 12）

- `-ngl 12`（+498 MiB 主模型 GPU 层）时 Prefill 88.95 s=105.0 t/s（正常），但 Decode 因 free min 1039 MiB 退化到 1.9810；说明 Prefill 对余量不如 Decode 敏感，Decode 阶段 VRAM 槽缓存与主模型层共存需要 ≥1.5 GiB 余量。
- Prefill 当前 ~89–103 s（90–105 t/s）仍以 L0–19 全量专家读取为主；P01 GPU 化与更宽聚合仍是后续主攻方向。
### 检查点 341 · Prefill 同步刷新

- `e6lmAO` Prefill 88.20 s = 105.89 t/s（当前较快档），P02 request tail clipping 与草稿 NGL=1 共存正常；Prefill 下界仍受 L0–19 全量专家读取限制，后续 P01 GPU 聚合/更宽复用是主要方向。
### 检查点 342 · 线程数对 Prefill/Decode 的影响

- Prefill 在 8/10/12 线程下分别为 105.89 / 105.61 / 103.86 t/s，基本不敏感；Decode 对线程数敏感（2.080 / 2.134 / 1.937），10 线程最佳。Prefill 混合微批并行度可能已由其他 pool/GPU 限制，后续 Prefill 主战场仍在 P01/P02。
### 检查点 343 · Prefill 稳定与 W 噪声注意

- Prefill 在 `JUwNMJ` 88.25 s=105.83 t/s、`tseZHK` 88.52 s=105.51 t/s、`3TgcGg` 88.44 s=105.61 t/s，三连一致（±0.2%），Prefill 稳定；Decode 的 W 可受宿主 I/O 离群影响（4.2–12.6 s），后续长上下文/联合实验需交替测量或多次取中位。
### 检查点 344 · Prefill 与 GPU 层数边界

- Prefill：-ngl8 90–88 s（103–106 t/s）；-ngl9 90.2/90.4 s（103.5/103.4 t/s，持平）；-ngl10 99.0 s（94.3 t/s，GPU free 1,281 MiB 时变慢）。Prefill 对 VRAM 余量同样敏感，-ngl9 安全线 ~1.45 GiB。
### 检查点 345 · Prefill 宽微批主收获：UB=2048

- U=B=2048 将 Prefill 从 ~90 s 降到 **57.27 s（163.08 t/s）**，读量 221.7→132.12 GB（−40.4%），原因是更大微批把 9340 token 从 10 块降到 5 块，减少重复专家集合读取（P02 尾部裁剪后同样受益），且无 graph fallback。
- U=B=4096 读量进一步到 96.54 GB 但 Prefill 反而 84.6 s（110.4 t/s），说明专家读量不再是唯一瓶颈：大微批的激活/工作区/CPU 计算与内存压力（MemAvailable 11.29 GiB）使其退化。**Prefill 微批甜点为 2048**。
### 检查点 346 · 16K Prefill 185 t/s，P02 尾部裁剪随上下文更省

- 16K copy：17,338 prompt tokens，Prefill 93.55 s = 185.32 t/s，读量 208.67 GB（12.04 MB/token）；8K copy 为 57.27 s = 163.08 t/s、132.12 GB（14.15 MB/token）。长上下文下每 token 读取更低，因为 P02 请求级裁剪的后 20 层只处理约 2560 尾部（L20–L39 逐层递减），前 20 层全量读取的占比随长度增加而下降。
- UB=2048 的 Prefill 增益在 8K/16K 均显著（8K 163 t/s、16K 185 t/s）；UB=4096 负结果已排除。32K copy 测试中。
### 检查点 347 · 32K Prefill 194.6 t/s：P02 裁剪的规模效应

- 32K copy（UB=2048）：`prompt_n=33,334` → Prefill 171.32 s = **194.57 t/s**；prefill 物理读 360.18 GB = 10.81 MB/token，较 8K（14.15 MB/token）再降 23.6%，较 16K（12.04 MB/token）降 10.2%。
- 说明 P02 请求级裁剪把固定 ~2560 尾部之外的前 20 层全宽处理占比摊薄，上下文越长每 token 读取越省；结合 UB=2048 把同一专家集合的读取合并，长上下文 Prefill 是目前最强项（相对原生 ~90–105 t/s 提升约 1.9–2.2×）。
- 未采用验证：UB=4096 已测负结果（Prefill 110 t/s、Decode 退化）；-ngl≥10 显存余量不足负结果；12 GiB RAM 拐点负结果。
### 检查点 349 · Prefill→Decode 阶段切换的显存约束与 prime 机理

- 各上下文 Prefill 阶段实测 GPU 显存：2K used max 4,790 MiB / free min 3,159 MiB；8K 5,039/2,910；16K 5,143/2,806；32K 5,081/2,868（`gpu.csv`，按 Prefill 时长占比切分）。Decode arena 需要 2,880 MiB（25 blocks/384 slots），Prefill 峰值期间放不下 → 不能在 Prefill 期间预分配/触碰。
- arena 布局：自动弹性模式 base 286 槽 + 首次 decode `decode_grow` 增 98 槽到 384 槽（3.8–8.7 ms）；`probe_upload()` 首遍对全新 arena 的首次写入在 WSL2 上产生 4–6 s 惰性提交（`diag memset_slot_us=4.06 s`、`first_us=4.17/6.27 s`）。`skip-probe` 后上传路径总耗时仅 0.9 s，说明代价转移到首次 kernel 访问；`async-touch` 全 arena memset（launch 366 µs）后 `upload_wait_us` 10.99 s 一次性进入 place_wall。
- **加载时 prime**：tier 构造时（请求计时之外）cudaMalloc 2816 MiB → `cudaMemsetAsync` → sync → free（4.3–5.1 s）。配对 A/B（`dsMdSh` 对照 vs `tUeQuA` prime）：Decode 44.12 → 43.29 s（2.1760 → 2.2177 tok/s，+1.9%），block1 11.65 → 9.01 s、out_s 5.76 → 2.44 s，Prefill 86.20 → 87.09 t/s，wall 75.16 → 74.01 s。
- 32K Prefill 纪录保持：`DMvovU` Prefill 171.32 s = 194.57 t/s（UB=2048）；prime 未改动物理读量，预期对 32K 首块同样有利（待 32K 复测确认）。
### 检查点 350 · 真实任务上的 Prefill / 首块启动开销

- 短 prompt（35–117 token）Prefill 表面低（4.6–9.8 t/s）由固定启动开销主导：TTFT 7.65–11.96 s（含首次解码块、kernel 启动、probe），不是 Prefill 吞吐退化。
- 8K 中文长文阅读 `Rlsdnq`：`prompt_n=8438`，Prefill 66.42 s = **127.04 t/s**（对照 8K copy 163.08 t/s，低约 22%，可能来自不同 prompt 路由分布与系统噪声）；Decode 仅 4 token（EOS）首块 18.03 s，其中 recompute 1.69 s。
- 模板续写 32K Prefill 纪录 194.57 t/s（UB=2048）保持；真实长文 Prefill 仍需进一步通过 P03/P01 优化（目标 250–350 t/s）。
### 检查点 351 · 128K Prefill 规模效应

- 128K retrieval `prompt_n=131,072`：Prefill 750.40 s = **174.67 t/s**，读 1,231.70 GB = **9.40 MB/token**；8K copy 14.15 → 16K 12.04 → 32K 10.81 → 128K 9.40 MB/token（单调下降，P02 尾部 2560 裁剪摊薄）。
- 吞吐随上下文：8K 163.08 → 16K 185.32 → 32K 194.57 → 128K 174.67 t/s（128K 时 Attention/图与内存压力使 t/s 回落，仍达目标 250 t/s 的 70%）；128K 时长区间速度曾达 ~200–245 t/s，整体均值为 174.67。
- 预取/读量：prefill 阶段 1.23 TB 读取平均 ~1.64 GB/s；`/proc/io` 1,281 GB 与遥测闭合（差 16.6 GB 草稿）。未达 250–350 t/s 的主因仍是每 token 9.4 MB 级权重量（P02 固定尾部裁剪后前 20 层全宽仍读较多）+ SSD 有效带宽上限。
### 检查点 352 · 差量回滚与 Prefill 无关性的侧证

- 128K Prefill delta 臂 760.91 s（172.26 t/s）vs ctrl `tHrZzd` 750.40 s（174.67 t/s）：差异 −1.4% 属运行间波动；delta 路径仅在 `recompute_speculative_prefix()` decode 阶段触发，不触及 prefill 图。32K Prefill delta 198.50 vs ctrl 195.62 t/s（+1.5%，噪声）。
- 结论：Prefill 瓶颈仍是专家读量（9.4–14 MB/token）+ 有效带宽；差量回滚专注 Decode 的 partial replay 成本（128K 10.06 s→2.65 s）。
### 检查点 353 · Prefill：lookahead×P02 跨层专家预读兼容修复

- 修复后 `prefill.lookahead=1` 与 P02 请求裁剪（REQUEST_LAYERS=20）共存：hint 尾切片到下一层 `req_comp_rows`，无 MoE 行的早 ubatch 置空 hint。
- copy 8192（同二进制、delta=1）：lookahead 0 `1eIsUq` Prefill 59.58 s/156.78 t/s、prefill 读 132.62 GB；lookahead 1 `qFgPt7` Prefill 51.34 s/**181.91 t/s（+16.0%）**、prefill 读 **83.75 GB（−36.9%）**，issued 7,346 / used 5,829（79.3%）/ moved 41.58 GB、总读 −5.5%；96/96 token 一致。
- copy 32768：lookahead 0 `Tfedbv` 176.52 s/188.84 t/s、359.74 GB → lookahead 1 `GmfO3r` 131.72 s/**253.06 t/s（+34.0%，首次突破 250 t/s）**、place 读 216.58 GB（−39.8%）+ moved 111.81 GB = 328.39 GB（总读 −8.7%）、used/issued 75.2%、96/96 token 一致、MemAvailable min 11.81 GiB 不变。
- Prefill 250–350 t/s 目标：**32K 253.06 t/s 首次达成下限 250**（lookahead on）；8K 181.91 t/s 仍低于 250（8K 上下文短、lookahead 摊薄小）。下一步把 lookahead 默认开启并与 128K、P01 跨批聚合、prefetch depth 联合。
### 检查点 355 · 128K Prefill：lookahead×P02 实机

- `mLVrA4`：prompt_n=131,072；Prefill 699.65 s = **187.34 t/s**（基线 `tHrZzd` 174.67 → **+7.3%**；`3e1oQe` 172.26 → +8.8%）；place 读 713.09 GB（−42.1%），lookahead moved 396.23 GB，总读 1,109.32 GB（−9.9%）；issued 82,722 / used 57,006（68.9%）。128K 单位 token Prefill 读：1,109.32 GB / 131,072 = **8.46 MB/token**（基线 1,231.70 GB → 9.40 MB/token，−10.0%）。
- 与 8K（+16.0%）、32K（+34.0%）相比 128K 增益较小（+7.3%），因长上下文命中率 68.9% 且读量主导；但仍把 128K Prefill 从 750 s 降到 700 s、全请求 wall 830→756 s。Prefill 250 t/s 目标：32K 253.06 达标、128K 187.34 未达，下一步可用更大 RAM 缓存/深度或 P01 跨批聚合。
### 检查点 358 · P01 生产 worker 基线复验

- 生产基线 `p01-gpu-service`（含 P02/lookahead/delta/DSpark/spec hybrid 全部既有改动）+ P01 worker 补丁，新 CUDA 构建通过。
- `--worker` 夹具四档逐位一致：每对共享专家 14→10 次读取/H2D，IQ1_S `4,300,800→3,072,000 B`、混合 `4,759,552→3,399,680 B`；专家读/H2D 收益在混合格式、`2x256/2x512` 均复现。
- 生产服务图仍走单微批 `process_ubatch`；下一步需把末层 split/export 接入 `llama-context`/`deepseek41`/`llama-graph` 并调用 `run_prefill_pair`，先过末层逐位与真实 8K/32K Prefill TTFT 再扩层。
### 检查点 359 · P04 前缀复用与 P01 前置实证

- P04 真实五片模型同槽对照（`p04-real-20261217T140854Z-BG17VJ`）：warm(P=1792)→append(P+A=2048, 256 new rows)→cold(2048)，同槽 0、`exact_accounting=true`、8 输出 ID 全同；append 首 token 12.73 s vs cold 40.82 s（−68.8%），墙面 30.63 vs 54.32 s（−43.6%）。初轮被并发编译污染，正式计时以 clean 轮为准。
- 该结果证明当前 v4 配置（P02 request-tier 20+GPU、DSpark n=5、delta、UB2048）下同槽前缀命中真实可回收 Prefill 计算；后续多轮对话与 P01/P02 联合需在同一口径下继续。
### 检查点 360 · P01 末层真实服务图双微批与 Prefill 影响

- 在真实五片模型（1024 tokens、512+512 两个 ubatch）上，末层 pair 控制路径 `dispatch mode=pair` 真实运行；层 39 专家 read 885→525 次、字节 2.695→1.599 GB（−40.7%），uploads 295→175，H2D 2.692→1.597 GB（−40.7%），pair wall 1.495→0.896 s；输出 token 三次均 `[339]`。
- 第二次 serial 对照 `prompt_ms=33.38 s`，与 control `32.84 s` 接近，说明首轮 44.19 s 含进程冷启动噪声，暂不能把单层 pair 节省直接等同于端到端 Prefill +25%；按层 39 pair wall 0.6 s 估算，扩到末八层/全层与生产路径才有显著整体贡献。当前生产 `39` 仍拒绝未认证顺序；A1 下一步即认证生产 dispatch 并扩层。
