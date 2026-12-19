# KV 原型：两段直达与选中行 gather

**建议先试 CPU 两段直达。** 本机原型在 64K/128K 历史上移除了每次 64.25/128.25 MiB 的拼接目标，端到端中位数分别为 7.041/7.022 ms，原始拼接对照为 11.942/16.697 ms。选中行 gather 再加一块 0.625 MiB 的紧凑缓冲，测得 6.857/6.783 ms；相对直达的差距只有约 2.6%/3.4%，只够作为后续验证线索。CPU 内存可寻址时，直达少一次拷贝；必须跨设备提交紧凑张量时，可另试 gather。两者都保留完整 raw/comp 历史存储。

## 本地源码对齐

基线是 `agents/wave-01/deploy/source` 的 `875de804fb0ac92f9ea76cc09bc807a680f4e75c`。以下源码路径相对其中的 `engine/`：

- `src/models/deepseek41.cpp:1070–1109,1190–1196,1249–1305`：Q 已过 RoPE，单 KV 头的共享 K/V 在缓存内；压缩写入、raw 写入和可选 Hadamard 在既有图上，`comp_k` 先截短为当前计划的 `n_comp`，`ggml_concat(...,2)` 在 row 轴物化 `k_all`。`build_attn_mha(q,k_all,k_all,...)` 复用同一张量，输出再走可选逆变换与 `build_attention_tail`。CPU F16 concat 在 `ggml/src/ggml-cpu/ops.cpp:2299–2339` 逐元素复制；原型连续布局使用两次 `memcpy` 作对照。
- `src/models/deepseek41.cpp:960–1050,1317–1369` 与 `ggml/src/ggml-cpu/ops.cpp:12262–12341`：I32 selector 先给压缩候选 `raw_view_rows + comp_local`，再附加 raw 行；无效槽通常是 `-1`。分界必须是 `raw_k->ne[2]` 对应的视图长度，与建索引的 `get_n_kv()` 一致；不能用 128 个有效窗口行替代。`comp_k->ne[2]` 要取截短后可见长度；不能按物理容量访问尾部。CPU I32 FA 在任何取址前跳过 `id < 0 || id >= raw_view_rows+comp_view_rows`，重复 ID 按多项处理（`ops.cpp:8849–8870,10149–10160`）。原型逐项保序，支持 raw 环形窗口拆成非单调物理行 ID。
- `ggml/src/ggml-cpu/ops.cpp:9896–10045,10208–10283,10328–10418`：CPU 单 token split-KV/GQA 已能在 head tile 内共享 K 行，按块在线 softmax，共享 V 行解码，合并 chunk 后每头应用一次 sink。它有小权重 V 快速跳过；向量后备路径也可使用不同的 Q/K 转换与 F16 累加（`:8790–8962`）。本原型按每行、每遍只将 F16 解一次给所有查询头，三种路径共用同一 FP32 计算体。因此测得的是寻址/物化差异；生产 ggml 的量化、分块累加、线程和 dispatch 延时需另测。
- 512 宽、64 头、128 window、512 top-k 来自本地 `agents/wave-01/arch/证据/HF-1214/inference/config.json:13–36`。本次 64K/128K 是 comp **行数** `65,536/131,072`，外加 256 行 raw 视图（128 行入选）；这也对应 ratio=1 下的同量级历史 token。其他 ratio 有自己的有效行数。raw 选中包含物理首尾、comp 选中包含首尾，并在 comp 表中按分布式顺序取样。

## 做法与正确性

一次调用对应单流单查询 token，64 个 query heads 共用同一张 I32 表和一套物理 K/V；行宽 512，host-order IEEE binary16，`1,024 B/行`。三路各解析一次 selector 并建 `Row*` 指针表：

1. `concat`：先复制全部 raw/comp 行至一块缓冲，再用全局 ID 直接索引；两段各自有行步长，非连续时逐行拷贝。
2. `direct`：`i < R ? raw[i] : comp[i-R]`；直接引用原段地址。
3. `gather`：按同一分段规则仅拷贝有效选中行；头之间共享一份紧凑缓冲，保持原始 selector 顺序。

数学定义：`z[h,i] = dot(Q[h], K[i]) / sqrt(512)`；`m = max(sink[h], max_i z[h,i])`；`out[h] = Σ_i exp(z[h,i]-m)·V[i] / (exp(sink[h]-m) + Σ_i exp(z[h,i]-m))`。省略 sink 时删除分母第一项；所有可见行为零项时返回全零。sink 代表无 V 的额外 logit。原型以两遍稳定 softmax 实现（每遍解行一次），记录变换后的点积与所有输出维度；独立 FP64 对照用段内构造时保存的原始位置和另一个 FP16 解码公式，不使用被测 `prepare` 的地址或点积函数。

- 10 组场景×路径：每组 640 行内容与顺序均逐行比对；主场景分别比对每路 `640×64` 个 logit、`64×512` 个输出，三路与 concat 逐位一致。对 FP64 的全场最大绝对误差：logit `7.48e-7`，输出 `3.35e-8`，通过 `2e-5` / `2e-6` 门槛。
- `test_kv.cpp` 在 GCC + UBSan 下覆盖 `INT32_MIN/-1`、首末行与两段边界、正向越界（含 `INT32_MAX`）、重复行、不同段步长、空段、空选择、短工作区、短底层存储/步长、极大尺寸元数据、独立两头手算、subnormal、最大有限半精度值、可选 sink 与 `±1000` sink。测试先用缺失实现确认 `addresses`、`guard`、`math` 均按预期失败，再实现并执行回归。

## 计时、字节与负面例

Ryzen 7 7745HX / Arch WSL2 / GCC 16.2.1；绑定逻辑 CPU 0，单线程，`-O3 -march=native`（无 `-ffast-math`）。固定随机种子 `0x7239d04b`；输入和工作区在计时前分配、触页，各路先做一次全量验证，再按路径的全部排列平衡顺序，两个大场景每路径 24 次，小场景每路径 48 次，共 336 样本。计时含 `prepare` 与 `attention`，排除合成数据、FP64 参考、分配、输出 CSV。相同 selector/输入在同一场景内重复使用，页已驻留，不主动驱逐 CPU cache。`p95` 用 nearest-rank；24 次下它是第 23 个有序样本，精细比较尾部需更多样本。

| 场景 | 路径 | prepare p50 (µs) | attention p50 (µs) | 全程 p50 / p95 (ms) | 每次搬运读 / 写 (MiB) |
|---|---|---:|---:|---:|---:|
| 64K / 64 头 | concat | 4804.522 | 7101.367 | 11.942 / 13.273 | 64.25 / 64.25 |
| | direct | 0.897 | 7039.839 | 7.041 / 7.935 | 0 / 0 |
| | gather | 98.213 | 6752.807 | 6.857 / 7.312 | 0.625 / 0.625 |
| 128K / 64 头 | concat | 9618.938 | 7070.027 | 16.697 / 18.146 | 128.25 / 128.25 |
| | direct | 0.806 | 7021.364 | 7.022 / 8.813 | 0 / 0 |
| | gather | 112.910 | 6719.207 | 6.783 / 7.921 | 0.625 / 0.625 |
| 640 全选 / 1 头 | concat | 18.861 | 671.783 | 0.690 / 0.761 | 0.625 / 0.625 |
| | direct | 0.571 | 671.957 | 0.673 / 0.747 | 0 / 0 |
| | gather | 20.138 | 668.356 | 0.690 / 0.746 | 0.625 / 0.625 |
| | reused_concat | 0.581 | 675.910 | 0.677 / 0.794 | 0 / 0¹ |

¹ `reused_concat` 用同一内容的预建拼接副本，每方向的一次性成本为 655,360 B；未计入每次请求。这个负面例刻意选完 640 行：gather 不省复制字节，prepare p50 反而比连续 concat 高；如果已经合法复用物化结果，再 gather 也没有省拷贝。缓存会更新时，预建副本需要版本与失效保证，不能照搬为默认策略。GPU 场景还要分别计算 GPU→CPU 的 raw/comp 移动与下游回传；整段迁移足以抵消这里节省的内存流量。

字节表为逻辑载荷：concat 每方向分别是 `67,371,008` / `134,479,872 B`；gather 为 `655,360 B`，是全量复制的约 `0.97%` / `0.49%`。K 和 V 指向同一行，工作集中的唯一有效载荷是 `640×1024 = 655,360 B`；本程序两遍各读一次，总计 `1,310,720 B` 逻辑注意力行读取，与三路相同。本机地址表是 `640×8 = 5,120 B`，另有 I32 输入 `2,560 B`、logits/weights 与 FP32 Q/out。这里没有用 PMU 测 DRAM 流量；逻辑字节不含写分配、cache line、预取、页表、线程通信或 SSD/PCIe I/O。

正式运行峰值 RSS `271,340 KiB`（约 `264.98 MiB`），基准 CPU 用户+系统 `1.976233 s`；整个复现脚本（包括 GCC、UBSan 单测、验证以及统计）`4.222+0.672=4.894 s` CPU，墙钟 `5.512 s`。每进程软地址空间限额 512 MiB、CPU 限额 18 s；基准实际 RSS/CPU 均严格低于要求。正式数据来自合成单层、单流、单 token、主存；尚未测真实权重端到端、模型 token/s、后端调度或 SSD/PCIe。

## 可移植接口与 InferSSD 接法（设计稿）

`kv_proto.hpp` 的 `Segment{backing, rows, stride}` 用 `std::span<const uint16_t>` 给出完整可访问区间，`stride` 单位为 16 位元素；`prepare(mode, raw, comp, ids, scratch, map)` 写调用方预分配的工作区，返回状态和有效行数；成功后把 `map.first(rows)` 交给 `attention`。Q/out `[head][512]`，logits/weights `[selected row][head]`；所有输入区域与可写工作区分离，缓冲生命周期覆盖使用期。段校验用除法先验检查最后一行可达，限制 I32 总行数，索引通过范围检查后才做乘法取址；scratch/map 不足返回状态。核心 C++20 只用标准库，要求 IEEE FP32 和本机字节序的 binary16 字；核心无需 x86 intrinsic，`-march=native` 只针对本次二进制。计时/资源脚本为 Linux/WSL，`summarize.py` 检查本机 64 位指针计账。

1. **图入口**：在 `src/models/deepseek41.cpp:1271–1298`，确定 I32 `top_k_mask` 和 `n_kv_max` 后、创建 `k_all` 之前，加默认关闭的 CPU-only 分段 FA 分支，例如研究开关 `INFERSSD_DSV41_SEGMENTED_FA=1`（拟议名）。将 `q, raw_k, comp_k(截短视图), selector, sinks` 作为可见节点输入；参数保留 `R/C`、row/stream stride、scale、精度与容量。按 `:1317–1369` 继续做整个索引源共享组的 I32 支持探测；只对符合门槛的 reader 换分段节点，其他 reader 仍可消费现有 I32 结果。保持 TopK 计算、KV 写入节点、Hadamard 与 attention tail，显式保留写入完成后再读的 graph/scheduler 依赖；不能把未写完的 `data` 裸指针截存在图构建期。
2. **CPU 执行**：在 `src/llama-graph.cpp:3165–3219,3235–3340` 的探测/图建节点一侧，探测实际 CPU placement 及两个 buffer 类型的可读性，构造和现有 FA 相同的 Q/head/output 布局。新节点以 `ggml/src/ggml-cpu/ops.cpp:9855–10283` 的 split-KV/GQA 为起点，仅替换取行：每个 chunk 将全局 I32 转成 `(segment, local row)` 工作项，基于该段的 row/head/stream stride 供 K/V 两处载入同一行；沿用按 head tile 的 K 解码/点积、V 转换、在线 softmax 和 chunk reduce 后的单次 sink。首版仅允许 `n_q=n_stream=n_head_kv=1`、F16 K=V、512 宽、I32 长度/`n_kv_max` 足以覆盖并保持原序、无 bias/softcap、CPU 可直接寻址的普通 host backing。节点的 CPU `supports_op`、调度依赖、工作区计算和图缓存键要同步更新；两个输入都是段视图，不能借用未验证的 SSD buffer 指针。
3. **紧凑备选**：如目标是减少 host→device 传输，可以从 `src/llama-attn-spill.h:761–795` 的单查询 `llm_build_spilled_kv_rows` 另做双段输入版，在 concat 之前运行。现有 helper 要求已拼好的连续 K/V，调用它本身不会免除 `k_all`。新的 pack 节点每有效槽拷贝一次共享 K=V 行，将 `[0,count)` 作为有效前缀，保留重复次数及顺序，剩余 KQ_STRIDE padding 用 `-∞` 遮罩，随后喂现有密集 FA；核实 mask 广播、sink、softcap、stride、有效行上限以及真实传输 bytes。只考虑两个源均已驻留可读或已有按行 staging 的场景。
4. **回退**：关闭新开关、CPU 能力/布局不满足、分段节点或工作区预留失败时，在构图/分配阶段走原 `ggml_concat` + `build_attn_mha`；已有 I32 selector 保持，I32 整组探测不通过时继续原 raw/comp mask concat，必要时另用现有 `GGML_FA_SPARSE_IDX=0`（见 `llama-graph.cpp:830–835`）比较旧 dense mask。新开关变更使缓存的执行图失效；运行中若遇元数据错误，停止使用本次结果，回退前恢复/确认此前 cache 写入状态，避免在同一步盲目重放有副作用的节点。无效 ID 和重复 ID 是原 selector 合约，不是回退理由。
5. **接入验收**：先和现有 I32 图对照每层点积/输出及固定序列 logits，覆盖 raw wrap、padding、空集/全屏蔽、重复索引、共享 index source、stride 和 CPU 多线程 split/reduce；验证原图回退结果。再用真实 1214 GGUF 取 F16、选中率、图峰值、跨后端传输和每层 decode p50/p95；prefill、量化、跨流和 SSD 场景各自验收后才扩门槛。

## 复现与留存

在已存在的 WSL 环境执行（无需 root/联网）：

```bash
cd /workspace/research/agents/wave-03/kv-proto
bash run.sh           # 默认绑 CPU 0；cpuset 不含 0 时用 CPU_ID=<合法逻辑核>
```

- `kv_proto.hpp` / `kv_proto.cpp`：独立可复用核与接口；`test_kv.cpp`：地址和手算回归；`bench_kv.cpp`：合成器、独立数值对照、基准；`run.sh` / `summarize.py`：复现及校验。
- `samples.csv`：336 条逐次样本，含调用顺序、字节和三段计时；`summary.csv`：每组 min/p50/p95/max；`validation.tsv`：误差、输出校验和及基准资源；`environment.txt`、`run_time.txt`：工具链/环境和全流程资源。复跑会更新这些结果；编译产物在本目录临时子目录中，脚本退出自动删除。随机输入由公布的种子和源码重建。
