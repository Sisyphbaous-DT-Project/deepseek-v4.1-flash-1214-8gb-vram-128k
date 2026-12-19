# InferSSD：CPU 层 Flash Attention 放置与拷贝分析

**建议：等当前 32K 基准结束，先用原版 `-fa on` 做一次 2K 逐节点诊断；有确切的往返拷贝，再试默认关闭的 FA 单节点补丁。** 已有实测证明短图上 CPU 层可以出现 **host Q、CUDA FA**，但尚无 512-token 正式微批的逐层证据。尤其要先看 Q 投影和输出投影：如果它们已经在 CUDA，将 FA 单独固定到 CPU，可能把原来的上传变成下载，再新增一次输出上传。

本报告针对你指定的 `7da63328aa6d46462cc29ca2a6101402dca167dc` 源码树。只读核查了源码和已有归档，未修改文件、编译或启动实验。

## 1. `-fa on` 的放置：已证实与待实测

- **已证实：`-ngl 8` 是 CUDA0 层 33–39 加输出头。** 装载器按 `40 + 1 - 8 = 33` 计算起点，输出使用逻辑层 40。输出头是 `output_norm → MUL_MAT → result_output`，自身没有 FA；验收时应分别确认 **33–39 的 FA 仍在 CUDA0**、**输出头的 `result_output` 仍在 CUDA0**。见 `engine/src/llama-model.cpp:5289–5317`、`engine/src/models/deepseek41.cpp:1477–1495`。
- **已证实：显式 `-fa on` 跳过 auto 门控。** auto 只预构建每序列一行的图，按 `__fattn__-<il>` 读取实际算子后端，与 `model.dev_layer(il)` 比较；首个不匹配即全局关闭。`device_kv` 在这里是变量名，实际取的是**模型层设备**，没有查询 KV buffer。这个区别对尾段共享 KV 尤其重要。见 `engine/src/llama-context.cpp:253–254,2499–2537`。
- **已证实：CPU 层 FA 有明确的 CUDA 卸载路径，单 token 也满足行数门槛。** 调度器先看预分配／view，再看权重。FA 的 `src[4]` 是 F32 sinks；当它是 CPU 权重、`op_offload` 开启，且 CUDA 支持该 FA 形状时，可走 `1.off-src…` 或 `1.off`。CUDA 对 FA 用输出行数 `64 × U`，默认门槛 32，所以 `U=1` 时已达门槛。此后调度器才扩张相邻节点、尝试兼容缓冲升级，并补齐 view 放置。见 `engine/ggml/src/ggml-backend.cpp:1035–1144,1251–1277,4371–4581`、`engine/ggml/src/ggml-cuda/ggml-cuda.cu:7493–7494,7517–7535,8431`、`engine/ggml/src/ggml.c:5656–5672,5737–5750`。
- **已实测的范围：**17-token 五片模型归档中，`q-0/1` 在 `CUDA_Host`，`attn_raw-0/1` 在 `CUDA0`。这为第 0–1 层的跨设备路径提供了短图证据；当前还没有 512 行正式图各层的 Q、mask、FA 后继放置。已有 2K A/B 复核为 **48/48 输出 token ID 相同**，Prefill **28.936 → 30.084 tok/s（+3.96%）**，Decode **+2.05%**，采样最低空闲显存 **1962 → 2177 MiB**。这是 **FA off/on** 的对照。证据：`/workspace/research/benchmarks/wsl-baseline/p03-model-flash-capture-20261215T195827Z-NcfaQu/fa-on-capture.bin.capture.tsv:2–7`；2K 两臂分别见 `/workspace/research/benchmarks/wsl-baseline/cuda-retrieval2048-20261216T151900Z-NhzX9D/server.log:1945–1946`、`/workspace/research/benchmarks/wsl-baseline/cuda-retrieval2048-20261216T152052Z-IJJAHx/server.log:1930–1931`，同目录 `response.sse:5–99`、`gpu.csv:93`／`:97`。

| 张量 | 层 0–32 | 层 33–39 |
|---|---|---|
| **Q，F32** | `wq_a/wq_b → RoPE`，可选 Hadamard，随后由 view/permute 接到 FA。短图第 0–1 层在 host；`U=512` 时投影和邻接节点也可能被卸载，须看最终 Q 生产者。 | 以 CUDA 权重为锚，预期随层在 CUDA0。 |
| **原始 SWA K，F16** | 每层自己的 CPU buffer；0–1 层直接读。2–32 层与压缩 K 拼成 `k_all`。 | 每层自己的 CUDA0 buffer；`k_all` 的另一个输入来自 CPU 第 20 层。当前调度器优先让支持 F16 `CONCAT` 的 CUDA 读取其本地 raw K，因此预期在 concat 处上传 `comp_k`。 |
| **V** | 该模型是 **K-only 存储**；同一 raw K 或 `k_all` 同时传作 K/V。FA 入口分别构造 K、V view；同源存储不自动合并两个跨设备副本。 | 同理。若 `k_all` 已在 CUDA，CPU 压缩历史是 concat 的一个输入，每个 concat 只需上传一份，FA 的 K/V view 随后本地读。 |
| **mask／索引** | raw F16 mask、raw I32 索引是 host 图输入。压缩层的 F16 `kq_mask` 是计算节点；I32 top-k 由 source 层产生，读者复用。实际设备取决于各生产者，最终 mask 不一定在 CPU。 | F16 路径可能跨 raw mask、共享 `comp_top_k_mask` 或最终 mask。I32 路径的 33–35 继承源 32，36–39 使用源 36；源 36 的 indexer 仍可能读取 CPU 的共享 index K。 |
| **sinks／FA 输出** | sinks 是每层权重，通常在 CPU；FA 输出在执行 FA 的后端。若反 RoPE／投影等消费者在另一设备，才搬输出或其后继。 | sinks 随层在 CUDA0；正常 CUDA FA 的输出也在 CUDA0。 |

表中构图与归属证据：`engine/src/models/deepseek41.cpp:627–709,1087–1116,1219–1303`；cache 分配及别名见 `engine/src/llama-kv-cache-dsv4.cpp:978–996,1036–1050,1105–1137`、`engine/src/llama-kv-cache.cpp:457–482,529–551,5436–5457`；模型实际 owner、索引源与 F16 buffer 见 2K on `server.log:36–62,220–243`，压缩比例见 `/workspace/research/agents/wave-01/arch/证据/HF-1214/config.json:59–124`。CUDA F16 concat 的支持见 `engine/ggml/src/ggml-cuda/ggml-cuda.cu:7322–7327`。

## 2. 跨设备字节：按实际边计账

以下是单序列、`D=512`、64 个 Q 头、1 个 KV 头的**每次副本载荷**。`U` 为实际微批，`R` 为 raw 视图行数，`C` 为当前压缩视图行数。配置 `-ub 512` 时的 raw cache 容量为 768 行，即 `pad256(128+512)`；单 token 仍可能引用此前较大的环缓冲，不能把 `R` 固定成 128。正常连续请求 `C` 约为 `max(256, pad256(floor(已见位置数 / ratio)))`，层 2–19 为 C2，20–39 为 C1。见 `engine/src/llama-kv-cache-iswa.cpp:65–76`、`engine/src/llama-kv-cache.cpp:5417–5457`、`engine/src/llama-kv-cache-dsv4.cpp:265–276,422,1769–1810`。

| 发生复制的边 | 每次字节量 | `U=512` | 单 token |
|---|---:|---:|---:|
| Q → FA，或 FA 输出 → 异端首个消费者 | `131,072 × U` | **各 64 MiB** | **各 128 KiB** |
| raw K 或 V 视图；压缩层则是 `k_all` 的 K 或 V 视图 | `1,024 × R`；压缩层 `1,024 × (R+C)` | raw 每视图最多 **0.75 MiB**；32K C1 每视图最多约 **32.75 MiB** | 同公式；历史载荷不随 `U` 线性下降 |
| CPU owner `comp_k` → CUDA `k_all` concat | `1,024 × C` | C1 尾段在 2K／8K／32K／64K 末端约 **2／8／32／64 MiB**，每个实际上传的 concat 一份 | 同公式；首个追加可能跨过 256 行取整边界 |
| F16 mask | raw `2RU`；合并后 `2(R+C)U` | raw 最多 **0.75 MiB**；32K C1 合并 mask 最多约 **32.75 MiB** | raw 最多 **1.5 KiB**；32K C1 约 **65.5 KiB** |
| I32 mask／索引 | raw `4U·min(R,128)`；top-k `4U·[min(R,128)+min(C,512)]` | 最多 **256 KiB／1.25 MiB** | 最多 **512 B／2.5 KiB** |
| F32 sinks | `4 × 64` | **256 B** | **256 B** |

**计数规则：**只有 `src_backend != dst_backend` 且目标不能原地读时才建副本。副本按**源张量身份 × 目标后端**复用，不按底层 KV owner 复用。`build_attn_mha` 对 K/V 分别 `ggml_permute`，所以跨到 FA 时即使共享同一底层 K，也可能产生两份。尾段每层分别构造 `comp_k` view 和 concat，不能假设一次上传供七层共享；若七个 concat 都在 CUDA 且各自上传，32K 末端合计约 **224 MiB/微批**，64K 约 **448 MiB/微批**，这笔流量在本补丁范围外。离散 CUDA 的 `CUDA_Host` 是 host buffer，不能据此将边记为零拷贝。见 `engine/src/llama-graph.cpp:3277–3285`、`engine/ggml/src/ggml.c:4029–4075`、`engine/ggml/src/ggml-backend.cpp:1304–1348,4859–4930,5849–5885`、`engine/ggml/src/ggml-cuda/ggml-cuda.cu:7511–7515`。

## 3. 最小可选补丁

**建议切口：`engine/src/llama-context.cpp:7440–7497` 的 `graph_get_cb()`。** 在既有命名和溢出处理之后、norm 放置规则之前，复用 `ggml_backend_sched_set_tensor_backend()`。`build_attn_mha()` 已在 `engine/src/llama-graph.cpp:3322–3354` 把 K/V、mask、sinks、精度全部设置到真实 FA 节点，再触发回调，这里能按模型层设备精准选择节点。

```cpp
// 试验开关：context 创建时读取 INFERSSD_FA_CPU_LOCAL=1，默认 false。
// 同时要求原始 params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED；
// 不使用 auto 探测后会改变的 cparams.auto_fa 作为资格判断。

// llama_context::graph_get_cb()，既有 spill 分支之后：
if (fa_cpu_local_trial &&
    model.arch == LLM_ARCH_DEEPSEEK41 &&
    cparams.offload_kqv && !kv_spilled_layers &&
    il >= 0 && il < (int) model.hparams.n_layer &&
    cur->op == GGML_OP_FLASH_ATTN_EXT && !cur->view_src &&
    backend_cpu && sched &&
    model.dev_layer(il) == ggml_backend_get_device(backend_cpu) &&
    ggml_backend_sched_get_n_backends(sched.get()) > 1 &&
    ggml_backend_supports_op(backend_cpu, cur)) {
    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend_cpu);
}
```

- **首片只固定 FA 节点。** 不硬编码 33，不改权重、KV owner、全局卸载阈值或 CUDA 层。`-fa on` 才能进入试验，避免同时改变 auto 的选择。现有 `llama-graph.cpp:3258–3274,3296–3319,3335–3353` 处理 SSD KV 特例；单行压缩 helper 还会明确检查 K/V 是否为 SSD KV（`engine/src/llama-attn-spill.h:763–778`）。
- **验收时区分“FA 在 CPU”与“FA 输入输出都在 CPU”。** 显式 `usr` 赋值会跳过 pass 1，但 CPU 锚点可能改变尚未分配节点的扩张；pass 3 也会尝试同 buffer type 升级。若 `U=512` 显示 Q、`k_all` 或后继仍跨设备，先核算净字节。若试验要求严格保留所有非 FA 算子放置，可另做一个**晚绑定版**：在 `ggml-backend.cpp:4584–4619` 之间、视图归属已定且尚未做存储放置时，只改被标记的 FA；要求真实输入已在 CPU、穿过 view 的直接消费者也在 CPU，或按同一副本规则模拟并确认无新增边。更新 FA 输出别名的 backend ID，打印跳过原因。若该版跳过大部分层，说明要消掉往返得搬动更大的注意力子图，应单独立项。
- **测量要保留显式赋值。** `ggml_backend_sched_reserve_size()` 会先 reset 并擦掉 `usr`；容量夹具应走 `prepare_graph → reserve_prepared → alloc_prepared`，或使用真实微批路径。见 `engine/ggml/src/ggml-backend.cpp:6150–6185,6235–6260,6685–6701`、`engine/src/llama-context.cpp:6366,6790–6806`。

## 4. 数值与长文风险

- **保持输入表示不变。** F16 KV 继续用 F16，保留 F32 sinks 和 `GGML_PREC_F32`；有 F32 KV 的其他路径保留原 cast。浮点 FA mask 必须连续且为 F16，F32 会在构图时断言；LID 内部的 F32 mask 不是直接喂给 FA 的 mask。CPU 的 `supports_op()` 对 FA 没有逐形状专门校验，首片应以本模型布局和小图数值测试作准。见 `engine/ggml/src/ggml.c:5632–5666,5737–5750`、`engine/src/llama-graph.cpp:978–991,3296–3333`、`engine/ggml/src/ggml-cpu/ggml-cpu.cpp:707–770`。
- **第一轮冻结 `GGML_FA_SPARSE_IDX=0`。** 这关闭显式 I32 图输入，保留 F16 mask；CUDA 仍能按 `n_kv_max` 在核内压紧浮点 mask。CPU 的浮点路径不使用这个上限缩短遍历宽度；32K/64K 要实测 CPU FA 是否抵消拷贝收益。I32 单独验证：现有探测要求 top-k 源支持生成算子，且源和**所有读者**都支持各自设备上的 FA，尤其关注跨 CPU/CUDA 的源 32 组；同时比较有序索引、空槽和可见集合。I32 开关还可能改变 fused indexer 路径。见 `engine/src/llama-graph.cpp:830–835,3181–3218,4110–4119`、`engine/src/models/deepseek41.cpp:958–1015,1275–1297,1316–1367`、`engine/ggml/src/ggml-cuda/fattn-sparse.cuh:9–51`、`engine/ggml/src/ggml-cpu/ops.cpp:10398–10422,10490–10508`。
- **CPU/CUDA 切换应预期舍入差。** CPU 单行可走 split-KV，分线程算局部最大值、和、V 累加再归并；多行可走 tiled 路径；CUDA 有独立的 sparse/MMA 等分派和归并。因此固定线程数、实际微批、mask 表示，对比首个变化节点。历史五片实验已经出现 **9/9 argmax 相同、仅 78/320 有序专家 Top-6 相同**的情况；该实验比较的是 FA off/on，说明输出 token 相同不足以验收数值。见 `engine/ggml/src/ggml-cpu/ops.cpp:10413–10524`、`engine/ggml/src/ggml-cuda/fattn.cu:717–756`、`/workspace/research/36-Prefill源码研发与实测门槛.md:324–334,467–480`。
- **32K/64K 要分开记录缓存、图分配区和内核工作区。** 在 `U=512`、C1、`R=768` 的末端形状，单个 F16 合并 mask 约 **32.75／64.75 MiB**，单个 `k_all` 同量级；FA 输出仍为 64 MiB。CPU FA 有线程工作区，CUDA split-KV 的部分输出可按分块数倍增。测峰值时按生命周期计，另记 RAM/RSS、CUDA arena、CUDA scratch、最低空闲 VRAM 和是否缩微批。FA 消除显式 `kq` 的容量收益属于 FA off/on 对照，不能计为本放置补丁的收益。见 `engine/src/llama-graph.cpp:3374–3422`、`engine/ggml/src/ggml-cpu/ggml-cpu.c:3222–3242`、`engine/ggml/src/ggml-cuda/fattn-common.cuh:1155–1189`、`/workspace/research/36-Prefill源码研发与实测门槛.md:179–183,313–321`。

## 5. 验证顺序与试点门槛

1. **独占资源释放后，2K 诊断。** 同一构建先做试验开关 `0/1`，两臂都用 `-fa on`、`GGML_FA_SPARSE_IDX=0`；保持模型、`-ngl 8`、512 微批、线程、专家配置及提示一致。`GGML_SCHED_DEBUG=2` 需保留 DEBUG 日志：
   - `## SPLIT #…: CUDA0/CPU # N inputs` 后列出计划复制的源和近似大小；`zero-copy` 是异端原地读。
   - 看 `__fattn__-0..39` 的设备和 `1.off`／`1.off-src`／`usr`，以及对应 Q、`raw_k`、`comp_k`、`k_all`、mask 和反 RoPE／输出投影。输入名出现 `CUDA0#…#0` 通常表示副本；**同名的 K/V view 不能按字符串去重**。
   - `=2` 会略过 view 且大小有舍入；需要逐字节归因时，用 `=3` 的 `NODE_FULL/SRC_FULL` 按 graph UID 关联，或在 `4896` 副本建立点记录源 ID、后端、层、槽与 `ggml_nbytes()`。区分启动探测、预留图、四个正式 Prefill 微批和 Decode；计划字节再用少量正式图的实际 H2D/D2H 计数或 Nsight 时间线核对。见 `engine/ggml/src/ggml-backend.cpp:1150–1247,4896–4914,5849–5885,6048–6049`。
2. **放置与数值门。** 要求 0–32 的目标 FA 转为 CPU、33–39 FA 和 `result_output` 仍在 CUDA0；对比所有非 view 计算节点，任何额外迁移都要能归因。要求 Q/输出的目标往返消失，且净跨设备字节下降；单列尾段共享 KV 与 MoE 传输。固定输入先重复各臂，再用固定 token 对比 FA 真实入参、输出、全词表 logits、完整有序 Top-6、状态保存／恢复后追加。位级要求用原始张量和 logits 字节比较。若 CPU/CUDA 输出不同，只有首差定位到目标 FA、同输入小图用独立参考解释误差、撤销放置能复原，并通过事先约定的误差与任务质量门，才继续；不能用已有的小图误差直接设模型阈值。回调诊断与计时分开，回调会切图和同步。见 `engine/ggml/src/ggml-backend.cpp:5955–5994`、`AGENTS.md:88–126`。
3. **8K → 32K。** 2K 通过后，关闭跟踪做正反顺序配对；优先 8K 检索，再做 32K。同一实际 `U`、历史位置区间和缓存设置比较 PP/TG、TTFT、请求墙钟、CPU/CUDA FA 时间、实际 H2D/D2H 时间与字节、专家路由和读盘计数，以及内存／显存峰值。归档 SHA、实际动态库、命令、设置、prompt/token、logits、Top-6、检索结果、调度与内存记录。若 32K 有自动降微批单独记录，不能把不同 `U` 的吞吐归因给放置。现有 32K off 档经历两次 CUDA 图分配失败后才完成，可作容量参考（`/workspace/research/benchmarks/wsl-baseline/cuda-retrieval32768-20261216T152316Z-FUx7um/server.log:11011–11014,16469–16472,19622–19623`）。

**收益上界与决策。** 只算 Q＋FA 输出，假设 33 个 CPU 层原来每层都各搬一次、试验后全部消失，则机会为 **4.125 GiB/512-token 微批**、**8.25 MiB/Decode token**，2K 共 **16.5 GiB**。用 2K 归档里的 SSD 调度链路参数 **6.74 GB/s** 做零重叠情景换算，约省 **2.63 s/2K**（在 68.08 s 基线上约 **4% 吞吐**），Decode 约 **1.28 ms/token**（约 **0.17%**）。这是 Q/输出项的条件上界估计；KV、mask 和同步需要实测另计，CPU FA 增加的算时也要扣除。（链路参数：2K on `server.log:304`；基线时间：`:1930–1931`。）

**值得在 32K 结束后立即做一次低成本 2K 诊断，不建议立即进入 32K 补丁长跑。** 若正式 Prefill 图证实多层存在 Q/输出往返，且单节点候选确实减少净字节、保住 CUDA 尾段并通过数值门，随后推进 8K/32K。若 Q 和输出消费者大多已在 CUDA，或 CPU 浮点 mask 路径的额外算时吃掉了节省，就停止全 CPU 层固定试点。