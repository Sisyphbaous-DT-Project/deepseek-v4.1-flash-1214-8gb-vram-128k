# P01 跨微批专家复用：下一步工程路线

**建议先把 CUDA 的单次权重上传接到两个微批，做成单层可归因的夹具；首个端到端候选做末层/末两层，再扩到末八层，目标档为 `U=512、G=1024`。** 精确对照先保持每批的计算形状和归约顺序，再独立打开合并计算。P02 并行验证裁剪后的状态闭包；两条线各自过关后，先测 `2048/2560`，再比较 `2560/2560`、`4096/2560` 和同预算的 P06 保留策略。全 40 层 CPU/G256 可作调度正确性对照，优先级低于 GPU 小切片。

本轮只读比对了两棵 `engine` 源码树和研究归档，未修改文件、编译或运行模型。下文 **P** 指 `//wsl.localhost/archlinux/home/user/ds1214-lab/p01-two-layer-engine/`，**N** 指 `//wsl.localhost/archlinux/home/user/ds1214-lab/inferssd-7da63328aa6d46462cc29ca2a6101402dca167dc/`，**R** 指 `/workspace/research/`。层号从 0 开始。`U` 是 Attention 物理微批行数，`B` 是一次专家执行提交的 token 行数，`G` 是权重复用跨度，`M_e` 是某一专家实际命中的激活列数。

## 1. 当前 P01：跨两批复用的是权重，两批仍分别计算

**源码已证实。**

| 改动位置 | 当前行为 |
|---|---|
| P/engine/src/llama-context.cpp:5845–5885（本地记录 `//wsl.localhost/archlinux/home/user/ds1214-lab/p01-two-layer-engine/engine/src/llama-context.cpp:5845`）、P/engine/src/ssd/prefill-tail-pair.inc:1–70 | 有输出的本次 `decode_batch` 首批先尝试 `process_dsv41_prefill_tail_pair()`。`INFERSSD_P01_TAIL_PAIR_MIB` 开启；要求 DeepSeek 4.1、单执行器、单序列 0、因果文本 Prefill、宿主缓冲和两批覆盖本次输入。`prefill-pair.h:13–43` 检查两批的绝对位置、batch index、序列连续及输出映射。旧的 `INFERSSD_P01_SPLIT`、`INFERSSD_P01_PAIR` 是独立实验入口，见 `llama-context.cpp:4526,4681–4752`；不能用旧 `PAIR` 的合批形状解释检查点 297。 |
| P/engine/src/models/models.h:266–310（本地记录 `//wsl.localhost/archlinux/home/user/ds1214-lab/p01-two-layer-engine/engine/src/models/models.h:266`）、P/engine/src/models/deepseek41.cpp:1500–1527（本地记录 `//wsl.localhost/archlinux/home/user/ds1214-lab/p01-two-layer-engine/engine/src/models/deepseek41.cpp:1500`）、`deepseek41.cpp:1584–1625` | `prefill_exports` 携带 norm、residual、pre/post、comb、真实有序 ID/权重及共享索引；`prefill_layer_output` 携带 HC stream、`pre_mix` 和索引。生产图先完成切点的 Attention 和路由；FFN 消费图复用 `build_moe_ffn_from_routes()`。索引交接携带源层、选择数及 raw 宽度。 |
| P/engine/src/ssd/prefill-tail-pair.inc:243–378 | 先按原物理批顺序分别跑两个前缀，停在尾段第一层的专家执行前；然后按层推进，每层先消费 A、B 的专家，再各自跑到下一层的专家就绪点。末层分别产出 logits，按原顺序发布。各片有独立 scheduler/图缓冲，交界做宿主 tensor copy，计算后同步。 |
| P/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:645–721、`:5155–5259,5398–5409,5454–5469,5672–5688` | `pair_entry` 保存三角色的对齐读取范围和偏移。第一批在 VRAM、只读 RAM 均未命中后，能装下完整专家的直接读入 pair arena；第二批核对专家的文件、偏移、长度及载荷范围，命中才跳过读取。`pair_calls=2`；`hold_after` 可保留**分配**供下一层重用，层间清空**专家内容索引**。`*_DEMAND` 通过 host ledger 按实际需求页提交；`*_ARENA` 预分配给定 cap。拒绝分配可令该层照常读。接口登记见 `cpu-sink.h:55–57`、`ggml-cpu.cpp:1013–1020`。 |

`diff -rq` 同时定位到 `llama-graph.{h,cpp}` 的路由拆分、`llama-{context,kv-cache,kv-cache-dsv4}.{h,cpp}` 的交接/事务、`ggml-backend.{h,cpp}` 的 prepared allocation、`src/ssd/prefill-{handoff,handoff-tensors,pair,tail-view}.h`、路由观察及 telemetry、`engine/tests/ssd/` 夹具和 `test-llama-archs.cpp`。两树间 **CUDA grouped 实现及 `cpu-prefill.cpp` 未变**；末八层改动集中在调度、载荷寿命和状态交接。

**限制的来源：**

- **跨度 256 是实测档位。** `can_replay_tail_pair()` 硬性要求正好两个物理微批；检查点 297 用 `128+128`，尾窗 `128+64`。源码约束是两批及其 KV 几何，没有通用的 256 行常量。P/engine/src/llama-kv-cache-dsv4.cpp:2079–2104；R/36-Prefill源码研发与实测门槛.md:2158–2177（本地记录 `/workspace/research/36-Prefill源码研发与实测门槛.md:2158`）。
- **CPU 和末八层是显式准入。** 图后端要求 CPU/ACCEL 且宿主 buffer；pair sink 另拒绝 `has_gpu` 和 lookahead。`*_LAYERS` 只选 2/4/8；八层要求 40 层、CSA 容量 `≤16384`、相同共享 KV owner/压缩比，尾段内索引源按 32/36 分组，并限制中间层的 owner/Engram 副作用。直接改 `8→40` 会跨过不同的 KV、检索、压缩器和 Engram 依赖。见 `prefill-tail-pair.inc:3–18,110–126`、`cpu-sink.cpp:5200–5228`。
- **回退区分提交前后。** 有历史时用 `*_STATE_MIB` 限额：短且连续的保守形状可以做序列 checkpoint；`*_UNDO=1` 保存会被覆盖的 raw、CSA/index 和 compressor 行及其分配元数据。两批 raw 写槽须互不重叠；重用旧槽还需满足滑窗过期条件。失败先 drain，按逆序恢复并核对 generation 和前缀末位；已提交后返回错误给调用者，恢复失败清状态。当前更底层的某些 sink 失败仍走 `GGML_ABORT`，工程化前需补可恢复错误传播。见 `prefill-tail-pair.inc:25–43,87–100,193–230,246–261,389–429`；P/engine/src/ssd/prefill-tail-undo.inc:14–74；`llama-kv-cache-dsv4.cpp:1821–1844`；`src/ssd/cpu-runtime.h:909–926`。

**已有实测。** 检查点 297 使用 1,536 MiB 专家保留、16 MiB undo。同一 2K 快照续填到 4K，491,520 项有序 Top‑6 ID/权重、十行全词表 logits、状态/续接对照逐位。读量 `444.079→404.618 GB`，逐层 I/O 等待合计少 `4.032 s`；专家计算 `160.442→160.484 s`，构图/预留 `1.735 s`、显式复制 `0.493 s`、图缓冲峰值 `1.339 GB`。请求续填 `299.219→300.921 s`，慢 `0.569%`。这些计时覆盖范围不同，不能用已记录的复制和建图时间直接解释整段差值；结论是**现有实现已证实减读，尚未减少计算或请求墙钟**。见 `R/36…md:2158–2177`。

## 2. 扩大 G：先改合法执行前沿，再改消费宽度

**源码已证实。** 原版 `decode_batch()` 对当前 `ubatch` 跑完所有层，再 `mctx->next()`；512 是当前基线的物理档。CPU `ssd_cpu_prefill_run_activation()` 每次拿一个完整的层/批输入，以 `token×rank` 倒排专家、同步流式消费并归约，调用返回前需要填好当前图输出。单改 `-b/-ub` 或让 sink 在同步回调里等下一微批，会改变图形状，或让下一批路由永远到不了。见 N/engine/src/llama-context.cpp:5494、`:5780`；N/engine/ggml/src/ggml-cpu/ssd/cpu-prefill.cpp:323–416、`:723–839`。

**工程建议。**

1. **把挂起放在图调度器与 FFN 的交界。** 每个 ready slice 拥有 `{请求/序列 generation, 层, 原微批, 绝对位置, ordered Top‑6, 后端/归约标签, tensor view, KV/layout 版本}`。将它们放入按层与专家索引的队列。封组后可选两种消费：`B=U`，逐切片执行并延迟归还权重；或在多片已 ready 时一次提交路由并集，按专家切 tile 后回填各片输出。缺额、超时或容量压力时封小组。不能让未 ready 的未来路由参与在线决策。
2. **图缓冲按前沿复用，专家池按最后读者释放。** 用可复用的前沿缓冲保存 HC、`pre_mix`、必要残差/混合及索引；专家输出完成后按原微批交给下一段，释放上一层的激活和部分和。避免把当前 `passes[2][depth-1]` 直接放大成 `passes[N][39]`。专家载荷键应包含模型、层、专家、三个角色的布局/文件范围；RAM、pinned staging、设备槽分别跟踪最后 CPU 读者、H2D 完成和最后 GPU kernel。P06 接的是同一载荷的有界租约，P02 可复用已经退场的激活/图页；**只在释放事件实际到达后复用物理额度**。如果维持原版 microbatch-major 顺序，某层的跨批 carry 会穿过中间层，不能套用单活跃层的容量模型。
3. **预算在写状态前预留，溢出走有界 streaming。** RAM 同时计活跃专家、前沿、输出、undo、ring/pinned 和下一批在途；VRAM 同时计图/KV、常驻专家、group scratch、pass buffers、设备槽及旧新重叠。D02 通过同一个 host ledger/VRAM reclaimer 调配；策略应先选已有 VRAM/RAM lease，再覆盖新冷载荷，同一专家不同时为 pair、P06、Decode RAM 分三份。首轮同预算对照应关闭 seed/lookahead，锁定缓存配置；恢复 D02 动态档后再测冷 Prefill 与后继 Decode 的重暖。源码锚点：`P/engine/src/ssd/cpu-runtime.h:451–495`、`P/…/cpu-sink.cpp:5398–5409,5634–5636`；`N/engine/ggml/src/ggml-ssd/host/{arbiter.h:64,ledger.h:212–224}`；`N/…/ggml-cuda/ssd/vram-tier.cpp:1390–1456`。
4. **全 40 层要有每层的实际读写前沿。** 对同层相邻微批保持绝对位置因果顺序；raw 槽覆盖前确保旧读者已退场，或显式 pin/version。压缩 owner、C2 未闭组、Engram 的前序、检索候选和 query 对应关系都进入交接合同。失败后 drain IO/DMA/graph，再从完整 checkpoint 或全层一致边界恢复；前半计算完成、后半尚未完成时不能发布快照或 logits。每个请求独立初始化路由队列、临时 lease 和累加区。

**跨度换算与容量估算。** 固定 `U=512` 时，G=1024/2048/2560/4096/8192 对应 **2/4/5/8/16** 个微批；32 批对应 `G=16384 @ U512`，或 `G=8192 @ U256`。以 5120 hidden、F32 计，每 512 行的四路 HC 为 **40 MiB**；按 13 路前沿向量代理为 **130 MiB**。从 G2048 升至 G4096，多约 **160–520 MiB**；升至 G8192，多约 **480–1560 MiB**。CPU 当前若把 G8192 直接作为一次 `B`，`routed_output` 一项 `B×6×5120×4` 就是 **960 MiB**。固定 B 或分 tile 可以限制这项。归档的最大单层冷并集见到 **2.706 GiB**，而 1,536 MiB 是现有实验的**保留 cap**；扩大后应按实际三角色对齐字节封组，满组放不下就流式消费，禁止为了保留而耗光 ring credits。见 `N/…/cpu-prefill.cpp:238–249`；R/38-非对称专家复用与自适应分组.md:18–23,56–76（本地记录 `/workspace/research/38-非对称专家复用与自适应分组.md:56`）。

### P02 协同

**源码和归档已证实的前置：** 第 20 层必须对所有新位置发布共享主 KV、index K 和精确 compressor 状态；私有 raw 写入、实际 Attention/FFN 查询、共享 owner 写入是三个行域。后继检索源 24/28/32/36 要按同一绝对查询位置读取候选并重选；继承层只能继承同位置的选择。物化过未来历史后，也要保留原微批的可见历史、mask 和候选分支。

**数学推导：** 滑窗 128，每反推一层最多左扩 127。后半 20 层仅末位 logits 需要 2541 行；保留每层最后 134 个精确 raw 位置的研究合同需要 2547 行，向上取整为 **2560**。矩形左端的中间行可能缺真值前驱。执行器应按层算有效闭包，只用真值行形成 Top‑6、放置和状态，或明确提供 halo；保持原微批边界，尾部切点落在批内时切其合法行域。先单序列、冷填、末位输出；前缀命中、多个输出、回滚和 draft taps 另加观测根。见 R/agents/wave-06/p02-multilayer-release-analysis.md:7–38,57–67,98–103（本地记录 `/workspace/research/agents/wave-06/p02-multilayer-release-analysis.md:57`）。

## 3. CUDA：一次上传能跑多个 256 列块，首版复用现有内核

**源码已证实：**

- **已有底层接口。** `ssd_vram_prefill_api` v12 的 `prepare/launch/finish/cancel` 管一个层的专家并集，以 token-major `[ntokens][nslots]` 索引专家；`ssd_vram_prefill_transient` 接 RAM lease 或 SSD ring 的 `wait/return/probe` 回调。整次 launch 限 `nslots≤16`、对应 route 数及整型检查；设备 pass 按公告行数预约，路由 capacity 由 tier 按 `rows×16` 预留。没有固定的 512 整批上限，但 GPU 有效行不能超预留。见 N/engine/ggml/src/ggml-ssd/gpu/vram-tier-api.h:118–138、`:224–247`；N/engine/ggml/src/ggml-cuda/ssd/vram-tier.cpp:1390–1427、`:1650–1672,2791–2859`。
- **一次上传可消费该专家在本次 pass 中的全部有效列。** `group_engine::compute()` 以 `chunk=256` 循环，每块做 gather/量化、up/gate、激活、down、scatter，最后一块后才记录 `done`。因此 `M_e=2048/4096` 可分别拆为 8/16 块；这是源码能力，待目标几何实测。两次独立 `launch()` 之间，临时槽没有跨 pass 的专家驻留承诺。现有测试已含一个专家吃满 300 行的两块用例。见 N/engine/ggml/src/ggml-cuda/ssd/group-compute-adapter.cu:120、`:503–585`；`N/engine/tests/ssd/test-ssd-vram-group.cpp:419–425`。
- **IQ1_S / IQ2_XXS 可按每层的 gate/up/down 格式接入。** 五片目标权重的 120 个角色张量为 88 个 IQ1_S、32 个 IQ2_XXS；单专家约 6.912–9.124 MB。group adapter 对不同角色选择 operand，gate/up 同类型可共用量化输入；`group-matmul` 按设备/格式/列数走 MMQ、MMVQ 或反量化到 FP16 后 GEMM（FP32 累加）。首版复用 `chunk=256`，无需新增大 M 内核；如果为更大单块提高 `chunk`，scratch 随之增长，现有 warm-up 还会遍历 `1..max_columns` 实际发射，应另行处理。见 R/03-架构与权重实证.md:13（本地记录 `/workspace/research/03-架构与权重实证.md:13`）；`N/…/ggml-cuda/mmvq.cu:1744–1772`；N/engine/ggml/src/ggml-cuda/ssd/group-matmul.cu:91–103、`:144–182,214–267,341–395`。
- **两种释放事件。** 独显两个临时设备槽交替使用，下一份权重等该槽最后一条计算链完成才覆盖；来源为 SSD ring 时，H2D 完即可归还 host credit，原地读取则等 kernel（及需要的 seed 拷贝）。锁页拷贝可在 stream 上等；pageable 源有宿主同步成本。整 pass 的 GPU 固定 scratch 另计，F32 输入与累加器加 `16 routes/row` 元数据的**每侧**容量在 B=1024/2048/4096/8192 时约 **40.1/80.3/160.5/321 MiB**：设备侧一份、pinned host 侧一份。还要加双权重槽、产品 scratch、缓存、图/KV；CPU sink 的 routed 输出也要单列账。见 `vram-tier.cpp:1674–1796`、`group-compute-adapter.cu:246–297,346–389,628–633`。

**正确性的主要风险是归约和内核形状。** GPU `group_scatter` 按实际专家发射顺序加权累加；CPU 在 GPU partial 之后按 CPU rank 顺序加剩余项。两批各自的 GPU 专家顺序可能相反，单个并集顺序无法同时复现。首版比较时冻结**逐路由的后端、专家顺序、格式、每专家列切分/内核**，并核对实际派送；固定“GPU 专家个数”不够。要让任意顺序的批共享上传，后续可按 tile 保存必要的路由贡献，然后用参考顺序和参考浮点操作重放；这项缓冲及同步要单独计价。改变 B 后若有位差，先定位到产品内核、scatter 或 merge 的首差，再决定是否作为独立数值变更审批。见 `group-compute-adapter.cu:76–115,538–569`、`N/…/cpu-prefill.cpp:649–675,831–839`；R/36-Prefill源码研发与实测门槛.md:1627–1635（本地记录 `/workspace/research/36-Prefill源码研发与实测门槛.md:1627`）。

### 收益数量级

**已有实测校准：** 8K 原生 CUDA 续写 TTFT `272.103 s`、专家读取 `698.831 GB`；逐层 CPU 专家计算合计 `132.680 s`、I/O 等待 `98.522 s`。按题给计数，GPU 已覆盖 83.6% 路由；CPU 剩 `322,300` 条、`61,677` 专家次，平均 `M=5.22`。同机短测 WSL 大块直读约 `3 GB/s`，pinned PCIe 约 `13 GB/s`。GPU 自写 IQ1_S **单投影合成核**的驻留墙钟约 `0.74 TMAC/s @ M1`、`3.0 TMAC/s @ M8`；真实三投影混合格式应使用 grouped 的 per-expert CUDA event 重新拟合。来源：R/34-WSL实机基线与实验记录.md:188–193（本地记录 `/workspace/research/34-WSL实机基线与实验记录.md:188`）、`R/36…md:49`、R/02-硬件与访问实验.md:22–28（本地记录 `/workspace/research/02-硬件与访问实验.md:22`）、R/agents/wave-03/iq-gpu/解读.md:14–25（本地记录 `/workspace/research/agents/wave-03/iq-gpu/解读.md:14`）。

**数学估算：**

- `3×5120×2304=35.39 M MAC/route`，CPU 剩余路由约 **11.41 T MAC**，按 132.68 s 折算约 **86 GMAC/s**。若在目标 mixed-format GPU 上测得有效 `0.5/1/2 TMAC/s`，这部分 kernel 服务量约 **22.8/11.4/5.7 s**；是假设情景，额外 GPU 排队、激活搬运、合并及上传都另计。若原有 61,677 专家次每次都另外上传一份、且没有跨批去重，按 6.912–9.124 MB/专家，权重约 **426–563 GB**，在 13 GB/s 下独占链路约 **33–43 s**。因此优先把多列集中到已上传对象上，并单独计 `ΔH2D`；把 CPU 漏专家一律搬去 GPU 会增加与现有 83.6% 路由的竞争。
- 时间先用 `收益 ≈ α·Δ读字节/β + 可暴露的 CPU 时间减少 − 新增 GPU/H2D/同步/图交接开销` 筛选，最终以资源时间线的关键路径判断。**离线回放**：冻结路由及冷热标签，16K 检索在同一 P02 尾段假设下，`2048/2560 → 4096/2560 → 8192/2560` 读量 `211.981 → 133.238 → 89.560 GB`。若 `β=3 GB/s`、`α=0.5–1`，两步分别有 **13.1–26.2 s**、**7.3–14.6 s** 的减读时间机会，尚未扣成本。尾段 `2048+512→2560` 相比统一 G2048，在两条 8K 和一条 16K 少 `21.2–25.5 GB`；若已有 192 槽 P06 carry，再合尾只额外少 `0.186–1.238 GB`。两者覆盖了许多相同的重复读取。见 R/38-非对称专家复用与自适应分组.md:7–23,40–54,72–76（本地记录 `/workspace/research/38-非对称专家复用与自适应分组.md:40`）。

## 4. 增量顺序与退出门槛

以下是**推荐路线和预期机制**，端到端收益须实测。

| 顺序 | 切片 | 预期收益、风险和验证 |
|---|---|---|
| 1 | **单层 CUDA 双批夹具**：先 `2×256`，再 `2×512`；对照逐批、共享上传、合并 B | 最快判定一份权重是否真的少一次上传、是否比逐批更快。使用 `vram-tier.cpp:1650–1796` 的真实 worker 和 `test-ssd-vram-group.cpp`。先过固定位级/释放/预算门，再看 CUDA event、DMA、字节与调用墙钟。 |
| 2 | **首个端到端候选：末层/末两层 → 末八层；G512/1024** | 最大限度利用当前尾段查验基线；重点减少 `prefill-tail-pair.inc:163–238,243–378` 的 scheduler、同步及跨图全量复制。对照同后端同分派 `G=U`、`G=2U` 保持 B、`G=2U` 扩 B；仅在正反序结果均有可归因 TTFT 改善时扩范围。若精确合并卡在归约，保留同批几何、只复用载荷作为强对照。 |
| 并行 | **P02 先独立裁剪**：38–39 → 32–39 → 20–39 | 直接减少需执行的 Attention/FFN 行，并可能减少冷并集；最高风险是少写 raw、未来历史进入可见集、候选列错位。先测 >129 行的两层原型、同位置中间张量、原生快照交叉恢复和固定追加；第 20 层全长 owner 发布单独验收。见 `R/agents/wave-06/p02-multilayer-release-analysis.md:114–134`。 |
| 3 | **全层前沿 + P01×P02**：先固定 B=512，再测 `2048/2560`、`2560/2560`、`4096/2560` 与同预算 carry | 全层分阶段过 owner/Engram/C2 边界，CPU 小几何做精确对照。相同裁剪域下比较 G，相同 G 下比较只裁剪，最后比较联合；8K/16K 稳定胜出再试 8192。全 40 层 CPU/G256 可保留为正确性夹具，其已证实的性能机制只有减读。 |

**统一验证门槛：** 固定 token IDs、原 U、图/注意力分派、线程、缓存总预算及冷暖状态。精确档逐层比较 `(绝对位置, rank, ID, F32 权重位)`、专家输入输出、HC、完整 logits、序列状态及直接/交叉恢复后固定追加；动态性能档另报实际 CPU/GPU 分派与命中。压力覆盖非整尾批、零路由有效行、预算拒绝、ring 满、H2D 后取消、完成后新请求、raw 环回绕、C2 奇数边界、CSA 16384 门槛及真实候选分支。性能以 ABBA 的 TTFT、首次填充/前缀追加、Decode 重暖和 RAM/pinned/VRAM 高水位为准；短档胜出后再上 8K/16K、32K+、64K。失败、回退及重放的成本计入墙钟。

## 5. 可直接交给 coder 的首个任务

**任务：在独立实验工作树实现“一个 CUDA transient 权重上传，消费两份已就绪微批”的单层夹具。** 从固定 `7da63328…` 的 `vram-tier.cpp::launch_prefill()` / `run_group_prefill_worker()`、`group-compute-adapter.cu::group_engine::compute()` 和 `engine/tests/ssd/test-ssd-vram-group.cpp` 入手。先用两个有所有权的 F32 slice 和完整 Top‑6 喂现有 `prepare→launch→finish` 管线，实现分片输出回填及事件计数；仅在现有接口表达不了切片寿命或参考顺序时加内部适配。保留 `chunk=256`，本任务不改服务图、KV 布局、P02 或放置策略。

**验收：**

1. `256+256` 和 `512+512` 均有共享冷专家和仅单批出现的专家，覆盖 IQ1_S 与 IQ1_S/IQ2_XXS 混合角色；一个热点专家覆盖 >256 列。共享专家计数为**一次读取/一次 H2D**，并看到最后一个计算块完成才归还设备槽；host ring credit 按实际 DMA 事件归还。
2. 用同 CUDA 后端、同内核切分、同归约顺序的两次独立调用作逐位对照。另加两批 GPU 专家顺序冲突的红例；精确模式必须保持参考顺序或明确拒绝该合并，不能用容差代替精确验收。
3. 注入预留拒绝及 staging/中止故障；验证无残留 credit、事件、输入或输出，后继请求正常。交付逐批与合组的专家数、routes、读请求/H2D 字节、kernel/DMA/wait、调用墙钟及峰值。这个夹具通过后，再决定首个真实末层候选采用共享上传保 `B=512`，还是把 `B=1024` 作为独立性能档。