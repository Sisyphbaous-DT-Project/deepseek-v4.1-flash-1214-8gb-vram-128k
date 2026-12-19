**交接：**已完成公开仓库和本地 InferSSD 的只读源码核对，未运行 GPU／模型实验。当前研究组没有文件写入权限，报告正文附在摘要之后，请主代理保存到 `/workspace/research/agents/community-flash-8gb.md`。

## 摘要与三个最值得移植的点

社区项目的 **2.43 tok/s** 来自 RTX 5060 8 GiB、31 GiB RAM、实测 **8.2 GiB/s** 的独占 Gen5 NVMe，以及 16 GiB 锁页专家缓存。它固定的是九月的官方 HF 权重 `dba1be0…`，本地是 **1214 五片 UD-IQ1_S**；两边均走 40 层完整 Top-6，但权重、精度、存储和工作负载不同。社区磁盘版从 0.89 提升到 1.64 tok/s；311-token Prefill 仍需 17.9 秒，服务默认 700 token 批量预填，其余逐 token 送入。我们的 P01/P02 宽微批已在归档中做到 8K 176.26、128K 206.17 tok/s，值得保留这条长文优势，把移植集中在 Decode。

社区的主要收益来自**让首个专家更早可算**。原始 safetensors 中，一个专家的三块权重相邻、三块 scale 另成一段。代码维持最多两个需求专家在途，每个专家把权重切成约四段，scale 再单读；首个专家到齐便异步上传、开算，再补发下一专家。CUDA 事件分别保护主机读缓冲和设备槽。单 token 路径一次取回真实路由、跳过逐专家 `torch.where`，最后仍按专家编号归并。上游报告等待从 0.65 降到 0.31 s/token。

预测用当前 FFN 归一化输入乘相邻层 norm 权重比，再跑下一层 Gate，按带偏置的分数排出 12 个候选，默认补足两个尚不在 RAM 的专家。公开的 **71%／65%／59%** 是跨 1／2／3 层 Top-6 的作者报告；**94%** 是已发预取后来被真实路由取走的比例，Future 未完成也计命中。上游没有提交逐专家时间戳或原始分子分母。我们的 InferSSD 已用当前层归一化前的 FFN 输入跑下一层 Gate，也已有窗口估值和溢出惩罚；D02 短续写归档中，预取令 Decode 提升 **8.61%–11.85%**，同时进程读量上升 **5.31%–6.77%**。下一步应直接量准时率、需求读受阻时间和请求墙钟。

**最值得移植的三点：**

1. **按专家完成顺序调度需求读。** 在现有读环里比较按专家完成的小窗口、按层整组发盘和现行策略；保持数值后端与归并顺序固定，用首个专家就绪时间、暴露等盘和 P95 选窗宽。GGUF 按真实 gate/up/down 页跨度排程，四分片只是候选参数。
2. **扩大预测候选，给实际发出的冷读设期限。** 在现有 Top-6 hint 之外试 Top-12，先过滤 RAM、VRAM 与在途条目，再由单盘窗口决定能发几项；将错猜放入短租约暂存区，真路由取用后再晋升。分别统计取用、准时、迟到和溢出，不按名义深度发盘。
3. **让投机宽度与缓存后的验证并集成本联动。** DSpark 用置信度决定草稿长度，目标端用完整真实 Top-6 验证；P01 共享同层权重，全接受保留验证状态，部分接受先解决重放成本。已有 35/35 草稿接受的 DSpark 样本仍只有 0.693 tok/s，近一半生成时间花在回放。优先修状态提交，再用每个最终输出 token 的物理读量与墙钟决定投机是否开启。

---

# 详细报告：DeepSeek-V4.1-Flash-8GB 源码考古与移植评估

## 1. 版本与证据

公开仓库固定于 [`60c45cc3a248e8be0495ca71873a471b3f53ed9f`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/tree/60c45cc3a248e8be0495ca71873a471b3f53ed9f)。[提交历史](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/commits/main/)只有首发和两次 README 更新；首发与 HEAD 的引擎、服务端、读盘脚本三份文件哈希相同。v1→v4 的演进来自[作者文章](https://dev.to/helgard_orlm/running-the-510-gb-deepseek-v41-flash-on-an-8-gb-gpu-and-three-bugs-that-never-raise-an-error-5647)、README 和代码注释。公开树没有历史版引擎、`route_probe`、路线轨迹、预取深度消融原始日志或已生成的结果 JSON。本文把可逐行确认的行为、作者报告和性能推算分开。

[`setup.sh:8–12,25–40`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/setup.sh#L8-L40) 固定 [HF 九月修订 `dba1be0…`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/dba1be0a40aa45a94ad051997016db3960a90277)，校验后修补参考 `act_quant` 的流水级数。社区引擎只启用文本贪心、batch=1，构建时关闭视觉与 DSpark。作者核对的 **136/136** 是优化版对社区 v1 的生成 token；无未改动官方程序整模型的同机对照。参考内核和 `wo_a` 有作者单测证据，不能直接推导本机 IQ1_S 的跨后端逐位一致性。

## 2. 读取布局与读算流水线

**定位。** [`v41_stream_v4.py:26–114`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L26-L114) 读索引和每片 safetensors 的 8 字节头长与 JSON，得到 `(文件, 8+头长+data_offset, 长度, dtype, shape)`。对每个 `(层, 专家)`，确认 `w1/w2/w3` 权重三段连续、scale 三段连续，记录文件描述符和两个头偏移。两段之间允许有间隙；不要求整层连续，也不需要重打包。代码对 scale 检查了偏移连续，同分片依赖该固定模型布局。作者记录 `safe_open` 在其环境映射 101 GB 分片遇 `ENOMEM`，引擎因此用偏移访问；这不构成“大于物理内存就不能 mmap”的通用结论。

**数据与对齐。** 每个专家权重 **17,694,720 B**、scale **1,105,920 B**，合计 **17.92969 MiB**。对跨度 \((o,n)\)，读取起点 \(a=\lfloor o/4096\rfloor\cdot4096\)，读取长度 \(4096\lceil(o-a+n)/4096\rceil\)。匿名 mmap 提供页对齐的主机缓冲，经 `cudaHostRegister` 锁页；再按实际偏移切去页头，GPU 槽恢复 packed FP4 与 E8M0 视图。主机每行含保守缓冲为 **17.94531 MiB**，14／16／18 GiB 对应 798／912／1027 个常驻专家槽，另有独立周转行。[读取与缓存：L115–255](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L115-L255)

**并发。** 普通 `_read` 走两次对齐 `O_DIRECT preadv`；实际 v4 路径 `_read_wait` 默认把权重跨度拆约四片，scale 加一片，在 64-worker 分片池中执行。外层专家池 CLI 默认 32 worker，`fill()` 只保持 `WIN=2` 个需求 Future，故数据路径名义约 10 个分片请求在途；不是发给设备的硬性 QD，末尾预取还可越过这个窗口。源码另建单线程 `opool`，当前 `StreamMoE.forward` 热路径不走它。作者说的“独立 copy thread”在公开版体现为**独立 CUDA copy stream**：主 forward 线程提交 copy。copy stream 等旧槽 compute-done，compute stream 等本专家 copy-done，读 worker 覆盖旧主机行前等其 H2D 事件。默认有 6 个 GPU staging 槽，及 `6+P` 个主机周转行（mixed 另有 RAM 池）。MoE 先排共享专家，需求读到齐一个便开始搬运；读／算可乱序，结果按升序专家 ID 归并。M=1 从真实 Top-6 直接找原权重列，免逐专家动态 `where`。[事件与 GPU 槽：L295–334](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L295-L334)；[调度与归并：L379–463](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L379-L463)。

**其他张量。** Attention、共享专家、router 等常驻 GPU；`wo_a` 以 FP8＋块 scale 保存，用时按 `convert.py` 对应公式展开 BF16。Embedding 与 FP32 lm head 在 CPU。Engram 用参考哈希产生行号，每调用先去重排序，执行普通缓存式 `pread`（每行 256 B 权重＋8 B scale），再传 GPU 解码；作者报告约 48 行、5 ms/token。它和专家共用外层读池，但统计单列。[L465–533、L607–654](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L465-L533)。

**基准口径。** [`tools/readbench.py:20–51`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/tools/readbench.py#L20-L51) 测 40 层×6 个不重复随机专家，每层同时发全组、等待全组，比较两跨度基线和 2／4／8／16 次权重分片。它测总盘吞吐，不测首专家完成、PCIe 重叠或推理。作者报告原始布局已达到盘上限的 94%–97%；这个百分比与下文的预取取用率是两项独立指标。

## 3. 跨层预测：特征、计算与准确率

当前层真路由已取到归一化后的 FFN 输入 \(x_i=\gamma_i\odot\operatorname{RMSNorm}_0(u_i)\)，其中 \(u_i\) 是该层 attention 与超连接处理后的 FFN 归一化前输入。预测用：

\[
\widehat x_{i+1}=x_i^{\rm FP32}\odot(\gamma_{i+1}/\gamma_i),\qquad
z=\frac{W_{i+1}^{\rm FP32}\widehat x_{i+1}}{\tau_{i+1}},\qquad
\widehat C=\operatorname{Top12}\bigl(\sqrt{\operatorname{softplus}(z)}+b_{i+1}\bigr).
\]

实现同时支持 softmax 和 sigmoid 分数分支。比值启动时计算，推理用当前路由 ID 和预测 ID 拼接、一次 `.tolist()` 搬回主机。模型 \(D=5120,E=384\)，每层 hint 是 **1,966,080 MAC**（约 3.93 MFLOP），39 个相邻预测约 **76.68M MAC/token**。这是算术量；GPU 启动、FP32 权重转换、额外读 gate 权重和同步的实际成本仍需独立计时。没有训练、没有未来 token 特征、没有多层预测链；近似来自沿用当前激活，跳过其后 FFN、超连接及下一层 attention 的状态变化。分数偏置用于选择，真实路由权重取未加偏置分数、按配置归一化／缩放。预测不改专家 ID 或权重。[实现 L382–405、L655–659](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L382-L405)；[参考 Gate L792–827 与 Block L980–994](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/dba1be0a40aa45a94ad051997016db3960a90277/inference/model.py#L792)。

README 报告跨 1／2／3 层 Top-6 为 **71%／65%／59%**，注释指向未提交的 `route_probe`。可复现建议口径是 \(\sum|\widehat S_6\cap S_6|/(6N)\)，另报整集合一致率、rank 条件命中及去驻留后的精准率；公开资料不足以确认探针的原始聚合细节。更高的 Top-2 实际读入取用率和 Top-6 覆盖率可以同时成立，两者分母、排名截面和缓存条件不同。

**本地增量。** `/home/user/ds1214-lab/d02-linux-budget/engine/src/models/deepseek41.cpp:1423–1458` 已把**归一化前** `ffn_pre` 送进下一层 hint；同树 `engine/src/llama-graph.cpp:2078–2112` 直接应用下一层 RMSNorm、FP32 路由 matmul、评分与偏置，取 `n_expert_used` 个结果。它与社区公式共享“保留当前 \(u_i\)”假设，绕开从已舍入 \(x_i\) 反除 \(\gamma_i\) 的问题。优先扩大候选宽度、复用现有计算图并测同步成本；先比较现有 Top-6 与 Top-12，保留实际发盘上限作为独立变量。

## 4. Idle-gap 预取、94% 与惩罚策略

[`v41_stream_v4.py:182–243,410–462`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/v41_stream_v4.py#L182-L243) 的调度按真实需求优先填窗口。等当前层 `todo` 空，且 `len(inflight)+unfinished_prefetch < WIN`，才尝试下一层；最后 `pf_fill(final=True)` 无条件绕过窗口检查，仍受候选、P 和可用槽约束。所以实现观察的是**软件队列余量**，可在最后需求读尚未全完成时发出，也可能延伸到下一层。`--pf=2` 是一层前瞻、每层最多两条新预取的服务配置，CLI 默认关闭。Top-12 中 `cached/pending` 默认不占预算，可继续向后补足；`--pf_count` 令其占预算，`--pf_touch` 可把已在 RAM 的猜测条目移到 LRU 尾，两者默认关闭。P=3/4 更慢是作者实测方向，公开资料未给两档数字。

`pf_read` 在提交预取时增一；真实 `submit_one()` 从 `pend` 取到同一层同一专家就增 `pf_hit`，不测 Future 是否已完成。未采用的条目由 `drop_pf()` 等 Future 后计 `pf_waste`，disk 释放行，mixed 留作普通 LRU。正常排空可用 `pf_hit/pf_read`（或 `hit/(hit+waste)`）解释作者的 **94%**；当时的确切计数未公布。`TT["disk_s"]` 累加被消费读取的工作时间，可能并行重叠；`wait_s` 只计主线程等待 `FIRST_COMPLETED` 的区间，错猜 drain 等待未单列。`disk_bytes` 是载荷（需求＋预取），不是包含页填充、Engram 与后台读写的设备物理计数。

社区 mixed 是全局 LRU：插入时保护当前层真实需求和 pending；未取用条目也占池，淘汰前期热点的代价没有显式估值。disk-only 错猜到层尾才退槽。没有 deadline、取消队列、错猜负分和 spill 独立计量。

**本地已有更成熟的控制面。** `/home/user/ds1214-lab/d02-linux-budget/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:1345–1405,1570–1686` 在需求结束时开窗口，下一层真路由到达时关窗、丢未启动错猜、提升仍需的段并单计 spill；用新颖 rank 历史、窗口分布、读时和 RAM 槽决定准入。`engine/ggml/src/ggml-ssd/place/runtime-policy.h:334–363` 实现 \(\hat p=(s+1)/(n+2)\)，对已经发出的读按剩余比例 \(r\) 加权：

\[
V(w)=p(1-r)-(1-p)(1-q)\,r,
\]

其中 \(q\) 是目标层无新需求读的概率；未发即关窗的项取零。在现有窗口评分上比较“严格空闲”和“尾部留一个需求信用的早发”，共享所有读者的物理字节与在途额度。记录 `issued→taken→ready_at_demand→critical_wait_saved`，并列报告 `cancelled`、`spill_us`、独有主机/设备驻留、后续命中和误淘汰。

## 5. 速度账与本地组合

| 社区版本，作者报告 | 纯磁盘 tok/s | RAM 14 GiB tok/s |
|---|---:|---:|
| v1 基线 | 0.89 | 1.17 |
| v2 读／传／算重叠 | 1.27–1.30 | 1.42–1.67 |
| v3 单行快路径 | 1.35 | 1.95–1.98 |
| v4 P=2 | 1.64 | 2.28–2.34 |
| v4 18 GiB ／在线 16 GiB | — | 2.37–2.41 ／ 2.43 |

社区盘冷载荷 \(240\times17.92969\text{ MiB}=4.20227\text{ GiB}\)，8.2 GiB/s 下约 **512 ms/token**，v4 磁盘版墙钟约 **610 ms/token**；两者约 98 ms 的差额包含关键路径、额外读与口径差，不能全归给计算。混合版 **412 ms/token** 需要 RAM 真正减少物理读取。纯磁盘下预读成功只是把字节提前；极端口径下若每个相邻层都确实发足 P=2，最多 78 条预读，94% 取用约提前 73 条真实专家、占当步路由 **30.6%**，它们不从盘流量扣除。v3→v4 磁盘版墙钟从 741 降到 610 ms，不能直接以这两个时间反解缓存命中率。

**SSD expert mmap × D02。** 本地 `--mmap --defer-experts` 用于映射、推迟专家触页与文件端元数据索引；SSD sink 需求读取可沿 direct I/O 与 Linux ring，不能把所有冷读解释为 mmap 缺页。锚点：`/home/user/ds1214-lab/d02-linux-budget/engine/src/ssd/model-source.cpp:62–83,118–132`、`engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:669,2343`、`engine/ggml/src/ggml-ssd/io/linux-ring.cpp:160`。五片 GGUF 以各角色真实偏移与对齐范围为准，按文件身份和页跨度聚合；社区相邻矩阵布局、CUDA FP4 kernel、全量 pinned RAM 和“4 片”参数都不宜照搬。以 `113,615,847,424 B / (63×240)` 复算本地冷样本约 **7.51 MB/专家、1.80 GB/生成前向**。优先通过三个角色的完成事件发布专家就绪，加入代际和页租约，CPU/GPU 分派固定后再测缓存或流水线。D02 短样本无专家 VRAM 池时，0→1280 MiB 的两轮吞吐约 **1.044→1.397／1.050→1.389**，读量 **113.616→77.335 GB**；固定 token 的 `00/10` 九份 logits 位级同一。打开动态 GPU 池的部分对照出现路由和数值漂移，第一轮应保持同计算后端与同累加方式。证据 `/workspace/research/37-Linux内存预算与三级缓存.md:98,130,227`。

**RAM／VRAM 联合策略。** 先复用 D02 的 ledger、slot、代际、租约和回收机制；冷预测先入小型暂存队列，真正取用才晋升；新开销同时扣 pinned、在途 staging、Windows／WSL 可见余量及核算中的页缓存。RAM 用“预期省掉的 NVMe 暴露等待／字节”准入，VRAM 用“预期省掉的 RAM→GPU 与算子等待／字节”准入；同一专家的双副本只有重复热读、短租约或可核验降级需求能赚回成本时才保留。需要按任务与可见窗口训练估值，再用留出确认。社区 16 GiB pinned 主池不适合作为本机默认预算；本地 8K 归档也出现增 RAM 后少读、墙钟反增的单组结果。

**P01 × P02。** 多行一旦真路由可用，按同层专家并集读一次，保持每个原行的计算与归并几何，最后消费者完成再释放。预测仅照顾将被消费的行或 slice；Prefill 已覆盖固定 Top-6 的大并集时，按预测扩张整个并集往往无收益。P02 行域依赖 `complete[39]=2`、`raw[l]=complete[l]+127`、`complete[l-1]=raw[l]`，层 20 全域发布共享历史；这属于本地的依赖裁剪。禁止复用其末位输出假设来裁掉投机验收所需的多个 logits、DSpark tap 或状态前沿。以 `/home/user/ds1214-lab/p02-request-hybrid/engine/src/models/deepseek41.cpp:1520` 和 `/workspace/research/agents/wave-06/p02-request-tail-design.md:16` 为切点。宽微批可能改变浮点归约，归档 64K/128K 已见 token 变体；精确版先固定形状再验。

**服务器和上下文边界。** [`ds41_server.py:27–44,112–129,150–215`](https://github.com/helgard-orlm/deepseek-v41-flash-8gb/blob/60c45cc3a248e8be0495ca71873a471b3f53ed9f/ds41_server.py#L150-L215) 的默认 8192 context 限制会压输出预算或拒绝过长请求。700 是整段 Prefill 上限，后缀逐行推理，未从 prompt 中丢弃后缀；attention 的 256-query 分块和 HC 的 128-position 分块属于显存峰值优化。作者的约 30 MiB 快照复用历史，记录 KV、压缩尾、索引和 Engram 状态，按代码哈希和 token 前缀匹配。建议借鉴按代价选择是否恢复的思想；本机单盘上快照写、专家预取与验证走同一 I/O 预算，版本键还应绑定权重标识、tokenizer、后端/算子语义及上下文布局。社区的路由预测和流水线不依赖故意删上下文或改量化；其绝对性能则依赖短任务、参考 FP8/FP4 路径、Gen5 带宽和缓存。

## 6. 单盘超越方案与验收指标

对一次投机验证 \(d\) 个草稿，层 \(l\) 的新增冷读为
\[
B_l(d)=\operatorname{bytes}_{\rm aligned}
  \left[\left(\bigcup_{j=0}^{d}S_{l,j}\right)
  \setminus \bigl(R_l\cup V_l\cup F_l^{\rm ready}\bigr)\right].
\]
物理总账须加上已发预读（包括命中的字节）、错猜、回放、Engram 和其他 I/O，各路径按物理跨度去重。对同一阶段，下界取盘服务、H2D、关键计算的最大值，端到端则逐层计无法重叠的依赖间隙、回放和同步。以正常输出一个 token 为基线，验证方案比较的是 \(\mathbb E[Y]/\mathbb E[T]\)，其中 \(Y=1+A\)（边界按实际输出计），\(A\) 为接受的连续草稿数，\(T\) 包括 draft、验证、状态提交／回放与同步。置信度估计 \(P(A\ge j)\)，用 \(1+\sum_jP(A\ge j)\) 估每轮产出；遍历允许深度，在真验证前选择预期产出／墙钟最高的档。预取的排序可再乘“候选所在行有用的概率”，只改变 I/O 优先级；已经进入验证批的真实行仍按精确目标前向完成。

本地 8K 检索 ngram 档仅 **6.8%** 草稿接受、**2.71×** 读放大，Decode **1.215→0.596 tok/s**；模板续写 **77.9%** 接受也因 FULL 回放跌至 **0.747 tok/s**。全接受免回放后同夹具 **1.291–1.413 tok/s**，读 111–113 GB，基线约 100 GB。`/home/user/ds1214-lab/p02-spec-fast/engine/tools/server/server-context.cpp:3264–3320` 有全接受快路径，部分接受仍恢复并逐行 replay。在 DSV4 的滑窗覆盖、压缩递推、索引、Engram 与 tap 版本都验证以前，不能把“只裁尾部 KV”视为安全提交。DSpark 归档 `spec-copy2048-draft-dspark-20261217T020647Z-LSykHq` 实际 prompt 2675 token，35/35 接受，**93.88 GB／48 输出，0.693 tok/s，34.80 s 回放**；这是单个短任务，不能把它的接受率外推到检索。先独立复核 DSpark 与全接受保留状态的组合，再用写集撤销或批量 replay 处理部分接受，最后加 D02 和动态深度。

以归档有效盘速 **2.5–3 GB/s** 为例，单盘 **3 tok/s** 的理想物理预算只有 **0.83–1.00 GB/最终输出**，**5 tok/s** 只有 **0.50–0.60 GB/最终输出**；计算与回放未隐藏时还要更低。长文 64K 实际约 1.086 GB/生成前向与 1.029 tok/s，说明减冷读与压注意力、同步和算子三者需要并行推进。当前较可信的推进顺序：

1. 用已有轨迹回放需求完成序与候选 Top-6／Top-12、P=0／1／2 的等资源组合；保留不移植的原生对照，按首专家 ready、需求 P95、SSD 实际字节和设备在途量筛选。
2. 在未来经授权的实机对照中，固定后端、输入 token、路由权重、KV/压缩状态和全 logits，先验收仅更改读取调度；再开 D02 RAM/VRAM 联合准入，分开核算热复制、spill 和淘汰。
3. 最后在相同工作负载单独切换 DSpark 宽度、状态保留和缓存。短续写、8K 检索、长文各设冷/热档，报告后半 Decode、P50/P95、TTFT、每个最终输出的真实盘字节与验收状态。**优先争取同任务稳定超过 2.4 tok/s；3–5 tok/s 保持为需要实测验证的目标。**