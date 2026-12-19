已完成源码考古与本地落点核对。研究组权限为只读，未写入 `/workspace/research/agents/community-siege-ladder.md`；下方「详细报告」可由主代理直接落盘。本次未运行 GPU 或模型推理，未修改本地源码。

## 摘要

Siege-Ladder 的 [1128.0 / 887.93 tok/s](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/README.md#L53-L71) 是作者在 RTX 5070 Ti 16 GB、64 GB RAM、Windows 11 上，用 DeepSeek-V4.1-Flash-1017 `og` 测得的服务器预填成绩：246,135 token 为两次均值，947,417 token 为单次，后者答题速度 15.23 tok/s。21.30 tok/s 来自固定续文、短上下文的逐 token 测速；服务器短上下文是 18.44–18.80。双盘主要改善冷预填；同机只读 Gen5 的 Maya 对照中，Siege-Ladder 仍达 18.62 tok/s。公开证据包含脚本、补丁和部分剖面数据；最高分的逐次原始日志与固定续文未公开。

长文档提速的主因是 **P19 层优先执行**：原路径每批穿过所有层，下一批又读一次同批专家；P19 让同一层连续处理多个微批，复用 RAM 和显存中的专家。它保存每批的 KV 元数据与层间状态，配合共享波次池、GPU 掩码和异步 carry。作者的 1M 预填从 365.78 到 777.62 tok/s，重写 Engram 文件后到 887.93；三个点跨运行，不能将总差额全归于 P19。48K 对照给出逐字节一致性证据，128K 上原路径反而更快。本地 P02 已按滑窗依赖逐层收窄，P01 已做跨批专家聚合，应先量化尚存的重复读。

Decode 有两套预测。默认 G35 用后两层路由器看当前隐状态，只将候选提前读入 RAM；G44 用岭回归拟合未来与当前输入的 logit 残差，折叠进一份预测矩阵，约 142.5 MiB。G40 再提前上传最多一个高置信专家。真实 Top-6 独立计算；关闭丢弃后，猜错只消耗资源。`exact` 默认走另一套 G2：先用已驻留专家近似推演下一层路由，再完成真实计算。公示的 `default` 还会丢弃权重份额低于 14% 的盘上专家，并把解码半部预填截到 140 行；`fast` 可把轻专家延迟到下一层注意力之后。三项均会改变模型计算，不适合本地完整 Top-6 主线。稀疏注意力则可保留模型选定的 KV 行；本地已有原生 I32 索引 Flash Attention，应先看回退率、索引分块和峰值显存。

**最值得立刻尝试的三点：**

1. **复用现有 trace，离线回放 `d=1/2` 的 RAM 预取。** 用真实路由、单盘排队与 D02 驻留记录，算能提前消掉多少关键等待；先做原始 lens，再考虑训练 1214 专用校正。以 p95 和错误读取字节定取舍。
2. **给 P01 做跨批复用账。** 按层统计真实专家并集字节、重复读和连续可保留量。先尝试同层 RAM 保活、有界 superchunk 和精确 P02 尾部计划；达到 I/O 盈亏线后再扩大层优先执行。
3. **把 DSpark 的目标改成“每个提交 token 的总时间”。** 联合选择草稿长度、验证块专家布局和 D02 驻留，计入 4.14 GB 草稿占用及 checkpoint 重放。验收时同时比较逐 token 输出、提交状态、实际读盘字节和端到端速度。

---

# Siege-Ladder 源码考古与 InferSSD 移植评估

## 1. 审计范围与性能证据

公开快照固定为 [`fc24fb21a3b6162f35add493926140a201da84a5`](https://github.com/MasherDon/Siege-Ladder/tree/fc24fb21a3b6162f35add493926140a201da84a5)。[补丁序列 L1–7](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/series.txt#L1-L7) 指定 JigSawPT `dsv41-porte` 基线 [`8ce0968`](https://github.com/JigSawPT/llama.cpp/commit/8ce0968539b1a6795f3413c2783dfa5646b4688a)，以及作者分支导出末端 `fcc557f`，共 121 份补丁。本文 `Pxxxx:Lx–y` 指公开 **补丁文件的行号**；可在 `series.txt` 按号定位文件全名。性能分为作者自测、源码所支持的机制、针对本地的条件估算三类。本地目录可读，但无 `.git`，基线 `7da63328` 采用项目背景，源码行号对应实际可见快照。

**硬件与模型。** [README L21–50](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/README.md#L21-L50) 给出 Ryzen 5 7600、4×16 GB DDR5、5070 Ti 16 GB、PCIe 4.0 x16，锁页 RAM→GPU 实测约 28.8 GB/s；主盘 Gen5 2 TB 约 13.5 GB/s，副盘 Gen4 1 TB 约 5 GB/s；显示器由 iGPU 驱动。作者在独显带 1440p/240 Hz 显示器时遇到 WDDM 显存分页。专家和模型层走 GPU，CPU 仍承担路由映射、I/O 与 Engram 数据准备。三版均为 **1017**：`og` 约 378 GB，自做 GPTQ，主要为 IQ2_XXS gate/up + IQ3_XXS down，首尾四层 IQ2_S/IQ3_S；`cd` 373 GB，IQ2_XS gate/up + Q2_K down；`qd` 362 GB，IQ2_XXS gate/up。共用 ISTA-DASLab Q5_K dense 部分与官方 FP8 Engram。`og` 的 [HF 文件清单](https://huggingface.co/api/models/MasherDon/DeepSeek-V4.1-Flash-1017-SiegeLadder-GGUF/tree/ad1032eb86d3a05022d7b9a2c8ad541062f7556c?recursive=true) 可交叉核对 11 片、149,424,192 B lens、两片各约 98.3 GB 的 Engram 大表，以及 5–11 片合计 178,251,832,064 B；后者还含非专家张量，不能拿 `510/378` 当本地专家字节比。公开 `tools/assemble.py` [L56–104、L176–270](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/tools/assemble.py#L176-L270) 按固定来源与范围搬运 GGUF 张量，支持恢复和抽段核验；`og` 的 GPTQ 训练并非该装配脚本的一部分。

| 作者数据 | 实际口径与解释 |
|---|---|
| `og` 246,135 @ 1128.0；478,928 @ 1042.99；947,417 @ 887.93 tok/s | 11 月 6 日，256K/512K/1M 配置，首项两次均值，后两项单次。对应预填约 **3.64 / 7.65 / 17.78 分钟**，由 token 数除以速度得到。1M 答题 15.23 tok/s。 |
| `og` 21.30；18.44 / 18.80 tok/s | 前者 11 月 4 日短上下文 teacher-forced；后者 11 月 6 日服务器。相同 `og`、同 token ID、同 Gen5 的 Maya v1.1.54 对照：3.32 vs 18.62；30K 后 3.7 vs 15.0。对照方 CPU/GPU 放置不同。 |
| `cd` 20.3；旧 1M 470.7 tok/s | 10 月 25–26 日不同版本、开关及量化。`cd` 的 1M 为 945,619 token、33.5 分钟；与 `og` 的差额包含调度变更。 |
| `qd fast` 23.46；加 Top-5 为 24.97 | 10 月 28 日固定续文，早于 G44；另一组 `qd fast` + G44 为 23.7。Top-5 是独立覆盖项。 |
| 两盘吞吐 18.86 GB/s，单主盘 13.51 GB/s | 来自 [drives.csv L1–7](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/data/drives.csv#L1-L7) 的并行读测试；披露过冷预填约 +11–22%、Decode 接近无收益。长文档最高分未见逐次逐盘计数。 |

[测速方法 L6–44](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/measuring.md#L6-L44)：短 Decode 用 `-ub 1`、512-token 段、预热与 ABBA，正文约 3K token 且私有。`bench/tf_series.py` [L61–94、L178–204](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/bench/tf_series.py#L178-L204) 将 5 ms 内结束的慢读归为同一次盘停顿，并以回归估计零停顿速度；复核时保留原始值和校正值。预填用服务器 `prompt_n / prompt_per_second`，区别冷启动、热 agent turn、新文档与 slot 恢复。`bench/consult.py` [L74–118、L173–184](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/bench/consult.py#L173-L184) 生成源码长文、记录服务器时钟与 wall time；README 的 `-c 32768 -b 32768 -ub 8192 -ctk q8_0 -ctv q8_0` 是 32K agent 启动示例，[L289–305](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/README.md#L289-L305)，不能填作所有长文跑分的命令。

[剖面数据](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/data/decode-token.csv#L1-L5) 给出旧版每 token：计算独占 15.93 ms、重叠 3.03、H2D 独占 27.06、空闲 8.12（其中等盘 7.18），合计 54.14 ms；无 profiler 约 49–50 ms。总 H2D 30.09 ms，单阶段理想上界约 33 tok/s，实际还受关键读、图依赖与计算制约。按 28.8 GB/s 粗折合约 0.87 GB H2D/token。该瓶颈分解对应作者机器；本地应分别量 SSD→RAM、RAM→GPU 与 CPU lane。

质量指标为 API 自身续文上的
\[
\Delta{\rm NLL}=\tfrac1N\sum_i[\log p_\mathrm{API}(y_i|h_i)-\log p_\mathrm{local}(y_i|h_i)].
\]
[方法 L46–69](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/measuring.md#L46-L69) 以 prompt 做 bootstrap。`og` 三组约 0.091/0.054/0.072 nat/token、HumanEval 160/164，均早于最新预测。短集统计区间与 48K 的有限逐字节对照分别回答质量和指定执行路径的一致性；1M 长文质量、完整 Top-6 的同设置速度、原始全部运行日志仍无对应公开证据。

## 2. 核心源码与精度分类

### 2.1 专家预测与真实执行

正常 MoE 输出为
\[
y_l = y_{\rm shared}+\sum_{e\in S_l(x_l)}a_{l,e}F_{l,e}(x_l),\quad |S_l|=6.
\]
这里的完整精度指 **相同 1214 GGUF、六个真实 expert ID、原始权重及相同模型计算语义**，与恢复到未量化官方权重是两回事。逐位一致另受 GEMM 分波、归约顺序和内核形状影响。

- **G35 原始 lens：精确调度候选。** `src/models/deepseek4.cpp` 将未来 \(t=l+2\) 的路由矩阵乘当前路由输入 \(x_l\)，得到 \(\hat z=G_tx_l\)。无偏分 \(u_e=\sqrt{\operatorname{softplus}(\hat z_e)}\)，选排名用 \(s_e=u_e+b_{t,e}\)；当前 CUDA 图在真实路由和共享专家之后发 `[384,2]` mailbox 记录，host 短列表选前 \(M=8\)，按前 \(\min(6,M)\) 无偏分之和归一，达到份额阈值（默认 0.14）的候选投向 RAM speculation 队列。阈值是预测权重的启发式，独立于真正执行的丢弃规则。排除 hash 路由目标、非单 token、已有 runahead 等场景。[P0080 L48–104、L190–213](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0080-moe-stream-G35-v2-the-card-posts-every-expert-s-unbi.patch#L190-L213)；P0085:L4–8、L60–71 默认 `d=2`。作者约 +3–4%，旧 lens 的 76% precision / 14% recall 是不同统计口径下的历史点。
- **G44 学习型校正：预测矩阵替换，不进入真实路由。** 设训练行 \(X_i=x_{l,i}^\top\)，\(Y_i=(G_t x_{t,i}-G_t x_{l,i})^\top\)，则 \(B=(X^\top X+\lambda I)^{-1}X^\top Y,\ \lambda=0.1\,\mathrm{tr}(X^\top X)/d_h\)。折叠为 \(\hat z=(G_t+B^\top)x_l\)，推理还是一次 GEMV。作者用 98 条序列、约 199K token；38×5120×384×2 B = **142.5 MiB**。留出序列 top-6 简单重合 0.617→0.713，模拟等盘调用 −12%、读 −31%；所引用训练导出脚本 `bench/g44_fit2.py` 不在该快照。`load_g44` 检查深度、张量形状和设备缓冲；预测取 `g44_lens_of(il)`，否则回到目标 router。P0103 将默认改为在 `<模型目录>/../g44/` 仅有一个匹配文件时自动加载。[P0101 L4–26、L64–150、L190–198](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0101-model-moe-stream-SiegeLadder-G44-G35-s-lens-with-a-l.patch#L4-L26)；P0103:L69–104。启用 GPU scheduling 的 `default` +2.3% 来自两组差异较大的 ABBA（+4.7%、0.0%）。
- **G40：把高置信猜测提前上传。** 典型为两层前最多一名、预测份额至少 0.18；P0104 之后 `default` 自动 G40 依赖成功加载 G44，`fast` 显式打开仍可用旧 lens。源码晚于 `docs/switches.md:30` 的旧描述。作者 staging precision 0.77→0.90；在 G44 上加 G40，20.26→21.30 tok/s，掉专家计数 +1.8%。没有丢弃时正确性只取决于真实路由回补及缓存同步；开着丢弃时，驻留状态本身改变输出。[P0104 L4–17、L46–75](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0104-moe-stream-SiegeLadder-G40-k-1-on-by-default-togethe.patch#L4-L17)，P0089:L4–14。错误 H2D 旧测约 0.18–0.26 ms/次；28 October oracle 27.89 对 20.30 是该机器的回放上限，[techniques L154–178](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/techniques.md#L154-L178)。
- **G2 runahead、G30、G31：区分近似预测支路与输出。** G2 issue 真实层需求，临时把未就绪 pair 置零，GPU 用已驻留专家及共享专家计算近似层输出，推演下一层注意力/路由并提前 staging；之后 wait 并完成原始六路。近似 KV 写随后由真实注意力覆盖，回滚场景有 guard。G30 把已算对的 pair 的 down 行原位复用，后波只填欠行，保留真实顺序。G32 仅在上一层全 pair 已驻留、近似支路等同真实时消除重复注意力，发布态默认只计数。G31 不跑近似注意力，issue 后先算可用 pair，加载与计算重叠，wait 后填剩下的；作者 +2.8%、逐字节一致，默认 G31 让位于 exact 的 G2。G2 旧测捕获约 91% miss、约 +11%，但额外 GPU 算约 8 ms/token，适用范围与 G35 不同。证据：[P0028 L4–16、L90–166](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0028-moe-stream-runahead-G2-at-decode-the-remap-of-a-laye.patch#L4-L16)，P0030:L24–36、P0064:L4–14、P0072:L4–14、[P0076 L65–136](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0076-moe-stream-llama-graph-deepseek4-G31-the-remap-split.patch#L65-L136)、P0077:L4–9。
- **会改变真实计算的分支。** `default` 对既不在 VRAM、也不完整驻留 RAM 的轻专家使用 0.14 丢弃阈值；`DROP_ALL` 只在此举能释放整次调用的盘等待时生效，后台仍可把权重读入 RAM。默认置零，另有可选重新归一化。作者报告约 +8–9%，代码相关质量集最多 +0.006 nat/token。C14 `fast` 用 0.2 阈值、默认最多一个 pair，先算 \(A_{l+1}(h-\delta)\)，等权重到达后再注入 \(\delta\)；一般 \(A(h-\delta)+\delta\ne A(h)\)，同时注意力看到的状态不同。Top-5 及任何 cache-biased 路由替代也不可用；早期 P0002 末位替换与 C13 属关着的实验。证据：P0016:L7–14、[P0043 L4–20、L137–144](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0043-moe-stream-the-drop-rule-on-by-default-0.14-with-DRO.patch#L4-L20)、P0076:L146–161、P0090:L96–116。`exact` preset 只填未设的键；显式环境变量和模型元数据覆盖仍须审计。

### 2.2 层优先、YoCo 与注意力

**P19 的真实循环**是 `superchunk → layer_group → ubatch`，同一层内的 token 微批保持因果顺序。`src/llama-context.cpp` 先建立各微批的 KV 元数据快照：原始 ring cells、SWA 索引和压缩缓存光标，每次图执行前 `lm_seek(u)`；`src/models/deepseek4.cpp` 构建 `[l0,l1)` 段图，跨段搬运 hyper-connection stream/mix、索引 top-k 与候选信息。仅单序列、因果、无 embedding、无 recurrent rollback 等场景启用；组在层 20 切断。superchunk 受 host carry 预算约束；小于两个微批可走原图。证据：[P0106 L8–28、L205–230、L459–574](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0106-llama-SiegeLadder-P19-stage-A-layer-major-prefill-of.patch#L459-L574)。

P19 后续修补比外层循环更重要：

- P0107:L4–9、L24–33：取消按 40 层平均保留的 scan quota，用 CLOCK 保住连续使用的一层。作者 32K、`k=1` 报 829→165 GB 读盘；这个字节改善与最终速度是两项指标。
- P0108:L4–10：用候选 block ID 携带跨图状态，接收图重建掩码。P0110:L4–11：段图 scheduler 按需长缓冲。P0111:L4–13：共享池扩大到可容纳整层时，`k=1` 跨微批保留表；早期仍按原 64 槽规划波次以保数值。P0112:L4–12：在 decoder 边界先收缩池，避让图峰值。
- [P0113 L4–16](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0113-P19-stage-B-P24-wave-plan-over-the-whole-layer-pool-.patch#L4-L16)：条件允许后按完整池规划，384 槽使约 14.5 波降至约 2 波；`PREFIX_MASK` 在 GPU 从可见长度生成；H carry 用分配器外 CUDA 缓冲及图流异步填充，作者图输入 5.9→0.17 ms。P0114:L7–11 是 DXGI 渐进缩池；P0119:L4–10 释放约 320 MiB carry 后再恢复 head 和 Decode 池，避免完成长预填后 OOM。
- [P0118 L33–86](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0118-R21-defaults-LID-on-unless-LLAMA_DSV4_ATTN_QCHUNK_LI.patch#L33-L86)：`common_init` 在 `params.n_ctx >= 262144` 且未显式设置时选 `k=1`、5 GiB carry 估算、自动池和分段 scheduler、GPU mask、异步 carry，同时给 WDDM 锁页预留 3840 MiB。**触发看配置的 `-c`**，实际调用还要通过门槛；5 GiB 是计划估算，RSS 与 pin 峰值另计。作者 128K 仍慢，1M `og` 从旧普通路径 365.78 到层优先 777.62，随后 Engram 文件重写到 887.93；[techniques L121–137](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/techniques.md#L121-L137) 记录 11 月 5/6 日的全组数据。

**P4 精确裁剪与 C7 有损截断。** [P0075 L8–15、L312–327](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0075-llama-deepseek4-server-logits-V4.1-s-exact-encoder-o.patch#L8-L15) 的 1017 依赖证明：层 20 是最后压缩 KV 源，21–39 只写局部窗口；\(W=128,\ R=(39-20)(W-1)=2413\)。足够早且无输出的整微批可运行 0–19 层及第 20 层持久源写，跳过不会被目标读到的子图；作者用 2412 的反例检查边界。C7 另外向 raw/SWA mask 加 `p >= p_first_output+1−K`（无输出取 call end），`K=140`；更早的整微批用 encoder-only 图，跨边界微批用 SKIP_ID 跳过 routed FFN，C7c 从第 21 层切掉无用行，保留第 20 层全行的源写。C7c 对 **已施加 C7 掩码的模型**可做等价裁剪，原掩码近似依然存在。[P0087 L4–16、L127–166](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0087-dsv4-moe-stream-SiegeLadder-C7a-C7b-YoCo-prefill-LLA.patch#L127-L166)、P0090:L4–15、[P0093 L4–15、L83–101](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0093-dsv4-graph-moe-stream-SiegeLadder-C7c-past-layer-20-.patch#L4-L15)。作者 C7 的 agent +13%、冷 8.9K +60% 属有损路径；P4 30K 的历史 549→845 属独立精确裁剪对照。

**稀疏注意力实现在计算已经选定的行。** 对启用 indexer 的组，令 \(A_p={\rm TopK}_{\rm visible}(p)\cup{\rm SWA}(p)\)。把 \(A_p\) 之外已经是 \(-\infty\) 的行移除，数学上 softmax 加权和不变。D11 Decode 把相关 compressed/raw KV 行 gather 后做 FA；q8_0/q4_0 路径支持 gather 再转回同块格式，文件声称这些量化块可恢复；使用各缓存格式本身是精度选择，稀疏 gather 另可能因 FA 归约次序产生舍入差。P0021:L7–12 用移动 dense tile 的阴性布局对照解释该差异；[P0044 L4–11、L59–82](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0044-dsv4-sparse-attention-at-decode-for-quantized-KV-too.patch#L4-L11) 和 P0063:L8–16 分别验证量化支持、每组只搬一次 mask view。作者 64K +32–41%、128K 约 2×，基线是原来的稠密 fallback。

D10 Prefill 将满足连续位置、可见 top-k 和完整 SWA ring 的 query 分块；示例每 query 512 压缩选择 +128 raw +128 掩码 padding，独立 FA 流。短前缀、缺环、负条件走 dense/P13；P0070 特化每块 16/32 heads 减少重复读 K。D4 对长行以 12+12+8 位 radix 找精确第 k 名，再保留同分最小下标、排序输出相同顺序。LID 最终版在整微批计算 q、RoPE 和 head 权重，仅分块打分、top-k、建 mask；旧 P0115 连投影一起分块，改变 GEMM 形状并测到小的浮点差。模型 top-k 固定时，attention 主体从扫描 \(N_{\rm comp}\) 缩到 \(k+W\) 行/查询，indexer 打分仍可能扫描全部可见压缩行。证据：[P0069 L4–17、L328–388](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0069-deepseek4-sparse-attention-in-prefill-D11-on-P13-sty.patch#L4-L17)、P0060:L7–15、P0070:L7–13、P0074:L4–7、[P0098 L4–15](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0098-ggml-cuda-SiegeLadder-D4-the-top-k-of-a-long-row-by-.patch#L4-L15)、P0115:L7–15、[P0117 L42–105](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0117-P13-LID-byte-for-byte-indexer-projections-q-RoPE-hea.patch#L42-L105)。

### 2.3 权重、张量与磁盘流水线

| 机制及证据 | 技术结论 |
|---|---|
| `src/llama-moe-stream.cpp` 的 VRAM 每层槽 + 43–46 GiB pinned RAM + NVMe；P0037:L4–14、P0039:L4–14、P0045、P0109:L4–9 | RAM 按 slab 大小分池及 CLOCK，需求与已在飞读合并（P0006:L7–15）。普通批序用每层保留和尾部环形溢出，防循环扫描驱逐；层序改用不同保活策略。L2 尺寸与 WDDM 预留不适用于本地。作者旧 default 每 token 约 160 VRAM、61 RAM、10 盘、约 10 丢弃，均为近似计数，[techniques L9–25](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/techniques.md#L9-L25)。|
| P0007:L7–15、P0009、P0022、P0062:L7–14/L73–120、P0087:L13–17、P0088:L14–15、P0091:L4–10 | NTFS unmapped + unbuffered 解决同文件映射下的同步；旧阈值主盘 8、后改 4，压力超过阈值后送给较闲的物理副盘。镜像核验文件大小与 17 个 64 KiB 样块，不是全文件哈希。单 NVMe 上复制路径没有第二条物理通道；读线程数 17 的收益也来自特定队列与双盘。 |
| P0024:L7–14、P0025:L7–12/L98–125、P0046:L5–14/L188–203、P0048:L5–14/L173–217、P0050:L5–14、P0071 | 独立 CUDA upload stream，compute 等依赖槽中最新事件而非 upload 队尾。pin 和租约覆盖 DMA；旧实现遇第二 context 会退回同步，单 stream 的“最新事件”规则不能直接推广至多 stream。GPU router mailbox 用小型 pinned 记录、系统级 fence 与序号；CPU 回写 slot ID 后 GPU 读取，避免同步 D2H/H2D handoff，并把一次 remap 的通知合并。graph reuse 降图开销。作者称 host 部分约 7→1 ms；[techniques L33–43](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/docs/techniques.md#L33-L43) 的各次测量不能直接相加。 |
| P0014:L7–16、P0034:L5–17、P0056:L4–14、P0058–59、P0066:L8–15、P0083:L4–9、P0099–0100 | Prefill 让出输出 head/Decode 缓存给共享 P11 池（基础 64 槽），不同层按最大角色 slab 分配；每个 token–rank pair 只运行其所属波次，down 写回独占行，再合并；原位加权、clamped SwiGLU 和 fused gate/up 降张量峰值。P11 改变波形/MMQ 分割有舍入差。D15 对 encoder-only 与完整路径分别 reserve 微批宽度；`cd` 1M 194.8→470.7 是当时整套宽度对照，已采用当时的裁剪配置。 |
| P0073:L8–15、P0092:L5–17、P0094:L4–10、[P0096 L4–15](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/patches/0096-graph-mmap-model-SiegeLadder-P8c-a-prompt-s-Engram-r.patch#L4-L15)、P0097:L4–15、P0121:L4–10 | Engram 从 n-gram hash 得行，以 4 KiB 对齐偏移去重和散读，将 256 B FP8 + 8 B scale 的行还原到 compact buffer，按层提前读取、消费点同步。7.5K 例约 95 MB 行数据对应 2.9 GB 触页量；95 MB 不是实际盘总流量。P0097 解除专属大文件映射，以 demand 路径保证读取；P0121 修复后台线程引用短生命周期 `hparams`。锁页大块复用 +3.7%，直接 Engram 读使旧 agent 时间 −5.2%，page fault 按层重叠另测 +5.6%；head 保留 host 副本约 −35 ms/turn。 |

## 3. InferSSD 落点、收益边界及优先级

以下本地路径对应 `/home/user/ds1214-lab/p02-spec-fast`。收益区间均为**预算示例或实施门槛**，尚未在该主机实测。

### A. 单盘 Decode：扩展现有预取，不重造执行器

现有 `engine/src/models/deepseek41.cpp:1821–1868` 已把当前 `ffn_pre` 送下一层 norm/router 生成 hint，再独立调用真实 `build_moe_ffn`。`engine/src/llama-graph.cpp:2076–2110` 确认 `d=1`、physical layer 相邻、特定 runtime gate 及 F32 预测 logits。`engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:1578–1655` 消费 hint；`engine/ggml/src/ggml-ssd/place/runtime-policy.h:334–379` 已有 Beta 平滑、空闲窗口和错误读竞争成本。实现优先级：

1. 离线对照 `d=1`、`d=2`、基于已有路由历史的缓存 miss oracle；校准 \(p_e=P(e\in S_t,\text{仍缺失且在关键路径}\mid x_l,\text{tier})\)。原作者用当前**已归一**路由输入；本地用 `ffn_pre` 加**目标** norm。回放需固定输入定义，再决定哪一种在 1214 上训，切勿加载 1017 lens 作同模型矩阵。
2. 先只读 RAM。复用 `engine/ggml/src/ggml-ssd/host/expert-cache.h:1819–1829,2060–2087` 的 inflight、generation、publish/activate；需求和预取同键共享在飞读，按 deadline 晋升，保留 demand 槽。任何预测均不改变 Top-6 或 FFN 权重。先不做 H2D 投机；若独立测到 H2D 闲窗再比较 G40。
3. 评估 score 用 \(V_e=p_e E[\Delta t_\mathrm{critical}]-C_\mathrm{queue}-C_\mathrm{evict}-C_\mathrm{predict}\)。单盘上，低优先级请求一旦已经提交仍可能堵需求；限制在飞字节/队列，统计完成及时率及错误字节。胜负指标是节省的关键毫秒数，top-6 重合只是诊断。

当前 0.75–1.4 tok/s 即 714–1333 ms/token。假设一个工况 1 s/token，实测 trace 显示有 600 ms 的外露等盘，预取覆盖 15%，自身与错误读新增 20 ms，则 \(T'=1000-600(0.15)+20=930\) ms，收益 **+7.5%**。若有效覆盖至 30%，同开销为 840 ms、**+19%**。反之若外露 I/O 很少则应停做。全部 SSD/PCIe 成本可用
\[
B_\mathrm{SSD}=\sum b_{l,e}\mathbf1_{\rm cold}+B_\mathrm{Engram}+B_\mathrm{align}+B_\mathrm{false},\qquad
T_\mathrm{token}\ge\max(B_\mathrm{SSD}/\beta_\mathrm{SSD}, B_\mathrm{H2D}/\beta_\mathrm{H2D},T_\mathrm{GPU},T_\mathrm{CPU})
\]
做物理下界，实际有串行 layer critical path，需测小 QD 的 p95，而不是只套设备标称带宽。\(b_{l,e}\) 从 1214 每个 GGUF 角色实际布局取；条件 `6×40` 绝不等于每 token 读全模型。

### B. 预填：先延长 P01 的有效复用窗口，再做完整 P19

`engine/src/models/deepseek41.cpp:1525–1606` 的请求级 P02 根据 `prefill_end_pos`、独立 raw/query 宽度裁剪；末层 `comp_w=2`，`raw_w=comp_w+W-1`，向前递推 `comp_w[l]=raw_w[l+1]`。`engine/src/llama-context.cpp:3292–3296,7145` 供应请求边界，`deepseek41.cpp:1705–1706` 按层取裁剪计划。这个思路比 1017 的固定 140 行更适合完整语义；移植 P19 时保留请求级作用域，按 1214 元数据确认每个压缩源、index source、Engram 历史、下一个 Decode 的 ring 和跨块重用需要，不能把 1017 的第 20 层假设硬编码。P02 还检查 graph reuse、sampler、embeddings、序列连续性等特征，新分段需重做这些 guard 的证明。

本地已有 grouped prefill 的实质执行入口：`engine/src/llama-graph.cpp:2497–2598`、`engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:4177–4335`、`engine/ggml/src/ggml-ssd/gpu/graph-lane.cpp:770,2530`。P01 跨微批覆盖范围采用项目提供的背景；在只读快照里未找到以 P01 命名的独立入口，**不能把 grouped executor 的存在当成 P19 与 P01 的增量收益证据**。统计每个微批每层的真实集合 \(E_{l,u}\)；在无驻留的理想字节对照中：
\[
B_\mathrm{batch}=\sum_{l,u} b(E_{l,u}),\qquad
B_\mathrm{layer}=\sum_l b\Big(\bigcup_{u\in C}E_{l,u}\Big),\qquad
\Delta T_\mathrm{IO}\approx(B_\mathrm{before}-B_\mathrm{after})/\beta_\mathrm{SSD}.
\]
实际要扣掉 P01 已消除的读、层池不足引入的重读，并加 `ΔT_carry + ΔT_graph + ΔT_sync`。举例：若原有预填的 50% 是可外露 SSD 时间，候选只将这部分降 2×，又新增原总时长 5% 的 carry/调度，增益约 \(1/(0.5+0.25+0.05)=1.25\times\)，150–225 对应约 **188–281 tok/s**；这是一组假设，不是对本地跑分的预测。若 P01 已将同层重复读压低，则提前终止全量移植。

资源上先做单层可保活 RAM 工作集和小 superchunk，GPU 只放波次、少量热权重与计算图。假设单专家 10 MB，384 个约 3.84 GB，8 GB 显存还需放 dense/KV/图/草稿，整层驻 GPU 难以作为默认。以作者 \(5120\times4\) F32 hyper-connection 状态为例，H 单份 80 KiB/token，32K 单份约 2.5 GiB；两向搬运 ×39 层边界约 **6.39 MB/token**，有效双向聚合搬运若 8–16 GB/s，仅这项约 **0.40–0.80 ms/token**，另加索引、同步、图。实际本地代入 1214 维度与停留的边界数量。避免“图已释放、后台 DMA 尚未完成”、carry pool 挤掉 D02、OOM 后在部分提交的 KV 上错误回退。

### C. 注意力、Engram 与张量流水线：填已有实现的缺口

- **稀疏 FA：高可比性。** `engine/src/models/deepseek41.cpp:884–1060` 已见分块 score/top-k、融合 indexer 与 I32 index 输出；`:1312–1444,1608–1659` 有 source/consumer 适配、I32 稀疏或 dense mask 回退。先记录回退原因与 `N_comp`、选中行、峰值显存；按 WSL/Ada 当前 kernel 条件修 guard，或比较 P0117 的全尺寸投影、分块 score。优先保留本地直索引内核，避免引入 1017 的 per-query K gather 大中间张量。若某工况外露 attention 占 30%，把那段降 1.5×，整段理论约 **+11%**；短上下文若占比很小收益低。对照相同选中 ID、稳定 tie break、ring wrap、KV 量化与边界。Siege-Ladder 的 P0084 是 **IQ1_M** MMQ，本地 **IQ1_S** 已有 `engine/ggml/src/ggml-cuda/mmq.cu:65,349` 和 `mmvq.cu:42` 路径；检查实际触发、shape 与临时 workspace 后再考虑 fused epilogue。
- **Engram：优先检验 RAM 触页与盘争用。** 本地 `deepseek41.cpp:146–174,225–274,447–469` 已有 hash、prefault、row264 decode。若 trace 显示 Engram 外露等待大，扩展现有 reader 分离 `文件/行偏移 → 4 KiB 合并 → exact compact row → layer ready`。上限由外露等待占比决定，例如占 20%、可隐藏一半，整体约 **+11%**；若同盘抢占专家 p95，可能为负。`engine/ggml/src/ggml-ssd/io/linux-ring.cpp:79–114,158–197` 与 `platform/file.cpp:348,394–402` 已有 io_uring/对齐机制，先区分 1214 权重实际所在 VHDX 或 Windows 文件挂载路径及 buffered/direct 支持；不能直接使用 NTFS 下“解除映射 3×”结论。以 offset 去重、请求 generation、取消/短读、公平额度和 exact 字节比对作为重点。
- **流水线：先 fence，后 mailbox。** 本地已有 `engine/ggml/src/ggml-ssd/gpu/vram-tier-api.h:65,213` 的驻留和 transient staging；若 trace 有“已就绪专家在等与它无关的 upload”，加入按 slot/generation 的完成事件，将 exact pair 输出写固定 rank，再按原顺序归约。Mailbox 只在实测同步/launch 总账够大时优先：对当前 714–1333 ms/token，照搬作者省 6 ms 也只有约 **0.45–0.85%**。相反，缩短盘读等待或一整个 H2D 尾部更值得。生命周期测试包含双 context、取消时 DMA 仍在飞、P02 段图终止与 DSpark rollback。借用 Crow/llama.cpp 代码时保留相应 MIT notices，[NOTICE L3–17](https://github.com/MasherDon/Siege-Ladder/blob/fc24fb21a3b6162f35add493926140a201da84a5/NOTICE.md#L3-L17)。

## 4. 面向这台机器的重新设计

1. **学习“能避免的 I/O 等待”，联合准入和保留。** 标签改为 `true route ∧ cold ∧ critical ∧ on-time`，按毫秒而非按专家数加权。相同概率时优先高延迟、能赶上 deadline 的读。先用轻量分类校准与当前 runtime-policy 做对比；若大矩阵确有收益，试 \(B=UV^\top\) 的低秩残差或分层储存。举例，38 层、\(d=5120,E=384,r=32\) 的 FP16 残差因子约 **12.8 MiB**，相对全量 142.5 MiB；与复用的真实 router GEMV 分开会多两个小矩阵乘，需量 GPU 带宽。配额应允许 `d=1/d=2/不猜` 动态选择；盘紧张或受热降速时收缩推测窗口。
2. **用 DSpark 验证块提供真实因果下的专家复用。** 候选 token 产生后，目标层仍算每一行真实路由，再取该层的专家并集、按专家下载一次并处理多个 token；这利用的是已知草稿 token 和真实目标 logits，区别于重复文本直接猜路由。按
   \[
   \widehat{\rm tps}(m)=
   \frac{1+\sum_{j=1}^m P(A_{1:j})}
   {T_\mathrm{draft}(m)+T_\mathrm{verify}(m)+E[T_\mathrm{replay}(m)]+T_\mathrm{transition}(m)}
   \]
   选 `m`。`engine/common/speculative.cpp:705–736,884–912,1617–1636` 有 DSpark/置信度与 ngram 分支；`engine/tools/server/server-context.cpp:5260–5343` 用目标行逐个采样并按需重算接受前缀。用该真实 verifier 作语义基准，缓存可保留拒绝分支曾读取的不可变权重，但不能提交其 KV、压缩状态、Engram history 或 RNG 进度。草稿驻留 4.14 GB 的机会成本用 D02 命中减少后的额外 I/O 定价。
3. **有限内存下做“按需分段 + 宽窗口”，而非固定 256K 开关。** 用实测 `读盘复用节省 − carry/图/同步开销` 决定每次选择 P01 原路、少量 layer group、单层优先；把长寿命 H 留在预算内，跨段只传必要的 H 和索引 ID，mask 在消费点生成。对 P02、P11 和记忆分配器分别标记各张量的活跃区间；有条件地让 head/草稿缓存归还临时预算后再恢复，避免作者 1M 完成后 OOM 的同类问题。
4. **Fused exact ABI 与无改量化的存储包。** 若 trace 显示一个 expert 的 gate/up/down 分布产生明显对齐或寻址放大，先用 sampled 元数据模拟再考虑添加只读 sidecar：同层、同专家三角色连续对齐、offset/长度和版本哈希可验证，SSD 单读解析多个角色。若原来已是连续 expert pack 或大读量占主导，这项应取消。另一条路线是先做共享专家/真 Top-6 的 resident pair，缺失 pair 用同 rank 缓冲回填；用实际计算与复制重叠替代延迟注入，保住模型语义。

### 建议验收顺序

先复用现有日志或 CPU-only trace replay，分别输出 **需求读/猜读、及时命中/仍等待、被猜测驱逐的字节、H2D、图开销、Engram、verify replay、每个提交 token 的时间**。实施后固定 GGUF、上下文、序列和采样种子，按冷/热与 ABBA 分层；在等参数和严格模式下验证 `(layer, token, expert ID, rank, weight)`、关键层 logits、序列保存恢复、首次 Decode 与多轮继续。允许计划调整造成的同精度浮点变化时，应定位首个变化内核，并用固定布局复测 bitwise。边界测试至少覆盖滑窗临界 ±1、压缩块进位、短尾跨微批、prefix 缓存重用、draft 部分接受/全拒绝、取消和显存收缩。**第一阶段的判定依据是单位已提交 token 的关键路径缩短、完整 Top-6 保持、内存峰值受控；不以逼近作者 20 tok/s 为立项条件。**