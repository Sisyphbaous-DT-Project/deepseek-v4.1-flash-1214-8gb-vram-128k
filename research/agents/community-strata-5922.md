主代理请将下方“报告正文”写入 `/workspace/research/agents/community-strata-5922.md`（Windows 对应 `/workspace/research/agents/community-strata-5922.md`）。本研究组只读，未落盘；未运行 GPU、模型实验或构建，未改动实验树。正文之后附了可直接使用的摘要和三项复测建议。

---

# 报告正文：Strata #5922 小显存 DSpark 正收益及 InferSSD 迁移分析

## 1. 结论与证据等级

[Strata #5922](https://github.com/Niko1221/Strata/issues/5922) 给出的正收益组合是：**限制草稿路由专家的显存驻留、保住主模型的长提示预填充路径、给 RAM 留余量，加上原引擎已有的差量回滚**。在一台 12 GB/64 GB 机器上，实现了代码、思考类生成的净收益；日文说明和散文在最佳组合中约持平。单独加显存上限后，4.6K 预填充恢复，31.5K 仍可能掉速。两个拐点应独立测量。

本地 8 GB/32 GB 的独立证据更直接：同一份已有 DSpark 记录中，七个宽度 5 的块全部接受，总生成 48 token、解码 69.31 s，其中 34.80 s 花在 FULL 回放。这个场景应先改善验证提交及回滚，再比较草稿放置和接受率；社区的 0.5 GB 与 0.65 可用来选试验点，不能视为本机最优。

**来源口径：**Issue 数字为报告者单机测量；固定源码是可复核的机制证据；跨机外推、公式代入和拟议配置单独标注。[Issue API](https://api.github.com/repos/Niko1221/Strata/issues/5922)、[评论](https://api.github.com/repos/Niko1221/Strata/issues/5922/comments)、[时间线](https://api.github.com/repos/Niko1221/Strata/issues/5922/timeline) 核实只有一条维护者回复，关闭原因为 `not_planned`，事件无关联提交；公开 PR 搜索未找到 #5922 对应合并。作者 `local-dspark-vram` 分支的公开 URL 返回 404；可复核补丁是 issue 内正文，七档尺寸类补丁未见公开。维护者回复谈的是当时发行线回退到 0.2.13，[发布页](https://github.com/Niko1221/Strata/releases/tag/v0.2.13) 对应 0.1.59，案例测量为 0.1.58。没有证据表明该补丁已经随版本发布。

## 2. 案例硬件、配置与测量

- RTX 5070 12 GB（sm_120），Ryzen 7 9700X，64 GB 双通道 DDR5-5600，单块 Crucial P310 1 TB NVMe，Windows 11；启动前约 54 GB 空闲 RAM。`strata-dsv41 0.1.58` 自编译，CUDA 13.0，`DSV41_ARCH=120-real`，固定提交 [`0fe4ae5090bd7474995127eb5af95e0f26b9264b`](https://github.com/Niko1221/Strata/commit/0fe4ae5090bd7474995127eb5af95e0f26b9264b)。
- 目标为 **DeepSeek-V4.1-Flash 1017 IST-DAS 2.25 bpw stock pack**。固定[官方配套文档](https://github.com/Niko1221/Strata/blob/0fe4ae509/docs/DEEPSEEK41.md#L29-L41)列为 IQ2_XS、约 155 GB 主模型、约 111 GB 共享 Engram、约 8 GB 的 1017 Q8_0 DSpark 旁件。该套约 274 GB，作者未贴实测包 SHA、具体分片清单或完整启动命令。`--max-context 131072` 是分配上限；实际提示为四个短任务及 4.6K、31.5K 两档。主模型采用 Faster 的 5/6 路由专家。`DS4_STORE_ZC` 关闭；多 GPU/Linux/Metal 未测。
- 此版草稿为 checkpoint 的 `mtp.*`：三块 MoE、每块 128 个路由专家、每行选 3 个；该 stock pack 的默认草稿数 5 有[同模型 #5589](https://github.com/Niko1221/Strata/issues/5589)旁证。每轮目标验证通常至多 6 行（上一轮已选、尚未写入的 anchor 加最多 5 个草稿）。Issue 未提供服务并行参数、实际 chunk 长度、每轮宽度分布、温度、输出长度和 KV 格式；“四个短提示、各两轮取中位数”是测量重复，不能当 batch。预填充退化日志明确是 *16-token windows*，与解码验证宽度不是同一层设置。
- 报告者另将官方 1017 草稿用 [`drafter_pack.py --requant`](https://github.com/Niko1221/Strata/blob/0fe4ae509/tools/dsv41/drafter_pack.py#L87-L131) 转成 **IQ2_XXS 约 4.25 GB**。其路由与 dense 量化有独立开关，调用 GGML 量化器，不能混同 MicaQuant 的 MRE 训练/量化配方。报告者在该样本称速度与接受率持平，剩余 RAM 多 1–2 GB；原草稿在低空闲 RAM 的某些运行中，30K prefill 从约 420 掉到 240–300 tok/s，小草稿维持。无上限时，仅改 Q3_K/Q2_K/IQ2_XXS 仍未救回 prefill。
- **DFlash 边界：**[DFlash 论文](https://arxiv.org/html/2602.06036v2)是块扩散方案；DSpark 在并行骨干后使用逐位置 Markov 头与置信头。InferSSD 的 MRE GGUF `general.architecture=dflash` 是装载布局，其内容仍为 1214 DSpark。[Strata v0.2.23 的 0.55 GB DFlash 2](https://github.com/Niko1221/Strata/releases/tag/v0.2.23)针对 Inkling-2-Mini，独立于本案。

实测表（tok/s；30K 列实际约 31.5K，`P/D` 分别为预填充和解码）：

| DSpark / 专家显存上限 / RAM store | 代码 | 思考 | 日文说明 | 日文散文 | 4.6K P | 30K P/D |
|---|---:|---:|---:|---:|---:|---:|
| Stock off，38 GB | 7.8 | 10.1 | 11.8 | 13.8 | 120 | 401 / 8.5 |
| 0.5 GB，38 GB | 10.0 | 11.3 | 11.4 | 13.6 | 120 | 306 / 9.2 |
| 0.5 GB，34 GB | 9.4 | 11.5 | 10.7 | 12.3 | 118 | 397 / 8.9 |
| 0.5 GB，36 GB，尺寸类 store | 10.1 | 12.3 | 11.8 | 13.8 | 123 | 405 / 9.7 |
| 0 GB，38 GB | 9.7 | 11.5 | 11.2 | 12.7 | 120 | 265 / 10.1 |
| 1 GB，38 GB | 9.3 | 11.1 | 11.0 | 13.0 | 120 | 321 / 10.0 |
| 2 GB，38 GB | 10.1 | 10.9 | 10.1 | 11.6 | 16-token windows（最少 1 槽/层） | — |
| 无上限，`on` | +约 30% | — | — | −15%～−25% | 546 s（关闭时约 38 s） | 超时 |
| 自编译 off，38 GB | 7.9 | 9.9 | 11.4 | 14.0 | 120 | 402 / 9.0 |

`--dspark-conf 0.65` 时报告接受率 80–87%，日常约 86–87%。组合最佳相对 stock 为代码 +29.5%、思考 +21.8%；相对自编译 off 为 +27.8%、+24.2%，长提示解码 +7.8%，日文散文 −1.4%。这些行同时改变 store 容量和布局，不能分离纯 DSpark 效应；尺寸类 off 的 38 GB 已有 408/9.7（30K），最佳 on 的 405/9.7 用的是 36 GB。原文“205 of 230 at 0.5 GB”按作者的槽位描述记录，未公开逐层日志，不应写成“每层 205 个”。同一固定源码中，裸 CLI `--dspark off` 仍可装草稿、`none` 才不装；原帖的 stock/off 未交代 launcher 展开结果。后续对照应明确区分“未加载”和“已加载但停止投机”。

## 3. 源码链：显存、验证、回滚

以下 Strata 链接均固定在 `0fe4ae509`。

| 链路 | 可核实实现 |
|---|---|
| 加载与自动门槛 | [`ds4_main.cpp:2535–2549`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_main.cpp#L2535-L2549) 分开控制 `spec`、`o.dspark`、`dspark_auto`；[`ds4_model.cu:2838–2851`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L2838-L2851) 以目标路由权重总字节 `exp_b > 1.5×room_b` 为 auto 关闭线，`room_b` 是启动 GPU 空余减保留量之和。日志“验证读 3.3× 单 token 字节”是写死的经验描述，非本案的 I/O 遥测。 |
| 专家分配与断崖 | [`ds4_model.cu:5398–5476`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L5398-L5476) 以每 GPU 组最紧的显存估算槽预算，原版先给草稿，主干平分余量，最后逐层处理取整剩余。Issue 补丁给组内每个草稿块 `cap_GB×10⁹/n_mtp` 的专家预算，并禁止余量循环回填草稿。它只限制路由专家，dense、KV、计算区及固定开销仍另计。 |
| 预填充借显存 | [`ds4_model.cu:5494–5525`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L5494-L5525) 按层槽位最小值决定可借给 chunk 的尾槽空间。设 `step=Σ_l align256(unit_l)`、`need(C)=lay_chunk(C)+256`，最大可借近似 `step·max(0,s_min−1)`；达不到 `need(C)` 就缩小 chunk，连缩小后的档位也放不下则 `chunk=0`，退为 16 行。0/1 槽都无法借到空间。[`plan_streams:11826–11839`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L11826-L11839) 是主干 prompt 路径，跳过 MTP。 |
| 主干 RAM store vs 草稿 offload | [`ds4_model.cu:6512–6572`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L6512-L6572) 的完整 ExpertStore 几何只包含主干，显式 `DS4_STORE_GB` 绕过重新估算逻辑；非 VRAM 草稿可走 CPU lane/文件映射或已有 RAM 副本，见 [`mx_mat`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L2482-L2491)。`0 GB` 仅等于 0 草稿路由专家驻显存，不等于完整草稿 CPU-only，也不等于其每轮必读物理 SSD。固定位宽 `slot_bytes` 确为按最大 blob 加余量/对齐计算：[ds4_store.hpp:74–97](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_store.hpp#L74-L97)。 |
| 草稿与置信 | [`seed_drafter:10748–10807`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L10748-L10807) 只用主干最终保留位置的 37/38/39 层输入 lane 均值，project/norm 后生成草稿自己的 KV；[`draft_:10830–10875`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L10830-L10875) 跑固定 `[anchor, noise…]` 块，[Markov/置信头](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L10936-L10989)逐位选草稿。`--dspark-block` 在草稿计算后裁输出（[`10809–10827`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L10809-L10827)）；[`ds4_main.cpp:233–243,282–327`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_main.cpp#L282-L327) 再以单位置下限及可选累计置信乘积裁连续前缀，0 草稿则 plain step。CUDA 的默认累计阈值为 0，0.65 是本案外部设置。 |
| 目标验证与回滚 | [`verify:11242–11328`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L11242-L11328) 一次对 `[y,drafts]` 因果验证，贪心比较目标 argmax；采样用 `min(1,p(d)/q(d))`，拒绝补抽 `max(0,p−q)`，也支持将贪心草稿当点质量 `q`。[`attn_core:13681–13743`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L13681-L13743) 在写 raw ring 时备份覆盖行，保存 compressor 的旧状态及本窗的输入/分数。 [`rollback:11331–11372`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L11331-L11372) 全接受直接返回；否则恢复被拒的 ring 行并只重跑已保留行的压缩算子，按新位置限制可见 compressed KV/index，未来到达该位置会覆盖。主干 MoE、注意力和整段前向不重放；草稿只重种 `A+1` 行。 |
| 验证专家复用 | [`10013–10070`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L10013-L10070) `lane_take_win` 以“专家→该窗命中行”分派，优先 RAM 和多行复用，在相应 lane 启用时把整位专家的多行一起服务。[`9530–9539`](https://github.com/Niko1221/Strata/blob/0fe4ae509/src/dsv41/ds4_model.cu#L9530-L9539) 可见 T>1 走 PCIe lane 有条件。不能把物理盘读、CPU/RAM 专家读取、H2D 合并成一个“读放大”。 |

**第二个拐点的证据：**作者测得 trunk blob 9.16–11.37 MB、均值 9.74 MB；`11.37/9.74−1≈16.7%` 与按层七尺寸类多存约 16% 专家相符。统一 store ≥41 GB 时，无草稿也有 223–238 tok/s；0.5/38 时有 306，0.5/34 恢复 397。作者观察尺寸类 38 GB 的剩余 RAM 甚至低于统一 41 GB（尺寸类测得约 16.5 GB），却未掉入断崖。可以提出 refault、固定/可回收页比例、I/O 路径或 store 命中分布等假说；现有数据没有辨明。Linux [Strata #5531](https://github.com/Niko1221/Strata/pull/5531) 是另一模型的专家 arena/hugetlb 准入案例，只用来说明可回收页与 cgroup 预算必须分开核算。

**外部交叉检查：**固定文档另记录 RTX 3060 12 GB/46 GB 强制 DSpark 有 2–13% 增益，缺少完整逐轮信息。[#5589](https://github.com/Niko1221/Strata/issues/5589) 的 48 GB/282 GiB、CPU lane 权重全入 RAM 下，最优置信点约 0.45，0.65 为 67.8 tok/s、0.75 为 61.6、`none` 为 43.7；随显存专家减少，接受率约 63% 基本不变，解码 72.5→61.3。说明命中层级可独立改变收益、阈值随硬件换挡。[#3935](https://github.com/Niko1221/Strata/issues/3935) 的 48 GB/128 GB、`--ssd-cache 108` 案例同样反驳仅凭装卡比例判断。Strata [来源说明](https://github.com/Niko1221/Strata/blob/0fe4ae509/third_party/project-maya/NOTICE.md)链接的 Maya [#611](https://github.com/mw00/project-maya/pull/611) 显示，在 3 GPU、约 207 GB 专家从文件就地读的设置里，两请求合用一次草稿通过率/速度综合为 25.2 tok/s，朴素批处理 19.8；每请求各跑一次草稿则 19.4。另一评论在四请求自然散文约 60% 接受时测得 124.7 vs 147.7 tok/s，改按测得成本决定宽度后才收敛。Maya [#608](https://github.com/mw00/project-maya/issues/608) 则展示默认 8 行以上走不同路由实现，48 个位置 argmax 只同 42 个；后续复测确认固定 expert placement、全程 async 可以恢复同路径一致，早期“tile 是根因”的评论已被作者纠正。仍应以当前本机后端和实际放置复测数值。

## 4. 可复算的拐点

令 `k` 为实际送验草稿数，`A` 为从首位起连续接受数。普通一轮消耗 `t₀` 秒、产 1 个 token；投机产生 `G=1+A`，包含首次拒绝替换或全中后的 bonus，bonus 到下一轮才前向入状态。EOS、输出上限时以实际提交数为准。

- `S_i=P(A≥i)`，由实测或校准的条件接受概率得到：`S_i=∏_{j≤i} P(第j位接受 | 前j−1位都接受)`；`E[G]=1+Σ S_i`。固定 `k` 时若 `α=accepted/offered`，`E[G]=1+kα`。变宽时应统计整轮收益和全部尝试成本，包括“算了草稿但一条未送验”的轮；不能用两批平均速率相除或把 `0.8–0.87` 当成每位独立概率。[DSpark 论文 §3.2](https://arxiv.org/html/2607.05147v1#S3.SS2)也以条件置信和前缀生存建模。
- `T_k` 应记录真实关键路径：`draft + verify(k+1) + checkpoint + rollback(A,k) + reseed/采样及其他`，存在重叠时用实际墙钟。吞吐 `ΣG/ΣT`，净收益条件 `E[T_k] < t₀·E[G]`；固定宽度的等价门槛 `α > (E[T_k]/t₀−1)/k`。若 `E[T_k]≥(k+1)t₀`，100% 接受也救不了。旧 FULL 的回放约按 `A+1` 行收费，代入可见高接受反而放大回放；差量回滚或全中快路径才解除该耦合。延长第 `i` 位的最低准入可取 `t₀·S_i > ΔE[T]`，再在 `0…5` 的小集合直接比较每种宽度的预测收益。
- 独立记录物理盘字节 `Bdisk`、RAM 命中字节、H2D、调用数与有效并发带宽。`Bdisk(k)` 近似按每层实际请求专家去重、剔除 RAM/VRAM 命中后做**文件区间**合并，加 Engram、预取浪费等。均匀独立路由、`E` 个专家、每行不重复选 `K` 个时，`n` 行的期望并集 `E·[1−(1−K/E)^n]`；`E=384,K=6,n=6` 时约 **5.77 倍单行**。这只是“随机、无缓存”参照，不是本地测量；存在路由局部性、I/O 合并或 BW/QD 变化时，字节比和时间比会分开。在同有效带宽的纯 I/O 极限，准入先看 `(Bverify+Bdraft_io+Breplay+Bextra)/(B₀·E[G])<1`，随后用墙钟确认。
- 端到端按 `ΔTprefill + ΔTsetup < N·(1/r₀−1/r₁)`。用 #5922 的 31,500 输入、401→306、8.5→9.2 代入：0.5/38 **损失约 24.4 s prefill，需约 2,725 个输出 token** 才抵偿；0.5/34 因 401→397、8.5→8.9，约 **150 个**。假设 runs 同口径、忽略启动差异和速率变化。量化/内存臂应先检验 prefill/TTFT；独立的解码加速不自动带来请求加速。

## 5. 对 InferSSD 8 GB/32 GB 的迁移优先级

### 5.1 先做状态提交，分别验证全接和部分拒绝

现有全宽回执（本地记录 `../benchmarks/wsl-baseline/spec-copy2048-draft-dspark-20261217T020647Z-LSykHq/summary.json`）及原日志（本地记录 `../benchmarks/wsl-baseline/spec-copy2048-draft-dspark-20261217T020647Z-LSykHq/server.log`）是 `-np 1 -c 4096 -b 1024 -ub 1024 -ngl 8`，草稿 `ngl=0`、`n_min=n_max=5`、`p_min=0`，目标 expert VRAM 配额 2 GiB/384 槽，预取关闭，既有运行 `decode_cache_hits=0`。2,675 输入、48 输出，35/35 接受、decode 0.693 tok/s、93.88 GB 专家读取、草稿约 362 ms/轮。直接从原 decode 墙钟减去 34.80 s 回放，得 **1.391 tok/s 的静态反事实**，未计不同缓存热度及新执行路径；不是合并版实测，亦缺同配置、同 prompt 的 2048-copy 无草稿臂。已有短测 `-b/-ub 256` 自适应宽度 1/1/1/2/1 共 6/6，0.546 vs 无草稿 1.014 tok/s、token IDs 一致；它与 2048-copy 是不同夹具。

- 本地 `/home/user/ds1214-lab/p02-spec-fast/engine/tools/server/server-context.cpp:3264–3348` 已在全中时保留 verifier 写入的 `[anchor,accepted drafts]`，最后一个输出由下一轮写入。部分拒绝仍是 `restore + discard tail +` 逐 token 重放 `[slot.sampled]+accepted[0:-1]`，并重复注入 tap。已有[第 40 章 §8](../40-P02宽微批部署与解码瓶颈报告.md#L148)在 8K copy **零权重 ngram** 上由 −40.2% 变为 +3.3～13.1%、token IDs 一致；该结果是方向证据，不能替代 MRE 测量。clean run 的部分回放仍占 8.60 s/11.6% decode。
- 先修正遥测口径：当前 `server-context.cpp:5333–5381` 对进入 FULL helper 一律设 `spec_recomputed=true`，`replay_rows=ids.size()`，**即使全中快速返回**。用实际回放行计数、`recompute_ms` 和 I/O 事件交叉确认。自适应的 `block_ms` 目前主动减掉 `spec_recompute_ms`，用于现有性能估计会低估拒绝成本；净收益控制器应把回放与前置 snapshot 算回。`LLAMA_SPEC_AUDIT=1` 会逐行扫词表，宜另做无审计的同构建墙钟对照。
- 部分拒绝优先做短窗差量事务：保存 raw/SWA 被覆盖行、CSA/HCA/LID compressor 旧状态与每行 KV/score，记录可见 compressed KV/index 边界和 valid begin；保留正确的 `[anchor,accepted drafts]`、缩回被拒尾；以保留 tap 推进草稿 KV，丢弃临时 tail；只在 backend 写入结束后原子发布位置和状态。可比较“旧状态快照+被接收行只重跑压缩”和“一块内离散边界的小状态版本”，不用为每行复制全上下文。失败或取消回 FULL，保持幂等。
- 本地 `/home/user/ds1214-lab/p02-spec-fast/engine/src/llama-context.cpp:76–80` 对 DSV4 把 `n_rs_seq` 清零；`engine/src/llama-kv-cache-dsv4.cpp:945–960,1296–1337` 构造器拒绝非零，尾裁还有 raw、CSA/HCA/LID 语义。已有未启用的 `rs_idx`/snapshot 代码不能靠删 guard 直接开启。可先试“恢复后对保留前缀做一个 batch”作为过渡，必须用状态与后续 logits 对照 hard1；跨 compressor 边界、ring wrap、首拒/中拒/末拒/全中、EOS/stop、连续两轮及失败回退必测。若 hard1 不等价，标为 batch-verifier 语义。

### 5.2 给目标预填充和 D02 留硬预算，逐级放置草稿

[本地 MRE 固定模型卡](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE/blob/c9247319d815e366b5ee1ac0a9a9650350c8e113/README.md)与本地 facts（本地记录 `../benchmarks/wsl-baseline/dspark-port-m1-facts.log`）：4,139,505,728 B，即 3.855 GiB；三个 MoE 层各 `128×3` 权重矩阵按选中专家读取（每行选 3/128），tap 37/38/39、滑窗 128、block 5，从 anchor 位置的 logits 取首个草稿。IQ2_XXS 路由矩阵总约 3.504 GB，每组专家 gate/up/down 共 9,123,840 B，剩余 GGUF 载荷约 606.5 MiB（含 Markov、dense、共享与元数据；不等同 GPU 实际分配）。草稿五行、三层、每行三个专家，最坏无并集重用为 45 位专家组、约 411 MB 的**逻辑权重触达**，不是每轮必读物理盘 411 MB。

1. 先保留现有 `--spec-draft-ngl 0` 的 mmap/CPU 草稿作诊断基线，尽量让热草稿页命中 Linux 文件缓存，记录草稿单独的 major fault、RAM/PSS、CPU 时间与 NVMe wait。与主干 SSD 共享一盘时，不要默认给草稿开独立的大队列或复制整份 4.14 GB 到不可回收内存。
2. 另设草稿非路由计算优先 offload 的试验。`engine/common/arg.cpp:3636–3662,3702–3724` 有 `--spec-draft-cpu-moe`、`--spec-draft-n-cpu-moe N`、`--spec-draft-override-tensor` 和 `--spec-draft-ngl`；可先小档 GPU 层数搭配 `cpu-moe`，实查 buffer 日志、input/head 和树上共享布局。逐层放置不是每专家 cap；要做 Strata 式 **0/256/512 MiB 热路由专家池** 须由现有受管缓存实现，不要把这些数写成 CLI 已有能力。0.5 十进制 GB 均分三层在 MRE 名义上约 18 专家/层，未扣对齐、索引或 staging。
3. 预算顺序：先保目标 dense/attention、prefill 工作区、KV、图和 H2D ring、桌面/WSL 余量，再给草稿。使用软硬联合余量和分相位 lease：长 prefill 禁止大草稿驻留抢占目标，decode 只在余量真实出现时升配。若加载但不启用投机，仍需测其 prefill/内存占用。D02 缓存 A/B 固定总宿主预算、锁 `prefetch=0`、锁目标路由与输出，对照 RAM 0/1280 MiB。这个档值来自[第 37 章 B13/B14](../37-Linux内存预算与三级缓存.md#L243)：512→32 RAM 缓存节约 5.27–6.73 s decode、12.956 GB 需求读，但 8K 在动态 VRAM 放置下需求读下降、请求墙钟仍 +4.89%。对 WSL 应采 `MemAvailable/cgroup`、file refault、swap、队列、提交延迟，与 `--cache-ram 0`（提示缓存）区分开。

### 5.3 宽度、任务与精确性

- 控制变量的起点 `n_min=n_max=5,p_min=0` 仅用于高命中 copy，排除自适应 1 起步；常态先用 0/2/3/5 档，加 `--spec-draft-p-min 0/0.5/0.65/0.75` 的小网格。当前 `/home/user/ds1214-lab/p02-spec-fast/engine/common/speculative.cpp:723–733,879–923` 先按 `count` 实际构造 anchor/mask 行，然后用置信头裁前缀；因此降低 `n_max` 可能降低草稿本身成本，但仅抬阈值不会省已经执行的草稿图。`n_min=5` 加置信阈值会把不足 5 的整段丢弃；扫置信时设 `n_min=1`，另看 0 草稿轮与 graph rebuild。核实不同 block 形状下的草稿质量：DSpark 对同块 noise 有可见性，缩行本身可能改变草稿。
- 首选模板续写、重复代码、固定 JSON/tool schema；再测真实 coding 与长思考；开放散文、翻译/自由聊天、短输出长输入暂以 plain 或低开销 lookup 为基线。接受率按域和位置统计，随机化独立任务及 AB/BA 冷热启动。至少报 prompt/decode/request wall、TTFT、ITL P50/P95（整块可能一次吐出多个 token）、每轮 offered/reached/kept、实际回放、物理或运行时 read bytes 口径、缓存命中、graph capture、峰值内存与 tokens/评分。
- **算法级精确：**按置信裁掉未验证的后缀、选择不投机、无损专家并集读/缓存及正确差量回滚，在相同目标行分布下不改变目标规则。InferSSD 当前 `server-context.cpp:5277–5308`（本地记录 `../benchmarks/wsl-baseline/p02-dspark-port.patch`） 实际做“逐行从目标采样，按相等前缀继续”，对于确定性点质量草稿可得到目标分布；不要求和 Strata 使用相同 RNG 轨迹，若扩展随机 `q` 且改用 `p/q`，需保留真实 `q` 和因果准入规则。该本地链接只是补丁入口，行号在上述 `p02-spec-fast` 实际文件中查。
- **数值近似：**批量验证 vs hard1 可能因归约顺序、kernel、CPU/GPU expert lane 和状态布局切换漂移。全中复用前向状态对 batch-verifier 自身语义成立，hard1 等价应以状态、下一步 logits/Top-k、路由和 token IDs 验收；精度测试固定专家放置、位置和任务。只量化草稿会改变候选和速度，但在同一目标分布的精确 verifier 下不会改变目标质量。目标 5/6 剪专家、未验证就接受、跳过目标专家/注意力或有损压缩目标状态均为有损项，须分臂。Issue 的绝对性能是在 5/6 目标上取得。

## 6. 可以超越案例的研究点

1. **短窗事务式 verifier。** 在 DSV4 memory owner 加小型写集合日志，设计 `verify_begin → commit_prefix(A+1) / abort`；目标只做首次前向；对压缩组边界、ring overwrite 和框架释放单独验收。记录每窗 snapshot/restore 实际触碰字节，比较快路径、批量回放和差量提交三档。
2. **按前缀生存和关键路径定价。** 复用现有 adaptive controller，以 width×任务×冷/热层级维护 `S_i` 及 `T_k`，加入 FULL / 差量回滚的真实花费。先用 ngram/suffix 拿易预测段，再在历史收益足够时才付 MRE 起步成本；用迟滞防止在 2/3/5 反复换图。最终目标用 `time per committed token`，并按输出预算修正 TTFT 与预填充代价。
3. **差异化缓存、保守预取与放置。** 延续 D02 三层缓存与尺寸类规则，分别记 draft/trunk 每个专家的命中概率乘关键路径节省再除驻留字节。区分“拒绝尾是否可复用”的低优先试装和已提交路径的正式提权，防止一窗预测污染 hot set；在已知路由后按位合并 I/O，或对热专家用闲置 RAM 小配额，不和 target demand 抢盘。可测的创新指标是 `committed-token SSD bytes`、需求等待 p95、显存/宿主水位、只跑草稿的首轮成本，以及总体请求墙钟。

---

## 可直接发送的摘要

[Strata #5922](https://github.com/Niko1221/Strata/issues/5922) 的正收益来自两个资源门槛同时过关。RTX 5070 12 GB、64 GB RAM 的 Windows 11 单盘机器，用 Strata 0.1.58 跑 DeepSeek-V4.1-Flash 1017、IST-DAS 2.25 bpw，主模型每 token 走 5/6 专家。原版先分草稿专家显存：主干最低槽位归零，预填充退为 16-token 窗，4.6K 提示从约 38 秒拖到 546 秒。给草稿专家限 0.5 GB，4.6K 恢复 120 tok/s；但 RAM store 仍为 38 GB 时，31.5K 预填充由 401 降到 306 tok/s。按实测解码 8.5→9.2 tok/s 计算，要生成约 2,725 token 才抵消这段预填充损失。换 36 GB 分尺寸 store 后，代码 7.8→10.1、思考 10.1→12.3，日文说明、散文持平，长提示预填充 405。尺寸分级多容纳约 16% 专家；长提示断崖为何随布局变化，作者也未确定。另有 4.25 GB 的 1017 IQ2_XXS 草稿，和我们的 1214 MRE 不是同一份权重。

这套引擎一次批量验证 anchor 和草稿；全接受保留已写状态，部分拒绝则恢复被覆盖的 KV 环行、局部重建压缩状态，不重跑整段主模型。我们的已有 2048-copy 记录中，七个宽度 5 的块全部接受，解码仍只有 0.693 tok/s：69.31 秒里有 34.80 秒在 FULL 回放。账面减掉回放得到约 1.39 tok/s，合并后的真实速度和同条件无草稿对照仍待测。验收还要注意现有日志会把进入 FULL helper 的全接受快路径记成 `recomputed=1`，应以真实回放行、耗时和 I/O 为准。

净收益上限由每轮实际提交的 \(1+A\) 个 token 决定：草稿、验证、快照、回滚、重种及额外调度的总墙钟，必须小于这些 token 的逐 token 基线成本。SSD 环境还要看一窗的冷专家并集、盘读等待和 cache 污染；相同接受率可以对应不同成本。适合先验证模板、结构化输出和代码，再扩到真实思考和开放散文。置信只决定哪段候选送验，目标仍完整验证；减少目标专家数会改变模型，批量和单 token 后端是否数值等价也需单独验收。

**三个立刻可试的点**

1. **先做同条件三臂。** 固定现有 2048-copy、`n_min=n_max=5,p_min=0`，对比关闭草稿、FULL 旧路径、全接受快路径。以 token IDs、下一轮 logits、真实 replay rows、解码墙钟和 NVMe 读量验收；另补一个稳定部分拒绝夹具。
2. **先保目标预算，再试草稿放置。** 保持当前 CPU/mmap 草稿，对照 D02 主机专家池 0/1280 MiB、预取关闭；随后单独测草稿 dense 小档 offload、路由专家留 CPU。锁住目标显存配额和 prefill 参数，比较冷/热 TTFT 及每轮草稿耗时。
3. **宽度按净耗时选。** 先测 0/2/3/5，再在候选宽度上以 `n_min=1` 扫 `p_min=0/0.5/0.65/0.75`，把空轮、部分回放和图重建全计入决策。先用模板与代码找正收益区间，再用真实思考和散文做留出验证。