已核对 #1626 的正文、三条评论、事件时间线、对应版本源码、草稿清单、关联 PR 和本机归档。**主代理需将下方详细报告写入 `/workspace/research/agents/community-maya-1626.md`**；本只读研究组未创建文件、未修改 `/home/user/ds1214-lab`，也未运行 GPU 或模型实验。

## 对外摘要

[Maya #1626](https://github.com/mw00/project-maya/issues/1626) 记录了一组小显存正收益：RTX 4070 Ti 12GB、i7-13700F、64GB DDR4 和 Intel 670p SSD，运行 DeepSeek-V4.1-Flash-1017 Maya-XS v2。三道短提示各生成 256 个 token，greedy、关闭思考；开关 DSpark 各两轮，平均 **6.29 对 5.45 tok/s，快约 15.4%**。开启后草稿接受率为 84%–86%，没有常驻显存的路由专家，但有约 50GB 主机专家缓存。报告里的 **0.6GB 是本机草稿显存占用**；XS v2 的 IQ2_XXS 草稿文件约 4.25GB。64K 是上下文配置上限，2K/8K 是独立 prefill 项，不能当成 64K 长提示后的解码成绩。

Maya 的关键是**直接提交已验证前缀**：一次目标前向验证锚点和草稿；全收时保留缓存，只把下一词留作新锚点；部分拒绝时恢复被覆盖的环形 KV 和压缩器状态，使用当轮保存的投影重建压缩器的已收前缀，不重跑整网专家。验证窗口还按专家聚合同层多行请求。净收益取决于 `E[每轮实际提交 token] × 无草稿每 token 时间 > E[草稿 + 验证 + 提交/回滚 + 放置代价]`。同系列在另一台 24GB RTX 3090 上接受率约 85%，greedy 却从 27.1 降到 22.1 tok/s：开草稿后更多目标专家落到 CPU 路径，每轮 101.1ms，抵消了每轮提交量上升。[反例与成本表](https://github.com/mw00/project-maya/issues/1321)

本机归档更直接：48 token 模板续写中，7 个满宽窗口全部 5/5；0.693 tok/s 的旧路径花了 **34.8 秒回放，占解码 50.2%**，草稿共 2.53 秒。按同一轨迹扣除回放约为 **1.39 tok/s**，值得和同配置无草稿做配对。后续收益取决于部分拒绝能否免整网复算，以及 MRE 常驻是否挤掉 D02 的热专家。质量验收应分开：固定放置下比 token、logit 与后续 KV；实际分流下再量吞吐。同期 [#1627](https://github.com/mw00/project-maya/issues/1627) 已表明，动态 CPU/GPU 分流会使同一输入的 logits 漂移，PPL 接近不能替代状态等价测试。

**三个立刻可试的点**

1. **先隔离回放。** 用同一构建、同一 2K copy 提示对照无草稿、仅加载、固定宽 5 快路径；确认全收块 `replay_rows=0`，核对输出 ID、下一轮 logits 和实际读盘。
2. **再隔离内存挤占。** MRE 专家从 CPU/RAM 起跑，保持目标固定放置，单独开关 D02 的 1280 MiB RAM 池；以每个提交 token 的等盘时间和峰值内存决定是否给草稿分少量 GPU 槽。
3. **最后选宽度。** 固定比较 `1/2/3/5`，分别测模板、代码、真实检索和自由文本；按完整轮耗时选档，保留宽度 0。优先搜索模板任务上的零权重 lookup；部分拒绝仍昂贵的任务保持窄窗。

---

# 详细报告交接：Maya #1626 的 DSpark 正收益与 InferSSD 移植

## 1. 一手证据及边界

- [Issue 正文](https://api.github.com/repos/mw00/project-maya/issues/1626)、[comments API](https://api.github.com/repos/mw00/project-maya/issues/1626/comments?per_page=100)、[timeline](https://api.github.com/repos/mw00/project-maya/issues/1626/timeline)。三条评论均为确认或致谢；维护者认可 A/B 和 PPL 对比，关闭事件没有关联提交。后文 PR 按技术关联引用。
- 硬件：单桌面 RTX 4070 Ti（12282 MiB，PCIe 4.0 x16，日志测约 23.9 GB/s，驱动 621.47），Windows 11，i7-13700F，64GB DDR4-3200，Intel 670p 2TB PCIe 3.0 QLC NVMe。初始主机可用 53–57.5GB。报告估计桌面等共占 2.5–3GB；日志具体一次起载已有约 1.3GB、加载中又增 1.2GB。
- Maya v1.2.5 `0131599a9178b105ef9a31bbba2ecb78e834d8b8`，源码编译 `-DCMAKE_CUDA_ARCHITECTURES=89 -DMAYA_NATIVE_EXPERTS=ON`。命令 `--max-context 65536 --tp 1 --threads on --vision off --cpu-threads 6 --ssd-cache auto`；环境 `DS4_STORE_ROOM_GB=6 DS4_STORE_UNBUFFERED=1`。逻辑并发为一次一个请求；短序列验证默认链，常见上限五个草稿加锚点六行，**未公开逐轮实际宽度**。引擎 window 容量 16 行，lookup 可用更宽窗口。8192 是长提示分块，prompt ring 2–3 个槽一批是 I/O 配置。
- [基准题目和入口](https://github.com/mw00/project-maya/blob/0131599a/maya.py#L8095-L8102)、[启动及 warm-up 计划](https://github.com/mw00/project-maya/blob/0131599a/maya.py#L8276-L8304)：CSV 解析、光合作用说明、弹球 HTML。解码提示的日志为 28/19/21 token；单列 prefill 2048/8192 token 中位数 95/373 tok/s。`--bench` 记录的 6.3 是单轮三题中位数，Issue 的 6.29 是两轮的均值。单 GPU setup [通常加 `--suffix-draft 3`](https://github.com/mw00/project-maya/blob/0131599a/maya.py#L10355-L10362)；Issue 列出的引擎参数未写 lookup 开关、也未贴分来源计数。复现应显式关闭 lookup 或单列 DSpark/lookup；不要将汇总 84%–86%反解成 DSpark 各位置条件通过率。
- A/B 顺序 on/none/none/on；四轮 `6.10/5.25/5.65/6.47 tok/s`，两对差 `+0.85/+0.82`。每轮恢复出厂 `expert-profile.bin`，`vram-late.txt` 和 `lane-times.txt` 恢复各臂的固定副本。RAM store 槽 `6626/6735/6812/6907`，VRAM 专家 `0/25/67/0`；on 日志头与设备权重 7.48GB、cache 0.06GB、约 356–398MiB 空闲。RAM store 约 50–53GB，载入最热专家；主干和加载草稿后共约 113.1GB 路由专家落在 CPU 路径，缓存以外继续从模型文件读。日志最后的 `expert cache 37.1% hit` 不宜当作所有 RAM/VRAM/OS 缓存的统一命中率。
- 路由专家实测混用 `IQ1_S/IQ1_S/IQ1_S` 与 `IQ1_S/IQ1_S/IQ2_XXS`，每专家约 6.912/7.649MB。模型卡标示稠密层、共享专家、嵌入和输出主类型 `Q8_0`，Engram `Q6_K`；以 [模型卡](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/blob/main/README.md) 与 Issue 各自口径列出，不强行统一目录 GB。
- [XS v2 草稿清单](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/blob/main/dspark/dspark-xs2.json) 复算：1224 条张量，文件末偏移 **4,251,725,568 B**；按 `.experts.<数字>.` 分类，三个块共 384 个路由专家、每专家三矩阵，`IQ2_XXS` 路由权重 **3,503,554,560 B**，其他张量合计 **748,168,584 B**，包括 `Q8_0`、BF16 和 F32。0.6GB 是 Issue 报告约数，和清单统计的全部非路由张量、设备实际上载量口径不同。`[37,38,39]` taps、mask `128799`、三块 `128` 专家/块、每位置取 `3`、5 槽、Markov rank 256 可从 [pack 元数据回填](https://github.com/mw00/project-maya/blob/0131599a/tools/ds4/pack_gguf.py#L218-L248) 与草稿清单交叉核实。DSpark 是相应 checkpoint 的专用草稿；MRE 卡用 `dflash` 分类，不能用 [z-lab DFlash/DFlash2](https://github.com/z-lab/dflash) 或 Tencent DFly2 的权重和跑分代替。
- 六条日语聊天 on 为 6.1/6.6/6.1/6.6/8.8/6.5 tok/s、无草稿范围 5.7–7.3。PPL 样本四篇共 1020 token：16 行算术验证 14.32/14.28，单步 14.53/14.31，无草稿重启范围 14.32–14.45。ISTA `IQ2_XXS` 默认 2.4、调 RAM store 后无草稿 4.9–5.1 tok/s，是另一量化与缓存对照。

## 2. 可移植的源码机制

| 源码 | 行为与移植意义 |
|---|---|
| [Maya `ds4_model.cu:17972–18012`](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L17972-L18012)；[草稿重播种 L17881–17911](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L17881-L17911) | 草稿执行宽度与最终验几行分开：本版本草稿先走固定 `d_block` 的锚点/噪声张量；接收前缀的目标特征作为下一轮草稿输入。不把拒绝后缀的 taps 带入下一轮。`DS4_DSPARK_LAZY` 主省草稿头、Markov 和置信度尾部工作。 |
| [验证与提交 L18632–18724](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L18632-L18724)；[回滚 L18727–18785](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L18727-L18785)；[压缩器备份 L22881 起](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L22881-L22900) | 输入 `[anchor,d1,…,dK]`，共 `K+1` 行。Greedy 比较各行 argmax，首拒处取目标 pick；采样路径用 `min(1,p/q)` 与 `[p−q]₊` 残差，使用实际 proposal law，含 sampler 截断。消费 `anchor+接受的草稿`，目标纠正/bonus 留作下一轮锚点。全收回滚早退；部分恢复被覆盖的 raw-ring 单元和压缩器旧值，用保存的投影重推进已收行，隐藏后缀压缩 KV 和索引，之后覆盖。 |
| [同层专家合并 L16529–16574](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L16529-L16574)；[窗口 PCIe 分流 L17062–17117](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L17062-L17117)；[启用条件 L9437–9447](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L9437-L9447) | 各行仍保有自己的权重和路由顺序；CPU/GPU 任务按专家合并，窗口可将暖专家按覆盖 token 数安排到 PCIe lane。`verify()` 附近有旧注释称窗口不流送专家，但开关、调度分支和 [文档](https://github.com/mw00/project-maya/blob/0131599a/docs/SETTINGS.md#L969-L986) 均证实存在窗口分流。Issue 单步微测全暖拆分约 2.04 对 2.22ms；有盘读时一次 9.11 对 6.98ms、拆分慢 30.5%；非整轮时间。 |
| [策略入口 L400–408、L469–522](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_main.cpp#L469-L522)；[决策与反馈 L154–277](https://github.com/mw00/project-maya/blob/0131599a/src/spec/draft_policy.cpp#L154-L277) | v1.2.5 `--dspark-conf` 引擎默认 0.5；累计阈值 `MAYA_DS4_DSPARK_CUM` 默认 0.5。`MAYA_DS4_DRAFT_COST=1` 可用位置×置信度实绩校正条件概率，按 `<8K/<64K/≥64K` 的轮成本选最大 token/ms。成本记录对 stall 做截断/降权；SSD-MoE 应保留未截断统计并另看 p95/p99。`--dspark off` 仍加载，`none` 才释放草稿足迹，可用三臂分离布局和生成损失。 |
| [草稿专家上限 L7675–7727](https://github.com/mw00/project-maya/blob/0131599a/src/ds4/ds4_model.cu#L7675-L7727)；[RAM store 开关](https://github.com/mw00/project-maya/blob/0131599a/docs/SETTINGS.md#L1299-L1313) | `DS4_DRAFT_VRAM=0` 限的是草稿**路由专家**数，草稿稠密、头、状态仍可驻 GPU。可按块给上限；多专家布局混在同块时不能随意封顶。`DS4_STORE_UNBUFFERED` 是 Windows 文件句柄选项，不能按名抄到 WSL。 |

质量参考：[同机 #1627](https://github.com/mw00/project-maya/issues/1627) 动态流送开启时，单步同输入两次最大 logit 差 1.37，窗口两次 2.79，单步/窗口 1.88、TV 6.3%；`MAYA_DS4_STREAM=0` 后该对照第一行 bitwise 同一，四条采样链通过。IQ1_S/IQ1_M 未被当时的 lane parity 覆盖。[PR #1628](https://github.com/mw00/project-maya/pull/1628) 随 v1.2.10 提供 `DS4_SAMPLER_FRESH=1`，让 freshly recomputed plain 与 freshly recomputed verify 相比，修测试口径，非性能补丁。

## 3. 盈亏公式、正反例

设无草稿部署每输出一词成本 \(T_0\)，拟验证 \(K\) 个草稿，\(A\) 为首拒前实际接收个数，\(S_i=P(A\ge i)\)。固定宽度稳态、避开 EOS 和输出截断时：

\[
Y_K=E[1+A]=1+\sum_{i=1}^{K}S_i,\quad
C_K=E[D+V_K+H+R(A)],\quad
\text{提速比}=Y_KT_0/C_K.
\]

\(D\) 含 draft、tap/传输/同步；\(V_K\) 要在**装了草稿且实际受挤占**的目标布局上量；若拆为无挤占验证成本与挤占项 \(\Delta M\)，只计一次。\(H\) 含检查点建立、提交和其余同步，\(R\) 含失败恢复及重算。零提案轮也要计时间和一词；本轮草稿已经生成后可比较加载态单步，部署决策须另与真正 `none` 比。`E[R]` 由前缀直方图计算：旧 FULL 模式近似每轮回放 `1+A` 行，快路径只在 `A<K` 时整网回放，delta 路径应将其压到局部状态修复。

- 草稿可花的最大时间 \(D_{\max}=T_0Y_K-E[V_K+H+R]\)。扩一位的条件为 \(S_{K+1}/\Delta C>Y_K/C_K\)（\(\Delta C>0\)，两宽在同一上下文/任务总体上估计）；已经盈利的候选之间比吞吐，含固定代价和跨轮缓存价值时评估完整轮。
- 固定 \(K=5\)、仅作示例，各位条件成功率都为 0.8，则 \(Y=3.6893\)、全收概率 32.77%；此时接受/所有已提议草稿约 53.79%。所以不能把社区报告的 **84–86% 已验证草稿汇总比例**直接代入 0.84–0.86 的等条件概率模型。
- 验证 I/O 记 `B_K=Σ层 bytes(本窗所路由物理对象并集扣除实际 VRAM/RAM/页缓存可用对象)`，另列重复读、对齐、Engram、草稿盘读和回放读。关键指标同时看 `B_round/B_plain-step`（轮读放大）、`B_round/Y`（每最终词盘字节）及 `IO exposed wait/Y`。同一专家在同层复用可共享页、读取、上传乃至解量化，仍需每行点积；层间依赖决定 p95 等待，不能单靠 GB/s。#1626 的吞吐反算约从 **183.5ms 降到 159.0ms/输出**，省约 24.5ms；未公布本机独立的草稿/验证/回滚计时，因此无法拟合它的唯一接受率拐点。
- **直接反例：[Maya #1321 后段实测](https://github.com/mw00/project-maya/issues/1321)**，单 RTX 3090/24GB、5950X、128GB、Linux、1017 Maya-XS v2、64K 上限、batch 1、v1.2.8；greedy **27.1→22.1**，T=1 **28.0→24.2**，greedy 每轮 1.03→2.37 词、37.8→101.1ms，故 \(2.37/1.03 <101.1/37.8\)。日志专家常驻 **15.61→7.19GB**、CPU lane 31%→66–68%；这是布局总变化，不能当草稿文件大小。后一次 session 用 `DRAFT_COST=1` 后 greedy 21.3→23.4、T=1 23.9→25.0；一行轮仍 60.7ms。该帖上半部 DFly2 为离线接受率与成本估计，和此处实测区分。
- **直接相关正例：[1214 MRE 模型卡](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE/blob/main/README.md)**，5070 Ti 16GB、96GB DDR5、9700X、Windows 11。1214 `UD-IQ1_M`，32K 档 T=1/top_p=1 下对 none **+25.6%**、对同调参官方草稿 **+10.4%**、实际接受 80.3% 对 82.0%。512K 档对同调参官方草稿 +9.2%，缺 none；更重的 IQ2_XS 档对 none +19.0%，压缩本身只 +2.8%，发布者归因于 NVMe 尾延迟。4.140 GB（3.855GiB）文件中 3.504GB 路由专家、约 630.7MB 非专家骨干；他们的 `48,36,24` 草稿热槽额外约 0.985GB，仅适合作 16GB 参考。`.12/.50` 是该实验阈值。
- **更新对照**：[ #1783](https://github.com/mw00/project-maya/issues/1783) 4060 Ti 16GB/128GB/Windows、1214 Maya-XS 的安装校准约 **11.15 对 11.90 tok/s**，734/898 草稿通过、最后选 `none`；评论的 WSL2/96GB 主机也展示 no-draft 的冷暖差与 RAM store 压力。[#1778](https://github.com/mw00/project-maya/issues/1778) 仅 12GB VRAM，却有 126GB RAM、约 100GB 热专家拷贝、改过目标权重且启用自动有损 disk-skip：on 约 22–25 tok/s，无 clean on/off。不要拿它当 stock 正收益。[#963](https://github.com/mw00/project-maya/pull/963) 同 60GB 预算的专家按大小分级 RAM store 比固定热拷贝约快 20%，虽设备 SSD 字节更多；多读与计算重叠可胜过少读但串行。该实验是双 5090，量化 UD-Q2_K_XL，单独作为 D02 设计证据。

## 4. 落到 8GB / 32GB WSL2 / 520GB MoE

1. **先拆掉回放，随后消除全收仍付的快照成本。** 本机 [研究总览检查点 327](../00-研究总览与进度.md#检查点-327--mre-dspark-移植agent-64m1m2-通过--全宽-block5-验证3535-接受输出正确)：7 窗 35/35、约 69.31s/48 词、93.878GB，整网 replay 34.80s，草稿 2.533s。反算去掉回放约 1.391 tok/s；归档 8K 的 **+3.3%～+13.1%** 是零权重 ngram 的实测，不是 MRE。直接早退已见 `/home/user/ds1214-lab/p02-spec-fast/engine/tools/server/server-context.cpp:3264–3278`；部分回放在 `3281–3348`；`5333–5361` 的自适应成本现减去了 `spec_recompute_ms`，若部分回放仍在，宽度评分应使用含回放的整轮时间或显式加回其期望项。初始 checkpoint 在 `728–734` 仍创建。建议在 DSV4 KV owner 引入仅投机轮使用的撤销日志：raw/SWA 覆盖槽快照，按源层保存 CSA/HCA 和索引器 carry、已完成块游标与当轮投影，提交时把拒绝尾部置为不可见。KV/历史/taps/采样状态按同一前缀发布，纠正词保持未喂入。`llama-kv-cache-dsv4.cpp:956–960,1296–1337` 表明现有 fork 缺 `split_equal(..., n_keep_tail)` 契约、禁止开启盲目 `n_rs_seq>0`；不可把普通 KV `seq_rm` 当完整回滚。按所有拒绝位点、环绕、CSA/HCA 边界、共享 KV source、EOS/取消、跨微批及下一轮连续生成验收；保留 legacy FULL 作独立正确性对照。
2. **草稿放置以总吞吐决策。** 先保持当前 `--spec-draft-ngl 0` 的 CPU 草稿权重路径；核对 actual buffer、共享目标 embedding/head 与每轮拷贝，`--spec-draft-device CUDA0` 并不意味着 4.14GB 权重全部在 GPU。建议尝试 GPU 草稿 dense/head + CPU/RAM 路由专家、再试少量 GPU 热专家；每加一草稿槽，按其减少的草稿暴露等待与挤掉目标热槽造成的等待差定价。给定机器当前带 D02 的研究起点为 1280MiB RAM、0/384 VRAM 槽、保留 1024MiB VRAM、禁预读、原有来宾 3GiB 护栏；读 [本机四臂](../37-Linux内存预算与三级缓存.md) 的短样本 `1.044/1.397/1.557/1.665 tok/s`，其中同 VRAM 档的某些输出有分叉，不能把收益与草稿直接相乘。对每档记录实际 `MemAvailable`、RSS/锁页、swap、设备峰值与 WSL 背后的共享显存；草稿优先留 RAM，双方争单盘时谨慎评估按需草稿读。对照应包含起始状态冷/暖、固定工作量、AB/BA 顺序。
3. **宽度、阈值与场景。** 先测 2K/8K 真实上下文，低风险模板 copy 与确定性代码/JSON 为第一类，开放生成、RAG 检索短答与高温为留出。宽度 `{0,1,2,3,5}`，用 `--spec-draft-n-min=max` 锁宽仅在 `p_min=0` 的诊断中；否则任一草稿低置信度会导致整段清空。部署令 n_min 低于 n_max，按 log 中各位条件通过率和累计生存定；`.12/.50` 可作为校准比较点，`cum` 是 Maya 的功能，当前本机 `common/speculative.cpp:889–922` 只查取回 confidence 的逐位 `p_min`，阈值落在 `llama_decode` 后，仅本轮截断并不会省掉已跑的草稿。宽度减少则该实现确实会改 `noise_count`，需用固定 logits/接受率和图重建实际量其代价。任务上输出与输入复用强时先试 lookup；不足时用空窗直接回普通单步。
4. **质量分级。** 状态 delta、按专家去重、按成本选择宽度、draft-only IQ2/更小头或 lookup，只要目标验证完整并保持正确的采样合同，就可保持量化目标语义；同精度不同内核/布局仍需验数值。当前 InferSSD server 读到的是目标采样 pick 与草稿比对，可信的普适测试是验证路径使用同一个目标采样律，不能直接宣称它已实现 Maya 的 \(p/q\) 接受。若 stochastic gate 偷看当前实际抽出的候选并选择是否参与 \(p/q\)，需纠正 proposal law；可采用目标独立抽样比对，或 [本地停门证明](../32-单盘投机解码的守恒与决策.md) 的“先完成当前位本征验收，再决定是否计算下一行”。`DISK_SKIP_W`、`RAM_SKIP_W`、目标 top-k 减专家、直接采纳高置信草稿、[FLy #1645](https://github.com/mw00/project-maya/pull/1645) 允许目标本来会拒绝的草稿，均为有损/改目标选择；与无损对照分表。FLy 的 +1.2% greedy / +8.0% T=1 单请求来自 3090+5080、1017 IQ2_XXS，与这台 8GB 不可混算。

## 5. 可以超越 Maya 的研究点

- **把优化目标从“行数”改成“物理冷专家等待”。** 从 D02 层级供给、草稿前任务信号、前缀生存曲线估计下一段边际价值；支持 `2+2+2`、`3+3`、满宽及 A1，按到达概率付账。用现有普通解码同样享有相同复用和 cache 容量的强基线；分别报告暴露等待、p95 和读放大。Maya 的宽度成本表是参照，未显式建模每轮冷专家分布。
- **事务化验证与专家租约联动。** 区分“模型状态提交”和“权重缓存准入”：拒绝尾仍可保留有真实预期再用的权重，禁止其 taps、状态和路由统计污染已提交前缀。在 CPU/GPU/SSD 执行器基于 `(层、专家、物理区间、布局)` 共享去重；按露出的等盘微秒/字节给 D02 分配容量。记录 pivot 层、需求读/投机读、重复解包、回滚后的重用，直接验证收益因果。
- **后置研究：用 I/O 成本预算替代树节点预算。** [Maya #402](https://github.com/mw00/project-maya/issues/402) 的树验证是社区提案，非 #1626 的实现。等链式 delta 与同层合并稳定后先验证首位双分支，仅对共享专家高、额外冷读少的分支开树；Markov 条件转移、树 mask、压缩状态所有权和 stochastic 多提议合同都要单独核查。发布的对照须同时给出每最终 token 冷读字节、首次分歧位置、吞吐与资源峰值。