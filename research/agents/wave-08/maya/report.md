# Project Maya：DeepSeek 1214 / DSpark MRE 定提交源码审计

## 0. 研究结论与进入条件

- **可审计执行路径。** 默认分支 `main` 与带注释标签 `v1.2.16` 都落实到 [`58ad9406b09306780e809c23f8ec70463f398b73`][commit]，Git tree `da604f34ec52c719e0e0e45b7a99e3288e479490`（递归 2,780 项，`truncated=false`）。`maya-ds4` 的 C++/CUDA/HIP 主体、专家核、采样器、pack 工具与 Windows 包装均公开；[CMake L1227–1246][build] 实际将源码链接为 `maya-ds4`。最新标签的[发布说明][rel]是 Qwen4 多卡 PCIe 修复，不是 DeepSeek 1214/MRE 发布公告。单独存有[关键源码索引](source-evidence.md)。
- **1214 主干与 MRE 草稿要过不同的门。** 标准安装器的 DeepSeek 清单在此提交明确是 **1017**。1214 文本/工具：结构相容有社区报告，特定 pack 还受类型、布局、tokenizer、Engram 及旁件约束。MRE：**此提交的公开外部 DSpark GGUF 导入器明确拒绝 `IQ2_XXS` 和 `Q6_K` 输入**，尽管引擎有这两类算子。需要能合法产生并审计 Maya 旁车清单的对应接口/提交，以及实际模型身份和 pack 兼容证据；不能用模型卡中的启动片段填补这段缺口。MRE 的 Hessian/GPTQ 与 SmartQ6K 生成端未在本仓找到对应源码；仅为旧卡给的术语和规格，量化算法审计由另一组负责。
- **8 GiB / 约 17 GiB 可用 RAM 的单盘研究机：启动和净收益均未证实。** 先过无草稿的 1214 精确目标路径：固定稠密张量、头、每会话 KV、workspace/备份及峰值都能容纳，分片和同版 Engram 完整，Windows 提交预算/页文件和盘余量独立满足。再考虑已通过格式/身份门槛的 MRE；卡的 4.140 GB 文件和 630.7 MB 非路由张量均不能当作实测显存增量。对照须分别记录冷／热窗口、每轮实际核验/提交长度、固定显存和各层的 CPU/SSD 未命中；本轮仅静态审阅。

证据标记：**源码**指此提交的可定位执行链；**上游文档**是项目说明或项目自报测量；**社区报告**是 issue/旧卡，未由本轮复验。只通过 `gh api`/`gh search` 取公开 GitHub 文本/元数据，并读工作区既有研究文本；未请求任何模型资产（含 HEAD、Range、头部），未触碰下载中内容，未执行 Maya、构建、部署或跑试验。

## 1. 版本、checkpoint 和实物归属

| 审计点 | 证据与判定 |
|---|---|
| 正式选择器 | [docs/MODELS.md L80–109][models]、[tools/ds4/download_gguf.json L1–10][manifest]：1017 Maya-S（340 GB）/XS v2（277 GB，约 128 GB 机器常驻档位，Engram 在盘）以及 1017 第三方配置。`maya.py` 的 `ds4_drafter_step`/`ds4_pack_step` 是自动伴件选取与 pack 封装入口；[校准 L7906–7951][cal]及[配置 L10276–10286][config]可将草稿关闭。1017 的下载配置不能当 1214 对应表。 |
| 手工跨版本的门 | [#1729][issue] 仍开放。社区的[同形状/文本与视觉分片报告][issue-shards]与[10×3090 EXL3 记录][issue-mix]支持“有条件兼容”，后者含本地修补，不能替代固定树上的支持保证。[另一份 8×3090 报告][issue-other]也用了本地补丁及不同环境。旧研究 [`wave-01/engines`](../../wave-01/engines/非InferSSD引擎兼容性报告.md) 的 1214 Maya-XS 只是既有不完整快照；本轮未刷新任何模型资产。 |
| 视觉和混合格式 | `tools/ds4/vision_pack.py::pack` 假定单官方 safetensors shard，遇非视觉张量中止；`tools/ds4/pack.py::vision_bf16` 把官方 `SHARD1` 当完整 BF16 tower，`need()` 主要验文本/Engram。[视觉打包源码][vision]、[EXL3 pack 源码][exvision]与 #1729 的 1214 多片情况相符；同版预提取完整 tower 是另一条分支。`src/ds4/ds4_model.cu::mv_any` 对含非零 `fmt` 批次按整批选择 GGUF，社区报告 1214 混 EXL3/F16 prefill 触发拒核；[源码 L18515–18519][mv-any]可确认分派，不能据此概括所有 1214 量化。另一个 `pack.py` FP8 后处理变量覆盖修复 [#1734][pr] 当时未合入。 |
| 许可证 | 根 [MIT 原文][mit]，`src/ds4/`、采样器、`serve/` 与 `tools/ds4/` 按 [LICENSES.md L40–61][licenses] 随根 MIT；复用保留版权及许可。vendored ggml/exllamav3/beellama 依各自 MIT notices。Qwen4 引擎另有 Maya Attribution 1.0，不能套到 DS4。根 `LICENSE.deepseek-v41` 在 [LICENSES.md L63–72][model-license] 明指 1017 权重；1214 权重与 MRE 的条件须看其独立发布，Maya MIT 不能替它们担保。 |

## 2. 从 GGUF 到 Maya pack：MRE 的真正阻断点

| 文件与函数 | 固定提交所证实的行为／踩坑 |
|---|---|
| [`tools/ds4/drafter_from_gguf.py::manifest` L32–148][importer] | 仅接受 `general.architecture=dflash`、三个 block、`target_layers=[37,38,39]`、single-pass，并检查噪声词、专家几何、必备与未知张量、重叠和字节范围。`PRECISIONS={0,30,39}`（F32/BF16/MXFP4），还二次要求路由三矩阵为 MXFP4。因此按旧卡所称 MRE `IQ2_XXS` expert、`Q6_K/Q8_0` dense，就算名字/shape 恰好相容，固定导入器也会拒绝；这是**实际代码**，文档也仅承诺 F32/BF16/MXFP4。 |
| [`drafter_from_gguf.py::convert` L151–239][convert] / [`pack_gguf.py::verify_existing_gguf` L118–150][sourcecheck] | 导入器写 JSON（tensor 映射、几何、源文件大小/Header SHA256）；其同名 `.bin` 以链接表达原文件，Windows 尝试硬链接、失败才走复制分支。相对路径中的空白、跨盘及缺旁件需处理；header hash/大小/范围校验不验证权重 payload 或 checkpoint 身份。复制路径可能占额外盘面。 |
| [`tools/ds4/pack_gguf.py::main` L450–477、L628–684][pack] / [`dspark_fill` L240–277][geom] | 主干 GGUF 转 Maya `ds4.txt`/`tensors.txt` 等；`--drafter` 是 JSON，不是 GGUF；同名 `.bin` 存在才合并 `mtp.0..2`，注意力 `wo_a` 按 group 切 slice。`dspark_fill` 从主干已有键、草稿 JSON、最后用结构匹配的 V4.1 默认值补缺；缺几何且不能补时会告警略过草稿。默认模板 5 个候选位置、噪声 128799、rank 256、128 experts / top-3、tap 37/38/39；这是结构判据，不辨别 1017/1214 权重。同目录自动 glob 多个布局存在混用风险。 |
| [`tools/ds4/drafter_pack.py::requant` L79–165][requant] | Maya 自带从已有 DSpark `.bin/.json` 通过 ggml 重新量化的通路，枚举含 `IQ2_XXS`、`Q6_K`，产出 Maya 格式；这解释了“引擎可以具备混精度核，而外部导入器仍拒绝”。它不能证明会识别外部 MRE GGUF 或重现 MicaQuant 的校准权重。EXL3 的 [`pack.py::use_drafter_experts` L258–329][donor] 是另一条替换路由专家的路径。 |
| [`ds4_model.cu::expert_layout_mx` L3459–3506][xl]、[`ds4_packinfo.cpp` L257–391][pinfo] | 引擎按 `mtp.N.ffn.experts.E.w{1,3,2}.weight` 寻址；低位核及 CPU lane 兼容性、每角色的字节跨度/同型和连续布局都要过，且 gate/up 同型。`pack-info` 检查 dtype/几何/张量与缺核；精度核通过不等于 pack 通过、更不等于校验结果正确。`--dspark on` 遇无 `mtp.*` 的可启动包为告警，不可仅凭服务 READY 判定启用。 |
| [`src/ds4/ds4_iq.cu` L71–86、L2496–2509、L2631–2642][iq] / [`ds4_iq_cpu.cpp` L1543–1566、L2126–2205][iqcpu] | `IQ2_XXS` blocks 为 66 B/256 值；`Q6_K` 为 210 B/256 值，GPU 有 Q6_K 多列路径，`HOLD56` 还受 `R==2`、`NC==5/6`、`hold56` 等门控，不能只凭 5 位草稿保证触发。CPU 对 IQ2_XXS 有专门分派和 ISA/几何选择；卡的吞吐增益不能跨 CPU/编译器移用。 |

## 3. DSpark：候选、目标校验及回滚（逐函数）

| 文件与函数 | 具体执行语义与可踩坑处 |
|---|---|
| [`src/ds4/ds4_model.cu::tap` L23606–23619][tap]、[`seed_drafter` L18630–18689][seed] | `tap` 在指定目标层入口取 mHC streams 的均值，按目标层顺序拼入 host taps；`seed_drafter` 按设备投影、归一化，再为各草稿块的窗口 ring 填入 KV。它有自己的 ring，不能把“取 trunk 隐状态”理解为直接共享整个目标 KV。 |
| [`draft` / `draft_` L18691–18748、L18860–19003][draft] | 首位置 `y`、其余为 noise，三块各走本身的 attention / MoE（`Layer::mtp` 用自己的 128 / top-3）；随后用共享的目标输出头产生 logits，Markov 用前一个 token 逐位置修正，置信度 head 决定剪枝信息。几何给 `T=5` 时，代码由 `tok[i+1]` 提出至多 5 个候选，仍受 `room-1`、上下文、`DS4_DSPARK_MAX`、置信度配置剪掉。`LAZY` 仅在单头设备、无 dump、有剪枝阈值时分步算头；不会短路前面的三个块和各自 routed experts。`DS4_DSPARK_SAMPLE=1` 还要求正温、无 penalties、没有 lookup 候选竞争；`QTEMP` 只改真实提案分布。 |
| [`src/ds4/ds4_main.cpp::round` L458–598][round] | 常规默认单点门槛 0.5，累计乘积门槛 0.5；`DS4_DRAFT_COST` 的成本策略等另有门控。只截前缀，`--suffix-draft` 默认最短匹配 3，可单独提案，也可在首词相同且预计收益更好时替换 DSpark 前缀。`made`、`offered` 和 `accepted` 是不同量；8 GiB 对比时，用 `none` 且关 suffix 作为纯目标基线才不会混入 lookup 成果。 |
| [`ds4_model.cu::verify` L19390–19503][verify]、[`src/kernels/cuda/sampler.cu::sampler_kernel` / `sample_verify` L449–505、L562–580][sample] | 目标模型用 `[y,d₁,…,dₖ]` 同时算 `k+1` 行，`forward(...,0)` 禁止提前给草稿播未提交的 taps。贪婪逐行比目标 argmax，遇首差停；采样用相同请求的温度、top-k/p/min-p 和目标 penalties/logit bias 得到 `p`，实际抽样提案保留 `q`，确定性草稿/lookup 视为点质量。核以 `min(1,p(d)/q(d))` 接受，首拒从 `max(0,p−q)` 归一化补样；全部接受用最后一行从 `p` 补一词。RNG 分流，所以分布相同也不等于同 seed 同 token。这里的 `p` 是 Maya 实际采样链：[`sampler_kernel` L224–225][kmax] 将 `top_k=0` 或超限值限制在 64，并非整个词表上的无截断抽样。源码另有 `q(d)<=0` 及残差零浮点护栏。 |
| [`rollback` L19548–19604][rollback]、[`round` L543–550][round] | `m` 为通过草稿数，保留 `m+1` 条**输入**缓存（已知 `y` + 接受前缀），擦除被覆盖的 SWA ring 行并恢复/重放 compressor，截断 `pos/toks/ctoks`，只用保留 taps 重种草稿。补样 `next` 随前缀发出，成为下轮输入；不是把被拒窗口中 `next` 的 KV 强行保留。`keep>=T` 不回滚。首拒后即使余行已算过，它们也不会提交，算过的专家读取成本却不会退回。 |
| [`can_draft_multi/draft_multi` L19006–19043][multi-draft]、[`verify_multi`/`rollback_run` L26670–26822][multi-verify]、[`ds4_part_impl.inc::part_verify` L399–451][part] | 多会话可合并确定性草稿；批处理草稿入口注明 argmax-only，不能从单请求 sampled 路径推断批结果。并发保存/恢复各自 ring、压缩状态、序列；跨进程另走链路 `kVerify`，检查回复再回滚，链路坏时报错。单请求与并发的 QoS、KV、Q 处理须分开。 |

**精确性条件。** 在固定目标权重、采样链、窗口算术、关闭近似选项时，普通 `verify` 的随机校验规则保持目标分布，贪婪提交的是该目标窗口逐位 argmax。接近并列时，CPU/GPU 路径、精度和计算次序改变得到的目标 logits 可能不同，严格校验也不能还原另一条路径的 logits。`DS4_FLY_WINDOW>0` 是明示改答案的近似校验；`MAYA_DS4_DISK_SKIP_W` / `MAYA_DS4_RAM_SKIP_W`、降低 `--experts`、`MAYA_DS4_DENSE_REQ` 重量化也改变目标。`DS4_MARKOV_Q8` 是草稿端 Markov 权重的重编码，应记录为草稿/接受率变量，rank 非 32 倍数时拒绝。参见[近似校验 L19506–19544][fly]、[目标路径变更说明][approx]和[Markov 代码 L4125–4135][markov]。区别于 `DS4_SKIP_UNPICKED`：后者只针对 prefill 已确定不选的专家停止传输，并且同步等待时机有代价，[文档][unpicked]的 bit-parity 是特定条件的自报结果。

**三类回退要分开。**

1. **拒稿或无可核验候选：**拒稿用校验结果及上面的 `rollback`；`round()` 无可用提案直接 `step` + `sample`（也可按独立策略走 suffix）。`off` 保留已加载草稿，关闭其提案；`none` 在 load 排除 `mtp.*`，省掉草稿常驻，但 suffix 仍可要求验证缓冲区。看 [`ds4_main.cpp` L4167、L4212–4219 和 L4429–4431][flags]、[`Options` L44–58][opts]。
2. **专家缓存未命中：**CPU 算、PCIe lane 流到 GPU 算或 helper 的计算/交付分支取决于 placement 和 route；目标 router 权重与检验规则不会因为常规未命中而主动少算选中的专家。`cudaHostAlloc` / `cudaMalloc`、运行中 forward/verify 的失败会沿 `false` 或错误退出；不应当成拒稿后自动 `--dspark none` 继续。显式 `on` 但包没有草稿是独立的告警情形。
3. **启动选择或软失败：**`load` 的视觉加载允许告警后转文本；默认 TP 的不合适几何和自动测算有另一套重排/重载路径，不能拿它当 draft OOM 自动恢复。安装器 `maya.py` 的试跑校准只能说明它会按测量选择 `on`/`none`；不会为手工导入器放宽 dtype。[load 视觉 L4461–4478][visionload]、[options 与 TP 备注][opts]、[校准][cal]。

## 4. 低显存、专家与上下文的真实下限

| 源码落点 | 资金/字节流与坑 |
|---|---|
| [`ds4_model.cu::load` L4689–4728][dense]、[L4848–4926][workspace]、[L5272–5339][loadorder] | 单卡检查 trunk attention、shared experts、头及所持草稿 dense 是否在 VRAM 能放下；随后还有 KV/rings、attention/indexer scratch、logits、spec/rollback、多会话状态、prefill chunk、PCIe staging。CPU lane 与 `--vram-experts` 只搬**路由**专家。`dalloc()` 实际 `cudaMalloc` 失败向上报错。源码错误里的 `need + 2.5e9` 是提示余量（十进制），不能当通用精确启动下限。 |
| [`keep_b` L9616][keep]、[`place_experts` L8117–8445、L8660–8892][place]、[`ds4_place.hpp::queue`/`split`][split] | 先以重新读出的 free VRAM 扣 reserve 和 late，再乘 `vram_experts`；TP 还受最紧成员的槽位与各成员真实字节限制。trunk 静态 hot 由 profile/预算选，可有 recent 和备用槽；`draft_caps` 每草稿块限制 GPU expert 槽上限，紧张时仍可不到上限。此 CLI 底层 [`Options::reserve_mib` L31][opts] 是 600 MiB，参数 `--reserve-mib`；`docs/SETTINGS.md` L331–352 的 700→300 和“8 GB 无池”段落说的是 **GLM**，不能套 DS4。Maya 设置器参数/late 另行作用；Windows 桌面占用亦应先扣掉。 |
| [`layer` L25525、L25810–25964、L26011–26122][route]、[`cpu_experts` L12859–12988][cpu] / [`stream_expert` L6362 起][stream] | 主路由基于每位置的当前 FFN 输入算 logits、选 `l.k_exp` 并输出权重；根据 VRAM 表分发。host-routed 分支把同专家的行归组，GPU 专家 + CPU 加权输出 + shared path 合并；其他分支在设备侧 publish 路由后分发 CPU/PCIe/helper。草稿和目标各自路由：**候选 token 被目标接受，不表示复用了草稿专家计算，也不表示目标只校验路由 ID**。目标真正算 logits；即便多行共用某些专家，拒绝行也已可能产生读取。 |
| [`place_experts` 后半 L8760–8838][host]、[`load_experts_mx` L8895–9080][load-ex] | GGUF 的非 GPU 专家可保留文件映射，让页缓存保留能容纳的热页；另有复制/显式 RAM store、预热，再从盘回填，以及 pinned staging。EXL3 根据格式和可用 RAM 选映射或显式 host allocations。RAM tier 有普通页和 pinned staging；不能用“机器 RAM + 页文件”估 CPU lane 带宽，也不能按专家文件映射大小当实时 RSS。 |
| [`load` 的 Engram 初始化 L5146–5238][engram]、[`src/ds4/ds4_engram_io.hpp::EgReader`][egreader] | Engram 是另一条按行读的 I/O 通路，含小 row cache；默认不把整表放 RAM，特定 Windows GGUF Engram-only 文件主动取消映射走对齐非缓冲读（混合片例外），可选整表 RAM 模式不适用于本研究机。Windows 默认 64 reader threads；单盘要算 Engram 与冷 routed experts 的争用。 |

**可带回联合模型的守恒式。** 按每个 GPU 单独检查 `dense_trunk + KV/context + workspace + staging + dense_draft + draft_state + routed_slots + safety_reserve ≤ 可用 GPU 预算`，另外检查 host 的 pinned/普通工作集、Windows commit、SSD 容量和吞吐。三块 `DS4_DRAFT_VRAM` 的变动要用**各块实际槽位 × 对齐后字节**比较；同量化的磁盘节省、常驻 dense 差额和专家槽差额是三种量。以旧卡规格作差额的量级示例：固定 **108** 个草稿槽，stock→MRE 的路由槽差约 `108×(18.80−9.12) MB≈1.045 GB`，再加约 `0.651 GB` 非路由张量差；若实际比较推荐的 stock **72** vs MRE **108** 槽，则专家槽差仅约 **0.369 GB**。均未计对齐 spare、scratch、KV、头的共享或实际加载表示；4.367 GB 文件差不能直接给 GPU 专家预算。两种情况均不是本机峰值观测。旧卡相对指标来自 16 GB GPU / 96 GB RAM，且与本机盘/CPU/上下文压力不同。

**一轮的理论记账。** `m` 个草稿通过，提交期望 `E[1+m]=1+Σᵢ P(前 i 个全部通过)`；把草稿成本、全 `k+1` 行目标成本、拒前还原/重种和 CPU/PCIe/SSD 等待计在分母。每层冷专家量优先按每轮所选 ID 的并集（扣掉热槽/暖页） × 各 expert 字节建模，而不是 `k·top-k` 或“只读 commit 的专家”；用置信度乘积作为项目的阈值启发，不把它当已校准的真实通过概率。`STAT` 文档 [L3–13][timing] 的 `draft_ms`、`verify_ms` 是已有主机计时，尤其排除了校验采样等，不能代替端到端时间。

## 5. Windows、构建要求与验收边界

| 项目 | 条件与证据 |
|---|---|
| 启动与编译版本 | [START-MAYA.bat L9–45][winbat] 建自己的 `.venv`，常规 `py`/`python` 探测要求 64 位 Python 3.10+；调用 `maya.py`。固定 [CMake L10、L31–32][cmake-min] 要求 CMake 3.24+、C++20，Ninja 为安装器选择；[原生 Windows 文档][win]建议 Win10/11 x64、VS 2022 MSVC v143 和 Windows SDK、CUDA 12.8。源码 [`maya.py::nvcc_range/find_nvcc` L2327–2368][nvcc] 的探测范围：Blackwell 从 12.8，否则通常从 12.0；Volta 限 CUDA 12.x，CUDA 13 面向 RTX 20+；VS 2026 配 CUDA 13.2+。`nvidia-smi` 的 driver capability 不代表已安装匹配 Toolkit。AMD Windows 另走 HIP SDK/ROCm wheel 与 `compile_engine_hip`；见[源码][hip]和[上游文档][win-hip]。已查到 Windows 代码分支，不等同于目标机实证。 |
| 文件路径与 IO | [`src/ds4/ds4_os.hpp::pread_full/pread_par/map_ro`][win-io] 用 `ReadFile` 的高/低 32 位 offset 或 `MapViewOfFile`；Engram 的只读旁件还用 `FILE_FLAG_NO_BUFFERING` 限制对齐读取。POSIX 分支和 Windows 路径不同。外部旁车默认 `.json`/`.bin` 同名；同盘无空白的相对路径及硬链接失败的复制成本，见第 2 节。 |
| 物理 RAM、commit 和 WSL | [`os::ram_avail/commit` L824–850][win-commit] 分取 `ullAvailPhys` 和 `ullAvailPageFile`（加上估计的可扩展量）；`Impl::commit_margin/room/charged` [L2125–2157][commitbudget] 的集成 GPU 特例留 `max(8 GiB, 10%物理 RAM)` 并减 helper；一般 host/pin 分配仍受系统和驱动限制。`halloc` 用 portable `cudaHostAlloc`，失败返回错误。[Windows 文档][win-memory] 建议页文件约所选 GPU 总 VRAM 加 9 GB、避免其 WSL2 pinned RAM 限制；这是项目建议和经验，有独显系统的 pagefile 不可当作物理热页或显存。对 8 GiB 机同时计算 pagefile 与模型（含 Engram、旁件、链接失败或格外被复制的文件）占同一盘时的余量。 |
| 可观察性／测试边界 | `ds4_packinfo` 的 shape/dtype 与 kernel 映射检查适合判断装包契约；[`.github/workflows/tests.yml` L96–159][ci] 有 DS4 CPU/IQ/FLy 等测试源码，[`serve/test_dspark_dp.py`][fake] 是 fake engine 的服务统计测试。`ds4_main.cpp` 有 `--spec-eval`、`--sampler-test` 源码，连同 kernel 段只能证明它们的检查内容。公开文本和上述记录未覆盖 **16/8GB 原生 Windows + 同一固定提交 + 1214 MRE 旁车 + 相同目标 pack** 的可复核端到端组合。 |

**给总报告的判定：** 可以引用 Maya 的公开实现作为“对候选做整窗目标计算、首拒截断、按最小充分状态回滚、路由专家可跨 GPU／RAM／SSD”的案例。对 `8 GiB / ~17 GiB 可用 RAM`，目前把 MRE 标为**导入契约受阻、固定预算未定、净提速未测**；对已有 1214 Maya 格式旁车与满足预算的机器，可讨论条件性运行路径，不能把 v1.2.16 的 1017 安装选择或模型卡性能当本机可用结果。

[commit]: https://github.com/mw00/project-maya/commit/58ad9406b09306780e809c23f8ec70463f398b73
[rel]: https://github.com/mw00/project-maya/releases/tag/v1.2.16
[build]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/CMakeLists.txt#L1227-L1246
[models]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/MODELS.md#L80-L109
[manifest]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/download_gguf.json#L1-L10
[cal]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/maya.py#L7906-L7951
[config]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/maya.py#L10276-L10286
[issue]: https://github.com/mw00/project-maya/issues/1729
[issue-shards]: https://github.com/mw00/project-maya/issues/1729#issuecomment-7711452211
[issue-mix]: https://github.com/mw00/project-maya/issues/1729#issuecomment-7720845134
[issue-other]: https://github.com/mw00/project-maya/issues/1729#issuecomment-7722454141
[vision]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/vision_pack.py#L142-L159
[exvision]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack.py#L54-L123
[mv-any]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L18515-L18519
[pr]: https://github.com/mw00/project-maya/pull/1734
[mit]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSE
[licenses]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSES.md#L40-L61
[model-license]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSES.md#L63-L72
[importer]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L32-L148
[convert]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L151-L239
[sourcecheck]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack_gguf.py#L118-L150
[pack]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack_gguf.py#L628-L684
[geom]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack_gguf.py#L240-L277
[requant]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_pack.py#L79-L165
[donor]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack.py#L258-L329
[xl]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L3459-L3506
[pinfo]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_packinfo.cpp#L257-L391
[iq]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_iq.cu#L2496-L2509
[iqcpu]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_iq_cpu.cpp#L2126-L2205
[tap]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L23606-L23619
[seed]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L18630-L18689
[draft]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L18691-L19003
[round]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_main.cpp#L458-L598
[verify]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19390-L19503
[sample]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/kernels/cuda/sampler.cu#L449-L505
[rollback]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19548-L19604
[multi-draft]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19006-L19043
[multi-verify]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L26670-L26822
[part]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_part_impl.inc#L399-L451
[fly]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19506-L19544
[approx]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/SETTINGS.md#L1260-L1276
[markov]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4125-L4135
[unpicked]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/ds4-skip-unpicked.md#L1-L33
[flags]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_main.cpp#L4212-L4219
[opts]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.hpp#L27-L73
[visionload]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4461-L4478
[dense]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4689-L4728
[workspace]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4848-L4926
[loadorder]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L5272-L5339
[keep]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L9616
[place]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L8117-L8445
[split]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_place.hpp#L39-L152
[route]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L25764-L26122
[cpu]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L12859-L12988
[stream]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L6362-L6410
[host]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L8760-L8838
[load-ex]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L8895-L9080
[engram]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L5146-L5238
[egreader]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_engram_io.hpp#L142-L275
[timing]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/ds4-draft-timing.md#L3-L13
[winbat]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/START-MAYA.bat#L9-L45
[cmake-min]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/CMakeLists.txt#L10-L32
[win]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/WINDOWS.md#L5-L22
[nvcc]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/maya.py#L2327-L2368
[hip]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/maya.py#L4091-L4155
[win-hip]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/WINDOWS.md#L67-L78
[win-io]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_os.hpp#L174-L328
[win-commit]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_os.hpp#L824-L850
[commitbudget]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L2125-L2157
[win-memory]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/docs/WINDOWS.md#L47-L68
[ci]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/.github/workflows/tests.yml#L96-L159
[fake]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/serve/test_dspark_dp.py#L23-L79
[kmax]: https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/kernels/cuda/sampler.cu#L218-L225
