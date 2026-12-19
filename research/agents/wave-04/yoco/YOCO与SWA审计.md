# DeepSeek-V4.1：YOCO Prefill Compaction 与 SWA Bounded Replay 源码审计

**移植建议：先做保持全历史语义的裁剪，再把 140-token 重放作为独立的近似实验。** 本次固定的 DeepInfer 确实会在第 20 层切换为短查询布局，同时用全长边界 hidden 写主 KV 和检索索引。官方部署问答明确称 bounded replay 产生的是**近似 SWA KV**。本机 InferSSD 已有每层 raw SWA 环和层间压缩 KV 共享，但当前图仍对每个 ubatch 的所有输入行跑完 40 层，只在末尾挑输出行；把输入、压缩历史或每层计算直接裁到最后 140 个位置会改变结果。

证据范围：`references/DeepInfer` HEAD = `5393484725695547dbe5e84f28688ea5b11ea762`；`agents/wave-01/deploy/source` HEAD = `875de804fb0ac92f9ea76cc09bc807a680f4e75c`。以下 `DI:`、`I:` 文件行号相对两树根目录；HF 配置与权重索引采用项目已有的固定提交证据。只读取两棵源码树和项目资料；只执行本目录自写 Python。官方出处与固定链接见 [原始链接](原始链接.md)。

## 1. 模型、长度、请求语义

| 项目 | 固定证据与边界 |
|---|---|
| 开源版的目标权重 | `DI:README.md:5–7,33–44,75–79` 支持 DeepSeek-V4.1-Flash，默认下载 **1017**；本地路径/ModelScope 只是来源选择。`deepinfer/hugging_face/config.py:241–266` 校验 `deepseek_v41` 和视觉/文本架构，权重走 HF 完整性检查（`deepseek.py:502–537`）；静态代码允许符合契约的 HF 工件，不表示此提交已验证 **1214**，也不接受 InferSSD GGUF 作为同类输入。项目固定 1017/1214 的 `config.json` 与 `inference/config.json` 相同，48 个同名分片 LFS 哈希全部不同（`agents/wave-01/arch/01-架构与缓存报告.md:15–25`）；因此结构推导可比，权重、回归阈值、prefix/DSpark 状态必须分别验证。 |
| 架构边界 | V4.1 40 主层，W=128，压缩比 0–1 层为 0、2–19 为 2、20–39 为 1（层号从 0 开始）；KV 源 `[2,8,14,20]`，索引查询源 `[2,8,14,20,24,28,32,36]`，Engram `[1,14]`，DFlash 条件取 `[37,38,39]`。HF 加载器由首个 ratio=1 的索引导出 `n_prefill_layer=20`（`DI:deepinfer/hugging_face/config.py:64–89,150–165,275–322`）；`_n_prefill_layer` 的 docstring 有歧义，运行代码把 **20 包含在 consumer**，其压缩投影依旧为全长。HF 路径明确设 `yoco_swa_share_hidden=False`（`:20–49`）；后半每层 SWA 从本层输入计算，和共享全长主 KV 的输入不是一回事。 |
| 长度 | 两版模型卡标称 1,048,576 上下文；65,536 也是 YaRN 原始参考长度，二者均非本机可用窗口。DeepInfer `max_model_len` 是输入加输出总长，未显式传入时源码用 4,096（`DI:deepinfer/config.py:11–16,39–40,68–71`），离线示例显式 32,768，`--long_context` 示例 16,389 输入 + 4,096 输出。`examples/README.md:110–122` 的 131,072 是 benchmark **生成的提示长度**；benchmark 默认 `max_model_len=1<<20`，另有 `non_cached_tokens`、chunk 与并发参数（`examples/benchmark.py:29–50,100–104,176–190,300–315,374–385`）。引擎会为投机/ZOS 增加 runtime 位置余量，并检查 KV 能否容纳（`llm_engine.py:469–473`、`scheduler.hpp:96–123,751–756`）。生产文档的长度分桶、32,768 调度预算、128 重放宽度各自独立。 |
| 多轮与可观察输出 | 把历史/工具/视觉事件重编码成整条 token 序列是对话模板能力；同一请求分 chunk 的计算、进程内 fork、下一轮跨请求命中、普通逐 token decode 是四件事。开源入口 `add_request` 以传入序列新建请求；不带持久会话 ID 自动承接上一轮 KV（`DI:deepinfer/engine/llm_engine.py:552–565,588–657`）。两种截断在入口都会强制关闭 `prompt_logprobs`；compact 缺少前段 logits 行，mask 前段 SWA 已被改写。生成 token 的 logprob/top-k 仍是另一输出。对多轮 prefix，逐 token 匹配真实模板、思考/工具历史、图像内容及位置契约；用相同字符串、相同消息数或同模型名不足以判定命中。 |

## 2. DeepInfer：从 C++ 计划到采样

记 `N` 为当前请求的序列长度（`seq_data->get_len()`），某一 prompt chunk 为 `[a,b)`，其中 `a=seqlen_k-seqlen_q`、`b=seqlen_k`；`K` 为配置尾段宽度，`s=max(0,N-K)`，`v` 为已有效的 SWA 状态起点。**以整个请求的 N 定界，而非每个 chunk 的末尾。**

| 运行点（前缀 `DI:`） | 逐段因果与约束 |
|---|---|
| `deepinfer/environ.py:206–213`；`model_metadata_utils.py:76–91,168–175`；`worker/model_runner.py:113–120,246–259` | 模式默认 `off`，`K` 默认 0；`mask`/`compact` 显式设置。拓扑需 `0<n_prefill_layer<n_layer`；`K>=W+B_business` 在 worker 与 C++ 双检。`examples/benchmark.py:36–51` 裸 `--yoco_clip` 是 140，不带该参数是 off。开关影响 prefill；不是把 decode 改成 K 长上下文。 |
| `csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:161–179,230–310,375–387,686` | 对位置 `p`，SWA 可见闭区间 `[max(0,p-W+1,s,v),p]`，若左端超过 p 则为空。拆为 `[a-W,a)` 中有效历史和本 chunk 新行两段（pivot 为两组 offset/count）。`mask` 保留所有 query；compact 以 `clip=clamp(N-K-a,0,b-a-1)` 保留 `[a+clip,b)`。全在 s 之前的 chunk 仍有末行占位，此行 SWA 可见域空且 store slot=-1；正常 compact 行按绝对 `p` 写环。占位行的历史压缩读及输出计算可仍存在，不能把它解释为一个有效生成结果。 |
| 同文件 `:312–372,489–498`；`deepinfer/model_executor/input_metadata/yoco.py:90–125,127–196` | `mask` 仅替换 SWA pivots；compact 更新 query 索引、绝对 positions、`cu_seqlens_q`、SWA slot、各压缩比的 query 范围等。每个保留 `p` 的压缩可见行数仍为 `floor((p+1)/r)`，按序列压缩基址定位，`cu_seqlens_k` 保留全局范围。不得按 compact 行号重置 RoPE 或组号。CP>1 先 compact 再重新镜像划分，按 full→compact 映射传贡献、配 mask 跳过 padding；单贡献 rank 用广播、多贡献用 all-gather（C++ `:185–227`，`v4_modules/yoco.py:55–109`）。 |
| `deepinfer/model_executor/models/deepseek.py:119–139,196–251`；`decoder_layer.py:134–173`；`v4_modules/yoco.py:112–144` | 第 20 层前先切 metadata；进入该层后做两份边界：在 full HC/残差路径取完整 attention-norm hidden，在 compact 路径 gather hidden、lazy HC 四项、已共享的 top-k 与候选 query 行。失效 full merged index、候选 MQA 长度和调度元数据。后半层主体仍执行注意力、HC、FFN，只是 query/逐行写入变窄；边界全长 norm、共享主 KV 投影保留。 |
| `deepinfer/model_executor/models/v4_modules/attn.py:260–275,365–393,417–431,731–782,821–852,873–885` | CED 全长支路取第一个 consumer 的 **attention-norm** full hidden；仅 KV owner 投影全长 main latent，再依拓扑写 index K（可取 owner 的 pre-RoPE latent）；压缩读者共享历史。真正的 Q、检索权重、top-k 查询和每层本地 SWA 使用当前 compact hidden。纯 SWA 层不执行 full 压缩写。当前有效拓扑中层 20 是唯一后半区主 KV owner；第 20 层之后共享该压缩历史不等于共享每层 raw SWA。 |
| `csrc/engine/prepare_sample.cpp:170–206`；`deepinfer/engine/llm_engine.py:552–560` | 采样独立按同一 clip 算法重算每序列输出偏移，选 `output_base+out_len-1`，采样 position 仍是 `seqlen_k`。非最终 chunk 的结果丢弃；中间 chunk 占位保证可寻址。decode 走所有需要的 query 行（包括投机验证）；输出 contract 变更不能只改 attention。 |

**等价性的范围。** 两种截断的保留行对 SWA 看同一组绝对位置，也看同一组合法主 KV/索引历史；保留行的 HC/FFN/输出继续按该布局运行。行依赖等价成立于相同数值路径及有效状态；`mask` 可以写矩形外的 full 环槽，compact 不写，这些槽不应作为有效结果比较或对外复用。`off` 的 SWA 可见域没有矩形下界，早期值可以经过多层传向尾部；`mask≈compact` 不能用来认证 `compact==off`。官方 L1 验元数据，L2 要兼容 YOCO HF、8 个设备并固定 teacher forcing，对比生成 logprob/top-k，带 DFlash 时还有滞后一轮的 confidence 探针；脚本的缺省长度上限 32,768，且对比对象是两种截断（`examples/yoco/README.md:3–41`、`yoco_equiv.py:489–528,661–715,890–933`）。本次没有运行这些官方测试。

## 3. 生产 Encoder replay 与开源缺口

[官方部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md#L163-L245) 的三种对象：

1. **Paged block KV**：主 KV 和索引 K；生产按 128 token 页组织，可持久到独立 3FS，按真实 token 前缀查元数据、异步获取、校验后换入。兼容依据包括部署配置、模型权重、用户组、模板/tokenizer 变化造成的 token 差异、布局/值变化（Q&A `:163–201`）。旧压缩行仍是长上下文的一部分。
2. **SWA 状态**：运行时每序列的环与压缩边界状态；生产跨请求只留前 20 层 SWA 的对齐窗口到本机主存（可按目录远机拉取，不入 3FS）。Q&A 的 128+6 行、528 B/行给出 1,415,040 B；prefill 末 chunk 保存时先留 1 token 后向下按 128 对齐，decode 在经过 128 边界时另存 replica，最多跨过 5 token。后半 SWA 不进入 prefix cache；C2 在非重叠组且 128 对齐时无跨存储边界的未完成组，普通 ubatch 边界没有自动获得此性质。P→D 活跃交接仍需完整有效状态。开源提供 `StateBlock` 分区、短 slice、完整 `TO_CE`、恢复 helper（`DI:deepinfer/worker/cache_engine.py:90–115,144–179,199–246,708–794`），不能把内部 `state_size_to_disk` 变量名当成生产 SWA 实际写 SSD 的证据。
3. **命中和重建策略**：生产先按 `max(0,L−134)` 给 block 命中上限，再取 128 对齐的 block 命中 `L1`；SWA 若在 `[L1−128,L1]` 有合格锚点，逻辑命中保留 L1，否则从 `max(0,L1−128)` 重放到原命中前沿并继续未命中 suffix。重放区域用 `max(s,i−127)..i`，只重建 SWA；已命中的压缩主 KV/索引不覆盖。这里 128 是重放的 token 数上界，成本仍取决于执行层、内核和历史读取。Decoder replay 则在前半已产出全长边界后重建后半 SWA；文档的 128 是叙述参数，公开示例实际保留 140，Q&A 精确重放的 2,560 是深度×窗口的量级例（`:233–245`）。

**可达性核查：** C++ 存在 `swa_valid_start` 绑定、零填充与 SWA 可见域 clamp（`DI:csrc/engine/pybind_sequence.cpp:134`；`prepare_tensor_input_v4.cpp:389–415,652–674`），但 `fill_cp_prefill_descriptors:418–450` 明确写 `cached_blocks=0`，注释注明离线请求拥有所有页。`scheduler.hpp:85–90,1263` 的 `truncate_len` 在此实现仅接收并保存；审阅 `_schedule:405–504`、`fork_seq:1155–1215`、`llm_engine.py:617–657`，未找到生产哈希链匹配、`L−134` 实施、SWA miss 自动选择回退点、冻结已命中压缩页的在线闭环。局部 KV/状态 helper 也不是完整 KV 服务。`benchmark.py:337–385` 的 warm prefix 先算**同一已有请求计划**再 fork；fork pin block/state，后续可克隆状态和尾块（`scheduler.hpp:459–483`），不证明新轮自动命中。RDMA/3FS、VE/P/D 服务编排及跨副本负载均衡由 README 列为未随开源版提供的服务组件。

**DSpark 的数值分别使用。** `USE_NEXTN_DECODE` 缺省 5，0 才关闭草稿；`ENABLE_MTP_VARLEN` 控制置信度调度，关闭它不等于关闭草稿。checkpoint `dspark_block_size=5` 限最大 width；主体取 `[37,38,39]` 的条件特征，`deepseek.py:129–139,218–251` 要求 compact 时所有 target 在边界同侧，且 Engram 只能在 producer；同侧才能用一套行布局写 DFlash main cache。草稿/验证/回退读到的 accepted frontier 及 query 绝对位置需共同一致。`environ.py:129–140,232–235` 的 business rollback 未配置时为 0，和运行时环余量不同：启用 DSpark 时 `B_runtime=max(B_business,3×max_nextn+1)`，width 上限 5 时是至少 16，故此 checkout 的物理 inference ring 是 144 行起（`cache_engine.py:90–109`）；截断校验只比较 `W+B_business`。线上文档的 6、代码中 benchmark 的 business 1、物理 ring 的 16 以及例子 K=140 均不可互换。物理留多少与最早**实际可回退位置**需在目标调度验证，不能因环能装 144 就断言 140 必错，也不能用配置校验通过证明每种回滚都安全。线上动态验证 +4–7% 的比较对象是 EP64/DP64 固定 5 草稿，非本机冷 prefill（Q&A `:299–324`）。

## 4. InferSSD 前向依赖及可迁移规则

| `I:engine/src/models/deepseek41.cpp` | 读写关系及安全裁剪点 |
|---|---|
| `:244–274,1384–1408` | Engram 在 block 前修改 HC 流；n-gram 依绝对位置和 raw KV cells 的 token metadata，最多还需要 3 个前驱。一个 token 多 seq ID 被拒绝；纯 embedding 路径跳过 Engram。前半层、新 chunk 与视觉边界的 token 元数据不能按后半 query 布局删除。HC 的 residual、`pre_mix`、`post`、`comb` 必须一起变换，混合系数作用滞后一子层。 |
| `:1080–1118,627–668,1249–1304` | Q 和每层私有 raw KV 用该层 `cur` 与绝对 RoPE；即使同层某位置不需要 logits 或 attention 输出，其 raw KV 也可能被更晚 query 或后续 decode 读。压缩与 raw 在 attention 中同时使用，sinks/掩码/变换保持原合约。当前执行写缓存后创建 raw/comp 拼接，真正拆查询和 KV 长度须重建 raw input、sparse index/dense mask，不能沿用旧形状。 |
| `:1120–1217` | KV owner `attn_comp_wkv(cur)`，ratio=2 还需评分、归约及 restore/persist 等跨 ubatch 状态。ratio=1 没有多 token 池化，但早期每个位置仍各产一个 latent；owner 的 pre-RoPE latent 投影 index K，两个缓存写都为 graph side effect。对目标拓扑，`cur` 在 20 层正好是边界 norm 输出，**先分出全新行的 layer-20 压缩/索引写入，再裁 attention/FFN 行**；只保存最后一段第 20 层 `cur` 会漏历史。已命中且校验通过的旧行则从 cache 读，不重写。任何改版权重若有 20 之后的新 KV owner 从当前 hidden 写全历史，不能套这个边界条件。 |
| `:832–842,891–955,1219–1246,1317–1369` | 点查 top-k 的 query 可以裁，但检索基表和因果有效范围不随之缩短。层 20 的候选块及各源 top-k 按 query 行复用，重新建布局要保留同一绝对行、顺序、可见范围及后端执行资格。**头注释 `:41–43` 已过时**：单流、条件齐全且计划压缩宽超过 `2048×8` 时已有候选实现；多流不走同分支。64K/128K 的 ratio=1 历史超过阈值，把 cache 截成 140 行会连候选算法都改掉。 |
| `:1409–1497` | 现有图的 `inp_out_ids` gather 在 40 层之后，仅缩最终 HC collapse、输出 norm 和词表投影；没有后半 query compact 或全长压缩写/短查询分支。当前目标构图无内嵌 MTP（`:44–49`）；同仓独立 draft 支持不能证明 1214 草稿组合、回退与本补丁等价。 |

**可丢弃的最小单位是某一层的某类行。** 对每一层做逆向活跃集合：从请求的 logits/embeddings、后续 decode 实际会读的 raw 状态、草稿条件、所有需提交的缓存写与状态转移出发，沿逐行算子、SWA、压缩、候选/检索、n-gram 的边取闭包。仅不在闭包中的计算/临时行可删。原始历史对一个未来 query 的直接 raw 可见性只需窗宽；已经精确算出的旧 raw 可在最后消费者之后回收（保护允许回滚和后续 ubatch）；这不等于在求它的上游时也能删掉旧位置。对压缩历史，任一未来 query 的 top-k 可变，某行当前落选不能作为永久删除规则。可减少物化或传输中的无用行，历史源仍须可寻址。第一轮应只开放单流纯文本、KV owner 布局已验证、无草稿且只取末尾输出；请求全 logits/embedding、未知 owner、跨流、形状/状态不满足时保留原图。若采用近似重放，必须用独立缓存策略标识，避免把后半近似 SWA 当成严格 `off` 状态；缓存键至少承载 checkpoint、量化/adapter、tokenization/视觉、位置方案、运行图/近似模式及状态格式。

**严格尾段怎么推。** 假定前 20 层与第 20 层主/索引 KV 写都已对新行精确完成，后 20 层的跨 token 依赖除了对已固定历史 KV 的检索/读取，只剩本层原始滑窗；每过一个后半 attention，最早依赖最多左移 `W−1`。`D=20`。只要最后一个 logit，边界最多需 `1+D(W−1)=2541` 个位置；还要保持每层最终 `R=W+B` 个 raw 写入，最深 raw 来自第 `D−1` 次层间变换，边界所需至多 `max(R+(D−1)(W−1),1+D(W−1))`。例如 `B=6` 得 2547，`B=0` 得 2541。这是**边界 hidden 和闭包的长度**，实施时每层早期暖机输出即使不精确也不得再出现在待验收集合；更干净的做法是逐层向右收缩读/算集合，只 materialize 真正需求。若跨 chunk 保留边界/暖机状态，其生命周期需横跨实际 ubatch，且逻辑上先完成当前 chunk 的主/索引写；不可只在最后一个 512 行 ubatch 重启后半层。可将 `K=2547` 作为预算用统一尾段实现的保守窗（每层使用相同宽度，只有闭包内的结果保证精确）。这个推导只证明依赖，后端因 shape 改变引起的量化/归约/并列 top-k 数值差异另做 A/B。

**反例与迁移门槛。** 合成 W=4、D=3、末位 11 的模型，位置 2 可以经三次跨度 3 的局部边影响末位；直接只保留最后 4 行会丢失此影响，甚至在精确边界再左删 1 行也会改变输出。历史压缩索引可选位置 0；ratio 2 的 `(0,1)` 成组，按位置 1 切 chunk 若无 partial carry 会把 `(1,2)` 错当一组；从新轮首个不同 token 后继续复用也是错。`I:engine/src/llama-kv-cache-dsv4.cpp:954–961,1279–1354` 禁用 position shift、拒绝中段删除、活动历史回退受 `n_rs_seq=0` 限制，序列拷贝只支持完整序列。InferSSD 的 `.prompt` 恢复是既有另一套格式（`I:docs/prefix-cache.md:8–63`），本报告没有证明其可保存/恢复 1214 选择性重放状态。首个落地切点宜是 `inp_out_ids` 向后半闭包传播 + 分离 layer-20 写路径；按跨 chunk、候选开关临界点（含 16,384 压缩行附近）、回滚到可触位置、显式 prefix 恢复、分叉或模板变更逐项验收。优先跑无 DSpark 的 off↔精确 A/B；再单独跑 mask↔compact、off↔近似、DFlash 首/末轮与拒绝回滚。测选中行、KV/LID 写地址、层间持久状态、logits/KL、连续回合长文检索、TTFT/p95 及盘读总字节。

## 5. 本机 64K / 128K：可复算边界

本机已有硬件证据（`02-硬件与访问实验.md:1–30`）：Win11 / Ryzen 7 7745HX / 32 GiB RAM / RTX 4070 Laptop 8 GiB、CC 8.9 / PC300 SSD。DeepInfer 官方硬件为 SM100 与 Ascend 950；其 prefill benchmark 用 4 张 SM100 或 8 张 NPU，decode 用 64 张，因此以下只讨论 **InferSSD 待移植**。本机 1214 真实权重长上下文的收益，预算先记 **0**，不把形状估算当作已可兑现的首字提速。

单序列 F16 K-only、官方四 owner 拓扑、SWA 非 full、`U=n_ubatch=512`、`N` 取输入位置数且另留输出空间。铺满 prompt 时每个完全在尾区外的 chunk 仍留一个占位；无额外切分时每个 consumer 的行数为 `min(N,K)+floor(max(N-K,0)/512)`。表内统一尾段把 20 个后半层都按同一形状计，忽略可进一步层层收缩的机会。数值只计 **主体 layer×query 行**，不计仍必须全长的边界 norm、主 KV/索引建立、图准备、I/O、回退；理想倍数只适用于行成本完全等权且无额外开销的模型。

| 输入 | 140 近似：每个后半层行数 / 总主体行可省 | 2547 依赖闭包预算：每个后半层行数 / 总主体行可省 | 现有固定满容量 KV 逻辑载荷（以此 C 例算） |
|---:|---:|---:|---:|
| 65,536 | 267 / 49.7963%，理想 1.9919× | 2670 / 47.9630%，理想 1.9217× | 350 MiB + 36 KiB |
| 131,072 | 395 / 49.8493%，理想 1.9940× | 2798 / 48.9326%，理想 1.9582× | 670 MiB + 36 KiB |

- **常驻收益保守为 0 MiB。** 现版 raw 已由 `align256(128+512)=768` 行×40×1024 B 限到 30 MiB；后半 20 层只占其中 15 MiB，仍须留 ring 和 decode 状态。历史压缩主 KV/LID 各四份共按 ratio=1 的共同容量预留 320/640 MiB，另 36 KiB 压缩状态（`I:engine/src/llama-kv-cache-iswa.cpp:68–79`、`llama-kv-cache-dsv4.cpp:1036–1156`）。单独按四源真实 ratio 分配可把历史逻辑载荷降为 200/400 MiB、节省 120/240 MiB，这是独立的容量改造，不能计入 YOCO；实际 KV 位置、grow 及图临时量另外测。
- **冷 prefill 的时间预算需要剖面。** 若实测可裁部分占旧 TTFT 比例 `f`、该部分实际可省比例 `r`、新增 gather/同步/额外搬运占旧 TTFT `d`，则 `T新/T旧=1−f·r+d`。例如 `f=25%`、`r=95%`、`d=5%` 仅是敏感性示例，收益 18.75%、1.23×；若 `f·r<=d` 可能无益或更慢。SSD 按层/按专家摊销、热专家复用率、缩小的 CUDA/CPU 子批利用率和 full 分支都可能改变 f/r；64K/128K 均不给实测秒数承诺。已有同机 SSD 大块短测约 3 GB/s；若冷 prefix 读要搬 200/400 MiB 理想有效历史，仅介质吞吐对应约 70/140 ms，尚无随机页排队、校验、解码或同步，更不能据此反推实际 TTFT。若 prefix 已有可用状态，只对未命中的 suffix 和少量 replay 计新工作，不从完整输入再扣一半。
- **另一条本机证据仅用于排序。** `agents/wave-03/kv-proto/report.zh-CN.md:29–48` 中主存 CPU 单查询两段直达避免物化 64.25/128.25 MiB，p50 由 11.942/16.697 ms 到 7.041/7.022 ms；完整压缩历史仍在。同机这条低风险路径比丢历史 KV 更值得先试；它是独立微基准，不能和 YOCO 比例相乘。

## 6. 自写验证

在本目录执行 `python -I -B yoco_logic.py`，7 项通过；`python -I -B yoco_logic.py --budget` 复算表中主体行。测试覆盖小尺寸所有 chunk 形状、绝对行号/环槽、mask/compact 同域与 off 反例、最小依赖闭包/下一 token（含两位置回退）、ratio 1/2 历史和候选反例、前缀命中/未命中/编辑/不足一页。模型用整数局部依赖与可见性验证规则，不模拟数值 softmax、真实权重、TileLang/GGML 内核和 DSpark 接受率。源码审查与真实 1214 单机 A/B 的边界分别保持：本次交付的是依赖、反例和可复算工作量，实际收益与质量待用合法取得的目标权重验证。
