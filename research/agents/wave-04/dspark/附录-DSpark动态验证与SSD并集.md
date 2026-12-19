# 附录：DSpark 动态验证的公开实现与 SSD 并集调度

**结论。** DeepInfer 在固定提交 `5393484725695547dbe5e84f28688ea5b11ea762` 已公开 DSpark 草稿、带采样的验证、可变长预算选择、设备侧预算分配和推测状态提交。它以设备图的验证行数和运行时间定价；本机 SSD 卸载还须给**新增非驻留专家的并集字节**定价。同样验证六行，在合成双流中仅换分配，就从 4.961 GB 降到 1.654 GB；批总速率变高，但其中一个流变慢。1214 有原生公开草稿权重；这个提交的开箱示例是 1017，项目所用文本 GGUF 路径仍须补齐匹配草稿、验证和状态管理。以下是静态源码审计和合成复算，未执行外部代码或下载权重。

## 1. 官方算法、模型版本和开源范围

- **DSpark 论文** [arXiv:2607.05147v1](https://arxiv.org/html/2607.05147v1)：§2.1 是标准推测解码；§3.1 是并行草稿骨干 + 每位置的低秩 Markov 增量，后者依赖上一个已采出的草稿 token，缓解后缀接受率下降。§3.2.1 用条件接受概率 `c[r,j]`，用分位置温度缩放（STS）校准；§3.2.2 把连续前缀生存概率 `S[r,j]=∏_{i≤j}c[r,i]` 当作新增第 `j` 个验证位的边际收益。给定 `Q` 行、`R` 请求，固定留 `R` 个基本位，取全批最多 `Q−R` 个前缀扩展；同成本且正确处理同分时，全局按 `S` 排序就能保持前缀。以 `E[输出]/T(Q)` 选预算；§5.2 用旧置信度跨图桶搜索预算，当前置信度只做固定额度分配。论文 §3.2.2 及附录 A 明确警告：若用同轮后部置信度回头决定是否验证前面的已采样 token，会有选择偏差。
- **V4-Flash/Pro 与 V4.1 分开。** [旧 V4 技术报告](https://arxiv.org/abs/2606.19348) 和 [V4-Flash-DSpark](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)、[V4-Pro-DSpark](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-DSpark) 卡对应旧 V4：两张卡明示是在原目标上附加草稿模块，vLLM 示例为 7 个草稿、`draft_sample_method=greedy`，这是草稿采样方式；两张卡另推荐目标 `temperature=1, top_p=1`。示例没有给出 DeepInfer 式动态调度已经可用的证据，七位也不能迁移到 V4.1。官方 [DeepSpec](https://github.com/deepseek-ai/DeepSpec) 是训练与离线接受率评估仓库，含 Qwen3 4B/8B/14B、Gemma 4 12B-it 等配套实验权重；它不是生产服务调度器发布物。
- **V4.1 Flash 原生包。** [V4.1 技术报告](https://arxiv.org/abs/2609.19969v1) 讲 CED、CSA2、SWA bounded replay、KV 体积；报告所说 SSD/主机持久化 KV 和本项目 SSD 冷专家读是两种流量。官方 [1017](https://api-docs.deepseek.com/news/news261017/) → [1214](https://api-docs.deepseek.com/news/news261214/) 是两版权重。两份固定版配置（[1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)、[1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)）均声明 `DeepseekV41ForCausalLM`、`dspark_block_size=5`、`num_nextn_predict_layers=3`、目标特征层 `[37,38,39]`、Markov 秩 256、草稿路由 128 选 3。形状相同不足以混用 1017/1214 草稿；项目[官方权重审计](../../wave-01/weights/1214权重与极低位量化调研.md)按发布树确认为 1214 原生包中第 44–46 片草稿模块约 7.933 GB；[本项目 GGUF 头审计](../../../03-架构与权重实证.md)覆盖的常规文本 GGUF 没带这三层。1214 [模型卡的最小推理](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/README.md) 有 DSpark forward，生成入口仍走普通自回归。1214 公告归因于更少工具往返的应用端任务时间，不是 DSpark 解码测速。
- **DeepInfer 支持边界。** 固定版 [README L5–29、L33–42、L56–83](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/README.md#L5-L83) 列 V4.1-Flash、SM100 / Ascend 950 与 Linux，默认下载仍指 `1017`。架构注册与同目录配置/权重加载说明 1214 具有结构匹配的初步证据，不能替代版本实跑。没有找到本提交明确点名 1214 的动态验证实测、目标 GGUF 导入与 SSD 专家卸载/并集调度。README L38–42 和 [Q&A L17–21、L133–169、L181–183](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md#L133-L183) 明示完整生产 KV 缓存系统、VE/Prefill/Decode 拆分服务、DP 负载均衡未随离线发布（若干引擎侧能力已有实现）；Q&A L318–320 说内部草稿稍新，未见该内部版本的可复核权重/参数。公开的验证预算代码与未公开的整套服务是不同组件。

## 2. 固定提交追栈

表中 `references/DeepInfer/` 为统一前缀，锚点均指对应提交。更多原始链接见[来源表](原始链接.md)。

| 环节 | 代码路径及行号 | 实现要点 |
|---|---|---|
| 开关、能力上限 | [`deepinfer/environ.py:129–151`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/environ.py#L129-L151)；[`deepinfer/config.py:86–104`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/config.py#L86-L104)；`deepinfer/model_config_loader.py:8–16,43–58`；`deepinfer/hugging_face/config.py:179–196,249–251`；`deepinfer/model_executor/models/__init__.py:16` | `USE_NEXTN_DECODE=5` 默认最大草稿位，0 关闭；受模型 block size 上限约束。`ENABLE_MTP_VARLEN=1` 开启自适应；关闭 varlen 与关闭草稿是不同操作。置信温度可用标量或逐位值，默认 1.0，并非拿到生产拟合参数。 |
| 草拟及保存 `q` | [`deepinfer/model_executor/models/mtp/dflash.py:238–277,287–348`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/mtp/dflash.py#L238-L348)；同文件 `50–83,148–194`；`deepinfer/model_executor/layers/mtp_info_pool.py:70–90` | 并行计算草稿块，然后逐位置用前一个 token 的 Markov 投影修正 logits，**先算本位置信度、再采本位 token**。存草稿 token、实际提议分布及可选 top-k 索引；置信度只给调度用。公开变长验证仍可能生成满宽草稿，剪验证位不能直接等价于剪草稿开销。 |
| 图曲线 | `deepinfer/worker/base.py:296–315`；[`deepinfer/worker/model_runner.py:606–667`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/worker/model_runner.py#L606-L667)；`deepinfer/engine/llm_engine.py:269` | 捕图后按 graph bucket 缓存/测 forward 毫秒；测时随机路由、事件计时并取截尾均值。空曲线走全部现有草稿 `1+nd`，因此单开开关也要看 graph/profile 路径。 |
| CPU 预算与长度 | [`csrc/engine/mtp_varlen.hpp:160–333`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/csrc/engine/mtp_varlen.hpp#L160-L333)；`csrc/engine/scheduler.hpp:697–712,1293–1357` | `process_MTPInfo` 先存逐位累计乘积、保留新旧两轮；`N` 轮用 `N−2` 队列选图档，按“期望输出 / (启动 forward + 非负运行时斜率修正 + sampler 中位耗时)”枚举，不在第一个下坡处停。非 ZOS 时按 `N−1` 排名填本轮 `seqlen_q`；ZOS 在 CPU 结果上做设备修正。显式 `simple` 同步本地最佳 Q 的上中位数、向图桶取整；`complex` 在 rank 最优范围内按收益 SUM/耗时 MAX 再比较；`disable` 保留本 rank 决策。 |
| ZOS 设备分配 | [`deepinfer/worker/worker.py:114–163,188–264`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/worker/worker.py#L114-L264)；[`deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py:31–108`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/layers/tilelang_ops/cuda/schedule_mtp_varlen.py#L31-L108)；`deepinfer/model_executor/layers/tilelang_ops/asc/schedule_mtp_varlen.py:35–164` | 前轮 post-process 与本轮 forward 重叠。CPU 给 `total_q`，重叠请求按 remap 读上一轮设备置信度，累计乘积并全局取 `total_q−R`；CUDA 实际做比较计名次，同分按扁平行序。更新每序列 q/偏移，长度写 pinned host buffer，采样前校正 CPU 元数据。q 长度分配和 k 长度修正是两步。 |
| 目标验证与输出 | [`deepinfer/model_executor/layers/target_sampling.py:484–551`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/layers/target_sampling.py#L484-L551)；`deepinfer/model_executor/layers/sampler_utils.py:122–196`；[`deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py:473–526`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/layers/tilelang_ops/cuda/fused_sample.py#L473-L526)；`deepinfer/model_executor/layers/tilelang_ops/random_sampling.py:44–90`；`deepinfer/model_executor/layers/tilelang_ops/sampler.py:134–171,292–356` | 目标同批计算每个待验位置；温度、top-p/top-k 后带实际草稿分布做拒绝采样。`force_topk` 会把草稿概率重映射并处理目标支持外质量；拒绝与常规采样用分开的 RNG 流。只有首拒绝之前的连续前缀有效，再输出该处纠正 token；若全部通过，则输出额外的目标 token。EOS、结构化停止和长度限制可以提前截断。 |
| 提交、回滚与覆盖 | [`csrc/engine/scheduler.hpp:1012–1096`](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/csrc/engine/scheduler.hpp#L1012-L1096)；`csrc/engine/sequence.hpp:217–222`；`csrc/engine/outputs.hpp:194–259`；`deepinfer/model_executor/layers/tilelang_ops/cuda/compute_seqlens_k_zos.py:28–37`；`deepinfer/model_executor/models/mtp/dflash.py:206–236` | 缓存逻辑先乐观推进 `q=1+depth`，按实际提交计数改为 `旧位置+token_cnt`；确认尚未 forward 的最终 token 留下一轮。ZOS 以设备实际接受计数修正 k；草稿 SWA 的特定拒绝槽会在再读前覆盖。拒绝的 KV 可物理写过，后续不可见；不是从未计算/没有 I/O，也无需通用的逐字节清零。 |

**分布保真、贪婪、复现是三个命题。** 对目标概率 `p`、实际提议 `q`，若候选 `x∼q`，以 `min(1,p(x)/q(x))` 接受；拒绝时从归一化 `[p−q]_+` 采样。逐位条件分布保持，与草稿是否准、是否加速无关；实际内核边界是经温度、截断、浮点/定点舍入的运行时分布，而非理想未量化实数模型。`temperature=0` 的目标贪婪只要求和同一目标实现逐位置 argmax 一致（含平局）；贪婪草稿也能配随机目标，但须把实际提议按点质量处理或与新抽的目标 token 严格匹配，不能把任意软草稿概率塞给拒绝公式。只用固定 seed 比逐 token 不等同于比较分布；README L27–28 把 batch invariant 和固定 `seq_seed` 复现模式区别开，并要求确定性采样关闭 varlen。源码有测试证据，例如 `random_sampling.py:575–655` 的分布/穷举，`schedule_mtp_varlen.py:134–175` 的参考对照；`tests/models/test_offline_inference.py:108–143` 的 PPL 测试明确设 `VARLEN=0`，不能据此宣称 varlen 端到端逐 seed 一致。

**回滚的移植门槛。** 提交时须同时保持序列长度、KV 读边界、SWA 环、压缩累加/索引、Engram 历史与结构化 matcher 一致；不接受的草稿后缀不能进入下一步可读前缀。`deepinfer/structure_output/mask.py:133–150` 有适配 matcher 的临时推进与回退；`deepinfer/environ.py:232–235` 的运行时回退保留、`deepinfer/worker/cache_engine.py:90–93,230–231` 的 SWA/压缩环容量，与 README/Q&A 的有界 prefill 重放窗口是不同口径。移植至少测首位拒绝、中间拒绝、全收、EOS、跨 SWA/压缩边界、结构化输出、抢占后下一步 logits；这里没有在 GGUF 上验收这些状态条件。

## 3. 性能数字怎样读

- **动态 vs 固定-5（V4.1 Flash）。** [官方 Q&A L299–324](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md#L299-L324) 的 Open-PerfectBlend 接受长度和 EP64/DP64 曲线组合为**估算吞吐**。每 rank 并发 60 时，验证草稿 `5→3.58`（−28.4%），表中接受长度 `3.30→3.21`，估算 `13,730→14,466 tok/s/rank`（+5.4%）；并发 72 为 +6.7%，96 为 +11.0%，16 反而 −1.5%。接受数、验证数、最终输出数的口径不能交换。固定版公开 sweep 设置 varlen=0（`examples/sweep/run_sweep.sh:30–36`）；`examples/sweep/plot_pareto.py:58–68` 用 `τ` 把固定深度的 SPS 换算到输出速率，拒绝把同一 `τ` 再乘到 varlen 数据上。
- **DSpark vs MTP-1（旧 V4）。** [DSpark 论文 §1、§5.4](https://arxiv.org/html/2607.05147v1#S5.SS4) 是生产真实流量 Pareto：匹配批总吞吐时，每用户速率 V4-Flash +60%–85%、V4-Pro +57%–78%；匹配每用户目标时，V4-Pro 35 tok/s/user 的批总吞吐 +52%，50 档名义 +406%，基线已陷低并发。它同时比较草稿设计与调度，不能拆读成动态预算单独加速，更不能视为单请求、SSD 本机倍率。
- **本机应各报**：稳态总提交 token/秒、单流/分请求提交 token/秒、轮时间和 P95/P99 流式卡顿、TTFT、目标计算行数、首拒位置、物理盘字节/提交 token。一个慢而输出多的轮次可提高稳态 TPS，同时增加单次流式间隔；`batch TPS / R` 只是平均，不给慢流保证。

## 4. 独立 SSD 决策规则

标定输入见 [`simulations/profile.json:2–12`](../../../simulations/profile.json) 与 [`simulations/model.py:86–89,108–136,158–166`](../../../simulations/model.py)。`1.80044 GB` 是 40 层共 240 次路由选出的全冷压缩逻辑字节（原值 1.800437760）；这里使用十进制 GB。题设 25% **基准步字节命中**去除一次，短时 β=2.85 GB/s、持续 β=2.28 GB/s（`sustained=.80`）、放大 `amp=1.002`：基准盘流约 **1.35303 GB/步**，盘时 **0.47475 / 0.59343 s**，仅专家盘时上界 **2.106 / 1.685 tok/s**。全冷无放大是 0.63173 s/步；命中率不是 25% RAM 容量，也不能乘到已经扣掉驻留集合的并集。现有模拟 `spec_len=0`，代入投机时 `accept=.75` 是常条件率示例、`spec_union=0` 选通用路由模型，`draft_s=.05` 是输入假设，不能解读为已实测 DSpark。画像还含 `qd=8`、`latency_ms=.152`、`ssd_4k=.117`、`overlap=.62`、`ram_cache=8`、`cache_eff=.93`，本小模型不复用它的逐层重叠公式。

**定义**：请求 `r` 验证深度 `d_r=0…5`，目标行 `j=0..d_r`（包括基本行）；`E[r,j]` 是这行用到的 `(层,专家块)`，`H` 为批开始已驻留集合，`w_e` 为该块压缩字节。常见错误是只给接受的行计盘费；应把**验证过的所有行**计入相同层次的并集，再扣已驻留：

```
U(d)   = ⋃_r ⋃_{j=0..d_r} E[r,j]
D(d)   = amp × ∑_{e∈U(d)\H} w_e + E_other(d)
Y(d)   = R + ∑_r ∑_{j=1..d_r} S[r,j]
T(d)   = key_path(D(d), β, qd, 层依赖, 算力, 拷贝, KV) + 草拟 + 调度
```

`E_other` 包含已实际发出的错预取、PLE 小读与重复物理读；需求更细时按层求并集，用页对齐后物理范围、实际队列/重叠校曲线。相同行数可能有完全不同的盘时；同一新增块可以被多个位置或请求共享，不能用固定每行字节代替。`Y` 假设本轮未遇停止条件；短尾必须按剩余额度封顶。以 `T0=T(0)` 为例，单流通过批内多出 `∑S` 才能容许 `ΔT<T0·∑S`；纯串行盘时近似下，附加物理字节需低于 `β·(T0·∑S−非盘附加时间)`。反过来，基准 1.353 GB 已占 0.475 s，声称 3 tok/s 就至少需要每轮平均提交约 1.424 token 才能支付这段盘时，新增盘时和计算会继续提高门槛。

**可部署的规则**：用已提交前缀、历史路由/命中、队列压测得出的保守 β 和滞后校准器预测 `D,T,S`，预测输入不得依赖本轮待决定是否验证的随机草稿实现。小批枚举所有深度组合，找 `Ŷ/T̂` 最大、`T̂≤轮时预算` 且有保守收益（试验为超过普通解码 2%）的组合；超预算或收益不足取 0。若普通轮也超限，深度 0 只是最保守退路，需减并发/限流，不能声称达标。大批可按并集的增量位图做有界 beam，并与固定深度、最短轮、逐流底线比较；不要用首个边际变负就终止，昂贵首位可能解锁便宜尾部。加逐流最小速率、最大无收益轮数或队列年龄门槛，避免总吞吐长期饿死高成本请求。

**因果边界**：调度时一般还拿不到本轮目标的真 MoE 路由；真实门控要随逐层前向才揭示。可用旧轮前缀条件统计、路由预测器的校准上界和设备可用吞吐下界，运行时只按真实 Top-6 读取并记错预取。随机保真模式不能看本轮随机草稿 token、它的预测专家集合，或它泄露到后位置信度的信号，然后追溯更改前面是否验证；要么在采草稿前锁定计划，要么证明逐位决策非前视且同步多流不泄露该 token。只保证一个滞后的总预算，不能任意用当前真路由做全局重排。两词精确反例（脚本穷举）：若 `p=q=均匀(A,B)`，仅在看到草稿为 A 时验（必接受），否则从目标另抽，输出 A 变成 `1/2+1/2×1/2=3/4`。保真场景宜先用滞后估计决定深度，随后上报实际代价供下一轮学习。贪婪目标下成本可估得更细，也仍须按同一目标 argmax 和 KV 提交规则验证。

## 5. 小型合成验证

运行目录 `agents/wave-04/dspark/`，命令 `python -IB ssd_union.py` 生成 [`synthetic.json`](synthetic.json)，`python -IB ssd_union.py --check` 只读重算并逐字节核对。脚本 [`ssd_union.py`](ssd_union.py) 仅 Python 标准库。用每层六键、每层交替 1/2 个已热键得到 25%；同层等字节化，每个冷键约 7.502 MB。用嵌套替换或互不重合的冷键替换构造可复查的验证并集。同一轮内冷键只读一次、热集静态、批内全部发出的行均计费。取 `D/β+0.196+0.070(R−1)+0.028∑d` 秒为目标时间，基准常数使短时单流普通步接近项目报告约 0.671 s，其余系数是敏感性假设；任一正深度再付 `0.050 s` 批草稿，动态策略另付 `0.002 s`，轮上限 1.35 s。未另模拟 PLE/KV/排队、缓存污染或尾部延迟。30,000 次/情形的固定种子前缀抽样只验证 `1+∑S` 的解析计算；使用相同抽样比较策略，未用它来拟合权重或测试真实 logits。JSON 保存每流速率、预测/合成真值、盘字节、轮时、实际抽样均值及 oracle 上参照。

| 合成情形 | 2.85 GB/s 下结果（提交 tok/s） | 观察 |
|---|---|---|
| 高复用 `local_overlap` | 深度 3：**3.720**；普通 1.491，固定 5 为 3.334；固定 3 为 3.728 | 选 3，新增 40 冷键，轮时 0.912 s；已知最优固定值少付了调度开销。2.28 GB/s 下选 3，3.210。 |
| 独立冷尾 `disjoint_low` | 选 0：1.486；普通 1.491、固定 1 为 1.409 | 高代价、低接受时退回普通；持续档同样退回。 |
| 第一位先付 `nonunimodal` | 固定 1 为 1.409，低于普通 1.491；扫全后选 5，**3.067** | 后四位复用同一新集合；2.28 GB/s 下所有正深度超轮上限，选 0。相同请求因盘速变化换深度。 |
| 双流同验证行数 `confidence_trap_batch` | `d=(0,4)` **3.988**；同为六行的置信排序 `d=(3,1)` 为 2.551；全 0 为 2.700 | 分别读 1.654/4.961 GB、耗 1.010/2.171 s。全 0 时每流约 1.350；按并集后约 **0.990 / 2.998**，批总吞吐升 47.7%，第一流跌 26.7%。置信排序为固定行数反例，不是对官方生产实现的 SM100 比较。 |
| 接受率漂移 `confidence_shift` | 高估仍选 3，真值 **1.339**，低于普通 1.491 | 调用 `true=[.14,.45,.30,.25,.20]` 代替预测；应监控分层校准、连续误判/接受短尾后降级。 |
| 路由漂移 `union_shift` | 预测选 5，4.549 / 0.863 s；真值 **1.320 / 2.973 s**，超轮上限 | 预测无新增冷键，真值 980 个缺失键，7.367 GB；真值最优策略选 1（1.637）。运行时需用保守预算、探测与回退，而非据合成名义收益默认开启。 |

下一步以 1214 同版目标、草稿及同一量化路径完整回归，记录 `(层,专家,文件范围,命中来源,发读时间)`、条件接受与拒绝位置、草稿和验证各自成本；训练域与评估域分开。先用离线重放校准按深度/批大小的增量并集分位数，再在相同提示与输出预算下测深度 0/1/3/5 和自适应两套目标（单流交互、批吞吐）。有匹配模型和状态能力之前，本表只给规则及反例。
