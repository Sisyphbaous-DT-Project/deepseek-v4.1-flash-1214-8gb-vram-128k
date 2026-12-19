# DFlash2 × Prompt/Suffix Lookup：旧版状态机、失败取证与 SSD 联合调度

**结论。** 旧单流有两条不同的 Lookup 接管路径：普通路径要求确定性神经草稿的首词同意，并且旧收益表胜出；长匹配路径先延后草稿，收益表胜出才真正跳过神经头，仍须更新草稿上下文。二者都由目标核按首拒边界提交。建议保留已提交历史的廉价 Lookup、跳过草稿头的能力以及首拒提交语义，用 wave-05 的分段验证和冷专家并集成本替换「长度/置信≈收益」决策；随机采样另以精确条件律为门。六类等权合成轮同口径比较：旧规则代理关闭/开启长匹配跳过分别 **1.857/1.742 tok/s**，wave-05 单源 **2.971 tok/s**，双源加分段 **3.302 tok/s**；相对 wave-05，盘读 **0.554→0.492 GB/输出**、轮 P95 **1.195→1.186 s**。详见 §4；这是条件化数学结果。

## 1. 版本和证据界线

- **H（历史源码锚）**：[saatvik-viniak/Strata `18d4670a1a0bd08a683dfff98c446feaa86dc739`](https://github.com/saatvik-viniak/Strata/tree/18d4670a1a0bd08a683dfff98c446feaa86dc739)。Qwen 参考树 HEAD `188a91033d5aaee3b13879f412c2ca41c4e1a707` 的 `NOTICE.md:3–7` 与 `results/bench-dflash2-lookup/README.md:10–16` 指向此基线，另有 Qwen 本地补丁；同目录 `results.json:31` 的 `strata_commit` 为空。日志可绑定公开配方、版本和行为，无法绑定每个二进制的完整源码树和全部编译开关。
- **F（指定 fork）**：[Sisyphbaous-DT-Project/Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`](https://github.com/Sisyphbaous-DT-Project/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0)。`gh api` 返回公开 fork、树 `f54332af74f98ee1dd91d3c7f83d34c561a30430`；该提交本身只改 `tools/test_release_manifest.py`，下文读的是它固定**树**的调度代码。F 上额外能力不能反推 H 历史运行。
- **P / L（本地补丁 / 日志）**：以下 `Q:` 均相对 `references/qwen4/`。先对照 `agents/wave-03/qwen-patch/Qwen4补丁迁移评估.md`、`agents/wave-03/qwen-logs/附录-Qwen日志复算.md`，再查原始行。新方案以 [wave-05/spec](../../wave-05/spec/report.md) 及其 `sim.py/results.json` 为锚。远端只从 GitHub 的 commit/tree/文本源码 API 读取；未请求权重，未启动任何引擎或部署。

## 2. 源码可证的旧状态机

### 2.1 历史 Qwen 单流 serve（H + P）

令 `T` 是**物理目标行数**，含 anchor，候选数 `d=T−1`。`m` 是以前出现过的后缀匹配长度，`K` 是可续写候选长度，两者独立；例如 `S_look=8`，最多 7 个候选，仍可满足 `m≥8`。路径如下：

| 状态 | 转移与真实条件 |
|---|---|
| **请求准备 → 首窗** | 解析该请求实际 drafter，不能把「MTP 已加载作 fallback」当成「MTP 产生了本窗候选」。从请求 ID 重建 Lookup 历史；DFlash2 `begin_request` 依据 prompt、resume、重读起点找 lineage。首窗通常 `T=1`，或合并 prompt 尾行；普通 Lookup 不参与这一首窗，合并行不计草稿。对照 [H `generate.cpp:20346,21837–21843,22837–22886`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L22837-L22886)。 |
| **已提交历史 → Lookup 探测** | Prompt Lookup 和生成 suffix 在此共用一个 ID 历史；请求开头写 prompt，之后只加实际发出的目标输出（含成为下窗 anchor 的尾词），不索引拒绝候选。H 的 3-gram 开放寻址、有限近期位置，逐 ID 向后核实，最长优先，同长取最近。排除当前末端，可从旧出现后的续串复制到当前末端，因此允许已有历史内的周期重叠。历史/续串太短、桶内没有合格旧位置、匹配小于 `max(3,min_match)`、可用长度为零，或表满导致未登记，均可无候选。`--suffix-draft 0` 关普通替换，显式 `--lookup-chain` 仍可启用链路。源码：[H `suffix_drafter.cpp:18–95`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/spec/suffix_drafter.cpp#L18-L95)。 |
| **DFlash2 草拟 → 普通替换** | `draft_on` 的活跃 DFlash2 用已提交目标 tap 行加最新 anchor，产出 ID 与 `dprob`；`--draft-conf` 以候选概率乘积首次跌破阈值为截点，在 `choose_window` 中覆盖逐词 `--spec-min-p` 给出的长度。MTP `chain_rows` 的 cost rule 不作用于 DFlash2。普通 DFlash2 路径仅在 `K>0` 且 Lookup 首候选与神经首候选同意时调用 `policy.choose`；没启神经草稿则无首词限制。选 Lookup 时替换整段；已做的 DFlash2 开销沉没。低置信导致 `T=1` 时，源码的首词相等检查仍看已生成的 `drafts[0]`，不等价于没 drafter。源码：[H `window_rule.hpp:29–70`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/include/strata/spec/window_rule.hpp#L29-L70)、[H `generate.cpp:22873–22928`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L22873-L22928)。 |
| **长匹配 → DEFER → Lookup 或补做 DFlash2** | 上一窗确认并发出输出后，活跃 DFlash2、普通 Lookup 开启、非 merged、请求仍继续、`K>0` 且 `m≥N>0` 才登记 `dfr_n=a+1,dfr_pos,dfr_anchor`；`STRATA_DF2_LOOKUP_SKIP=N` 测的是 **m**，历史 solo Metal 默认 8、其它默认 0。下一窗重探，用完整 `S_mtp` 作 `choose` 的参考（尚无当轮置信截窗）。若先选了 Lookup，不执行神经头，不做神经首词同意门；调用 `df2.context` 将上一窗的已提交 tap 推进草稿环。若没命中或收益不胜，使用保存的 tap/anchor 补做 DFlash2，再回普通决策；错误按当前源码路径报 `ERR`。**DEFER 不是直接跳过状态更新**。源码：[H `generate.cpp:22792–22860,23304–23316`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L22792-L22860)。 |
| **可选链 → 图/长度约束 → 验证** | `--lookup-chain` 显式开启、非首窗、非整段 Lookup、剩余窗口有位，才以草稿前缀构造临时查询，补其历史续串；链本身按另一个收益模型和可用图裁剪，不当成第二次独立选源，历史对照未声称开它。H `22941–22959,22971–22979`。容量、上下文、允许图形状都可截断；`--lookup-max-t 0` 关闭扩宽，普通 Lookup 仍由 `suffix_draft` 控制。图预捕获若确认显存不足则禁用该 `T`、找更小允许宽度直到 1；其它图错误走报错。见 [F `generate.cpp:17527–17544`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L17527-L17544)，H 的普通 Lookup 与链路也调用 `graph_fits`。 |
| **目标验证 → 提交 → 下轮或结束** | `window[0]=x`；目标每行给下一词 `outv[i]`，计通过前缀 `a`：依次比较 `window[i+1]` 与 `outv[i]`，首拒后不接受更深行。`ver.commit(a+1)` 提交 anchor 加 `a` 个通过候选的**输入行**；发 `outv[0..a]`，末项为纠正或 bonus，下轮才进入目标缓存。EOS、输出 cap、hold/STOP 可缩实际发出/提交；不要用物理已算行当成已发。`df2.note_rows` 记已提交输入；默认请求末尾仍 `context`，否则末窗没有后继草稿调用，会留下 `a+1` 个 tap 空洞。源码：[H `generate.cpp:23153–23316`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L23153-L23316)。 |

旧 `DraftPolicy` 的 Lookup 估计是 `E_L(d)=1+q+…+q^d`，`q=(ok+4q₀)/(ok+bad+4)`，`m` 桶边界 `6/12/24`，先验 `.75/.88/.93/.96`；每轮已接受数累到 `ok`，首拒最多给 `bad` 增 1，旧量衰减 `.97`。以每宽度轮时估计 `C(T)` 以及神经轮已发 token 的 EMA 作比较，默认 margin 3%；缺省神经收益 `1+.7d`。图探测、补行量时、未测/过期窗可把选择拉离稳态点，因此历史计数不等价于只跑规则公式。`--draft-conf` 用草稿分数乘积，Lookup 用位置同质的 `q`；两者都没直接计冷专家并集，也不会把高/低重用域的存活与字节相关性入账。源码：[H `draft_policy.cpp:17–34,486–506,572–615,668–687`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/spec/draft_policy.cpp#L572-L615)。

### 2.2 固定 fork 的新增条件与分支差异

- **索引和变换。** F `generate.cpp:4707,4780,17423–17425,23210–23218`：主程序默认先设 released 索引，合资格 `g_nv8211_main` 或 `STRATA_SUFFIX_V2` 可启 v2。F [suffix 实现 `724–748,832–1008`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/spec/suffix_drafter.cpp#L832-L1008)：released 四位置，v2 八位置、6-gram、顺序游标；可选多历史一致续写和数字递推。绑定 codec、有 prompt 边界、有 JSON/diff cue、未被静默且候选条件满足时，才走懒建的变换后 prompt 索引（ShadowSam）；raw 长度满且 `m≥12` 快速返回，raw 在同匹配长度时优先，数字提议不短于 raw 时优先。`observe` 只调 shadow 反馈；连续窗口首拒会静默，`propose_after` 回退临时历史及游标。源码边界：F `24177–24268,24345–24351` 的 defer 判定、次轮选择、选中后填缓冲可调用多次 `propose`，最后一次未用返回长度重算 `dfr_T`；F `404–409,969–975` 的 shadow 静默探测带 tick。若两次探测改变来源/长度，不能假设 buffer 和先前报价是同一候选快照；这是一处静态约束，未在日志确认触发。融合应缓存一次不可变候选包并按其实际长度取界。
- **F solo defer。** 除全局 `m` 门外，新增 `STRATA_DF2_SHADOW_SKIP`，默认 8；正值限 JSON/diff、负值仅 JSON、0 关；全局门仍可先满足。F 某些单 stage 路径把 tap 暂存，按位置切 2048 环边，累计门 2000，回到 DFlash2 前 `catch_up`；其它路径即时 `context`。缺 tap、复用窗口重写前未同步、世代/行不符或 catch-up 失败时不能把旧候选继续拿来验证。源码：[F `window_rule.hpp:40–85`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/spec/window_rule.hpp#L40-L85)、[F `generate.cpp:24165–24275`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L24165-L24275)。
- **F batch 不是 solo 政策。** batch DFlash2 且 `STRATA_BATCH_SUFFIX` 未关才开 per-slot 索引。`sfx_m≥3`,`sfx_n≥2` 且（比 DFlash2 想要的候选多，或草稿未就绪且 `sfx_n≥3`，或达到 skip 门）即可选 Lookup，随后受每 slot 余行和 snap 形状限制；无 solo 的首词同意与 `policy.choose`。该分支的 `STRATA_DF2_LOOKUP_SKIP` 缺省 6，比较的是**提议数**，并另需 `m≥3`；`K` 被 `kVerifyMaxT−1` 上限夹住，故 8 行编译中试写 `skip=8` 时预探永远不能达到 8。见 [F `generate.cpp:17834–17852,18301–18316,18599–18611`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L18599-L18611)。本报告性能比较仅为 solo。
- **宽度和资源故障。** F 默认扩宽到 12 的条件为窄窗口编译、非 Metal、单卡、serve、未分层、非 batch、非显式 DFlash2、非 lookup-chain、suffix 开且 `spec≥2`；显式 lookup cap 可扩宽，GDN split/loop adapter 等还会撤默认或夹紧。见 [F `lookup_default.hpp:9–27`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/lookup_default.hpp#L9-L27)、[F `generate.cpp:5477–5544`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L5477-L5544)。H 原始 `ver.run` 错误直接退出；本地 `qwen4-serve-stability.patch:94–146` 和 [F `generate.cpp:24577–24604`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L24577-L24604) 有执行期逐行缩窗（只在 `req_df2 && T>1 && !first_window && !merged && !gated_proposal`、非专家池失败、且错误为 `out of memory` 时）。补丁 batch 降到不能再删草稿行为止（`S>A`，每活跃 slot 至少一行），并恢复调度游标。预捕获禁用形状与执行失败后的事务回退是两个动作；后者迁移前要证明失败未污染目标状态与采样序号。
- **草稿与目标状态分立。** 本地 #7797 适配校验 geometry、词表/mask、selector、tap、尺寸等；不匹配可拒绝绑定/启动，不能从缺失权重推断能力。历史 `begin_request` 按 lineage 查 log，用投影后的量化码和尺度重建可用 K/V；`note_rows` 遇 gap 截止，不把长度相同当 token 相同。环标签 `(epoch, position)` 与 K/V 字节是两道门；缺 log 可以合法冷启动，错把不连续 tap 当热恢复则有误。Q: `patches/strata-qwen4-dflash2-pr-7797.patch:213–355,518–627`；`qwen4-512k-optimization.patch:30–87,131–158,277–377` 补 Qwen `q4_lite` 的 causal block、上下文窗/tag 与重建细节。历史服务的请求匹配、目标状态和草稿侧 tap 语义均要校验，尤其回退、取消、媒体及跨请求恢复。

## 3. 失败日志：区分拒稿、数值不等价、资源错误和口径混淆

| 类型 | 历史证据 | 结论边界 |
|---|---|---|
| 首拒 / 低接受 | Q: `results/engine-logs/dflash2-lookup.log:141–155`：续聊 9,811-token 请求的唯一 suffix 窗 **0/2**，后两次各 **2/7**；`:157–158` 的 32K 短生成另有总体 5/6。 | **0/2** 只说明两词窗口首词就拒；尾词未到可判位置。不能把所有未通过候选都当独立失败，也不能据此断定接受前已跳 DFlash2。 |
| 速度反例 | Q: `results/bench-{no-drafter,dflash2,dflash2-lookup}/results.json` 与 wave-03 复算：短聊中位 45.98→48.25→60.06 tok/s；仅 DFlash2→加 Lookup 时，4K 45.07→50.93、16K **70.34→66.85**、32K **58.68→55.29**，三档只输出 24。另 Q: `results/optimization-512k/decode-controlled.log:37–46`、`bench/decode-ab.json:29–37`：另加 `skip=8` 后短聊/代码/复制 **58.0/75.1/99.4**，夹跑参考均值 **61.9/79.2/101.0**。 | 独立启动、少样本、短聊/代码哈希波动；复制同哈希且通过 2/2 断言。`skip=8` 不是关闭 vs 开启 Lookup 的对照。不能还原跳过次数、路由原因或纯草稿头节省。 |
| 环恢复跨内核不等字节 | Q: `results/optimization-512k/gpu-dflash-ring-{stock,default-detail}.log:2–24`：rewind/parked/branch 分别 578/2039/2042 个错误槽，**wrong tag=0**；最大 K/V 差 `7.6293945e−06`、相对 RMS 约 `9e−8`。`gpu-dflash-ring-same-kernel.log:2–21` 对应三项 0 错；stash 预算 0 时缺 2042 行、`cold=1`。 | 正确 tag 不能作 K/V 同值证明；小数值误差也不能证明输出等价。逐位失败与有意 cold 路径分开。 |
| 启动/接口失败 | Q: `results/q4-512k/q4-int8-official-official-0.1.75.1.log:10`：官方入口报 DFlash2 所需 pack、`spec≥2` 和词表参数；`q4-int8-screen-compact-kv-reuse.log:16` 报 `prefill-head-alias` 前置开关冲突。 | 配置兼容性；没有可比较的生成速度。源码的完整功能门还包括编译和 tensor/tap/tokenizer 配对。 |
| 验证分配 / 窗口故障 | Q: `results/q4-512k/q4-int8-baseline-{fill,retry}-local-strata.log:74`、`q4-int8-decode-residency-hot-pinned.log:58` 报 `mapped staging allocation failed [pinned-memory-exhausted]`。F 的 `lookup_default.hpp:1–4` 和 `generate.cpp:5493–5522` 记录过 Metal/GDN 默认宽度不兼容与修正。 | 本地 pinned 错误是页锁定宿主内存不足，不是已观测的 DFlash2 执行期缩窗；指定本地日志未找到 `not enough VRAM left for a … verify window` 事件。Metal/GDN 是 F 源码记述，未在这批本地日志复验。 |
| 上下文/资源先于草稿 | Q: `results/context-sweep/int8-512-profile.jsonl:5` 有 HTTP 400、无正文可辨拒绝点；`results/context-sweep/q4kv-1m-grow-512.jsonl:1` 明示 KV 无显存可增长；1M K8V4 near-limit JSONL 空。 | 这些请求失败/无结果不能改记为 0 tok/s，不能据以推出 Lookup/DFlash2 策略无效。 |

峰值归因核对：Q: `results/q4-512k-full-arena/engine-512k-peak.log:72–93` 开了 Lookup 8，代码与编辑确实有 suffix **33/40、164/183**；规律序列 **146.4 tok/s、424/433 总草稿**的请求末没有 suffix 行。满档 `engine-512k-6tiers.log:107–112` 是 **50.99 tok/s、511/650**、suffix **11/18**。H 的总窗口计数已含 suffix，不能相加。整体命中与峰值不构成 Lookup 消融。

**不可复原。** 公开历史缺逐轮候选 ID、分数、首词一致/DEFER 结果和局部策略 EMA/采样器状态；也缺真实路由、对齐 I/O 事件、取消后是否排空、每宽度显存水位与所有代码/配置哈希。不能从总计倒推「第几窗选了谁」、失败原因分布或 DFlash2 与 Lookup 的各自速度贡献，不能从贪心历史证明非零温度的目标分布或同 seed 路径。F 比 H 多的索引、shadow、batch 条件只按源码列出。

## 4. 同口径数学比较

### 4.1 固定任务、物理成本和信息集

从 wave-05 原脚本复用 40 层×top-6、60 常驻、每行 20 CPU 完整调用、两个隐域及精确分段读账。每冷块 `1.80044×1.002/240 GB`，SSD `2.85 GB/s`；轮固定 `.196 s`，DFlash2 每次满块草拟 `.050 s`，每额外目标行 `.028 s`、第二组 `.018 s`，CPU 每唯一键/组 `.20 ms` 加每行/专家 `1.30 ms`；废行正数时回滚 `.012+.009×废行数 s`。所有选择 Lookup 的臂付 `.002 s` 查询和 `.006 s` 草稿环维护；旧联合在 miss/拒选也付查询，提前做 DFlash2 后换 Lookup 时两项草稿成本都计。融合只对公开类别允许启用 Lookup，选纯 DFlash2 的类别可提前关 Lookup；本模型公开类别确定提议上限与匹配属性，未知请求类别下须先付探测再决策。对称域信号正确率 `.87`，在正深度检查点前缀已通过后可花 `.008 s` 读取，独立于尚未裁决的候选和采样 RNG。没有给策略当前轮隐域或未来首拒，多臂共享相同端点 cap `d≤5`（含 anchor 共 6 行）、回滚和驻留假设。历史 `lookup-max-t=8` 不作为独占更大试验预算。

六个等权**合成轮模板**（不是六条真实文本 trace）：开放/无命中、热复制、混合代码编辑、长误匹配、检索首词分歧、冷复制。后五类 `m/K` 为 `30/5, 13/4, 28/5, 17/5, 28/5`。DFlash2 的两域到达条件率沿 wave-05：`(.88,.93,.91,.86,.76)` 与 `(.88,.46,.32,.25,.20)`，廉价先验 `.48`。Lookup 首词同意时保持相同首位通过事件 `.88`；分歧时两者首位通过互斥，Lookup 首位 `.10`（另 `.02` 均不命中）。热/冷复制共享完全相同的 Lookup 条件率；二者只换目标路由模板。两域的冷专家并集随 `d=0..5` 分别为 `[180,200,210,210,220,220]`、`[180,200,360,520,680,840]`；两源只在兼容前缀上共享相同模板行。长误匹配使用昂贵模板、尾位存活陡降。全部条件率和 mapping 在 [results.json](results.json) 的 `tasks` 与 `source_routes`；验收不依赖真实目标采样。

物理组 `G`：独立计 SSD 冷块 `D_G=Σ_{e∈∪_{j∈G}E_j\H_G}w_e`（键含层、专家；生产应按对齐区间、重复读、错误预取和额外 PLE 算）；CPU 按组唯一 expert 的启动与**每行完整调用**分账。跨组默认只在本轮保留已读块；敏感性去掉保留。首拒之后已发 I/O、算力和回滚不退款。`J` 枚举第一拒之前通过数，其概率由前缀生存 `S_j=∏_{i≤j}P(pass_i|A_{i−1},域,来源)` 得 `P(J=j)=S_j−S_{j+1}`，并与域信号联合加权，不能用 `E[S]×E[D]` 替代。第二段 `[k+1,l]` 仅 `J>k` 时发，已有行 `k` 的 logits 可先判候选 `k+1`；奖励是 `1+min(J,最后已发行)`。按 `Σ P·Y / Σ P·T` 算吞吐，按 `Σ P·GB / Σ P·Y` 算 GB/输出，P95 用完整混合分布。无 EOS、跨轮驻留变化、重叠或真实 PLE 流量；不推断 TTFT。各公开类别按自身期望比率选策略，组合率是报告口径，不是多类别共享预算的全局最优。

**对照臂。** 旧代理保留源码的置信深度、首词门、延后 skip、`q` 桶、宽度的缺省成本比形状和 3% margin；固定图均可用，不重演不可复原的 EMA、触发式探测及 online stale/padding。另以相同合成 DFlash2 各宽度的期望成本/产出作预热表，保留旧 `q` 桶；本任务集 `skip=8` 下作出相同选择。wave-05 臂拿同样 DFlash2 候选、扫描固定/两段/可观测方案；双源单段和融合扫描同一个 D 或 L 候选，区别仅是否可用两段和短路。每轮至多选一条候选路径，未把两条路径的草稿 token 数相加。D-only 复现 wave-05 的固定 **2.186002**、未短路 **2.265316**、盲短路 **2.607178**、信号短路 **2.971119 tok/s**；对应提交、时间、盘读、P95、CPU 完整调用也逐项核对。

### 4.2 等权混合结果与决定性反例

| 策略 | tok/轮 | s/轮 | tok/s | GB/输出 | 轮 P95 s | CPU 完整调用/轮 |
|---|---:|---:|---:|---:|---:|---:|
| 目标单行 | 1.000 | .701 | 1.427 | 1.353 | .701 | 20.00 |
| 旧代理，先做 DFlash2（无 skip） | 3.602 | 1.940 | 1.857 | 1.109 | 2.820 | 106.67 |
| 旧代理，`skip=8`（两种宽度估价） | 3.234 | 1.856 | 1.742 | 1.203 | 2.767 | 103.33 |
| DFlash2 最佳固定 | 1.880 | .860 | 2.186 | .800 | .878 | 40.00 |
| wave-05 DFlash2 + 分段 | 3.042 | 1.024 | 2.971 | .554 | 1.195 | 69.53 |
| 双源、最佳单段 | 2.433 | .878 | 2.771 | .628 | 1.084 | 53.33 |
| **双源 + 分段（融合）** | **3.401** | **1.030** | **3.302** | **.492** | **1.186** | **75.94** |

- **同接受率反例。** 热复制的固定 Lookup 5 为 **4.750 tok/s，.318 GB/输出**；冷复制仍固定 Lookup 5 时仅 **1.904，1.215 GB/输出**。满宽冷并集从 220 跳到 840 块，增加约 **4.66 GB/组**，接受质量相同。融合在热复制用 `L: 0→5`（行 0 已能判首词，拒则不发第二段），达 **4.896/.311**；冷复制切回 DFlash2 `1→(5,1)`，达 **2.971/.554**。
- **同意首词不保证后续存活。** 长误匹配被旧 `skip=8` 采纳，**0.744 tok/s、3.067 GB/输出**；首词分歧的检索从无 skip 的 **1.726** 降至 **0.738 tok/s**，因为 defer 接管不要求已知首词相符。旧 skip 把神经头调用从 1.000 降至 .167 次/轮，仍比无 skip 慢；少草拟不能退回已付的验证并集。
- **代价敏感性（wave-05 / 融合，重选计划）。** 无跨组保留 **2.581/2.921 tok/s**（GB/输出 `.699/.602`、P95 `1.644/1.635 s`）；SSD 降至 2.28 GB/s **2.596/2.890**；CPU 完整调用成本×3 **2.525/2.771**；信号准确率 .5 **2.607/2.936**（融合 P95 升到 **1.810 s**）。默认逐类软约束 `P95≤1.2 s` 下仍选相同 wave-05/融合方案；旧固定策略原样展示且有任务超该约束。P95 不是逐轮硬上界。融合默认比 wave-05 多 **6.41 次** CPU 完整调用/轮，收益来自提交量和盘读/输出，硬 CPU 预算应单列而非由平均吞吐代理。

复算（研究根目录）：`python -IB agents/wave-07/legacy-draft/sim.py --check`。使用 Python 标准库，只读 wave-05 数学例程，概率见证用有理数，成本/分位用双精度有限枚举；`--check` 逐字节比较结果，去掉 `--check` 只重写同目录 `results.json`。夹具没有模型、设备或网络输入。

## 5. 融合：候选来源、物理并集与正确采样分别决策

1. **先锁目标语义与事务。** 把 `(已提交 token/位置、目标状态世代、请求级采样状态、停止条件)` 当权威。Lookup 只读这份历史，候选包不可变，记录来源、`m/K`、位置、tokenizer/模式和 parent epoch；DFlash2 环只记录已提交 tap，可延后更新但不能跳过重建合同。承认首拒之后任何已发物理工作是沉没成本；状态的拒绝尾必须隔离或完整回滚（KV、SWA、压缩器累加、索引/Engram、采样、grammar/stop）。锚点停留与末词「已经发出但尚未前向」分别标记。批量目标要与普通单行路径有相同后处理目标律 `p_h`；同量化不保证换核、改变归约、swap 时序或宽度后仍等价。已有环数学见证只回滚长度使下一词 `P(A)` 从 `11/64` 变成 `5/8`。
2. **联合选源/深度，先判再付尾组。** 在合法可见信息 `F₀` 上比较目标单行、Lookup、DFlash2 的 `E[Y−λT]`，扫描可用宽度，不因第一个扩展亏损而停止扫描；另限冷字节、scratch、CPU 和 P95。Lookup 的匹配长度/一致性及 DFlash2 的置信可作特征，成本用条件存活和**冷增量并集**联合估计，算上可能重新读、草拟沉没、维持环、组开销和失败排空。正深度检查点须先用已知目标 logits 判下一候选；仅活着再发第二组。若某个 DFlash2 前缀已通过，可在这个**新**边界重新查询 Lookup，必要时按其条件律换源；把提前按未验 DFlash2 生成的 Lookup 后缀视为候选相关信号，不能反过来决定前缀是否采用。这个跨源续接是下一层级的理论候选，§4 数值只验同源两段加轮首选源。
3. **确定性候选与概率候选分开。** 旧 H/F 把 DFlash2 selector ID 与 Lookup 当点质量；`dprob` 是选宽分数。`mtp_q_applies` 仅把 q 绑定给非首窗、非 Lookup、实际由随机 MTP 产生的前缀；后接 Lookup 仍按目标样本匹配。随机 MTP 的来源策略按已提交历史/源快照，不用 MTP 抽到的首词决定是否选 Lookup；F `23220–23224` 也说明为什么成本更新不能读取将重用 RNG 的未提交尾。确定性 `x` 可以用点质量 `δ_x` 或先抽独立目标样本、相等则走已算分支；二者保留质量 `p_h(x)`。对随机 `X~q_h`，标准接受 `min(1,p_h(X)/q_h(X))`、拒绝采正残差；源/深度决定只能用仍满足 `X|F∼q_h` 的信息。任何实际候选诱发的未来路由、速度或超时，都不能直接决定丢弃已抽候选再按原 q 验或另抽目标。
4. **抽后成本门必须有修正和失败语义。** 若同一历史下能算完整 `g(x)=P(门开|x,F)`，可用 `q_G=qg/Σqg` 的条件门，或令 `a=min(p,qg)` 并把关门和拒绝统一采 `p−a` 的统一残差。只会看到实际路径时，用目标样本匹配（按逻辑位置固定目标 RNG；失败复用同一次样本），不得拿实际路由当作全词表反事实 `g`。见证 `p=q=Unif(A,B)` 只让 `X=A` 开门：朴素法 **`P(A)=3/4`**；条件门、统一残差、目标匹配都为 **`1/2`**，分别保留 **`1/4,1/2,1/4`**，六步二元目标的总变差均 0，朴素法约 .2153。宽不足应在抽样前按只看合法信息的资源门降级；已发后若 OOM，只在能恢复到精确状态且保留已定目标样本/正确残差的边界重试。对任意 OOM 或取消直接重新抽不能从旧版的字符串错误分支继承正确性证明。

**优先结论。** 以 Lookup 来源和匹配桶记录按到达位置的首拒，分账专家并集、实际重复读、验证图和环成本。能提前判首拒时默认先判；有明确条件存活、重叠价值和资源预算才提前发后缀。套用旧经验较稳的是「Lookup 能省草稿头」与保留草稿环热状态；长匹配固定接管、把 q/目标样本混用、用平均接受率替代并集成本均不成立。
