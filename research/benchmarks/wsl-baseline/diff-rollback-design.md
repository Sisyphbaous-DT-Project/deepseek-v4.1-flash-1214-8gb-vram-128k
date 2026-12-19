# DSV4.1 投机解码：partial 块差量回滚设计

**结论：优先做有条件的原地提交。** 在单序列、单微批的 V4.1 + DSpark 验证块里，如果已接受位置的原始滑窗还完整、拒绝行没有覆盖下一步需要的压缩器环槽，可删除目标与草稿的拒绝后缀，保留原验证批算出的前缀，无需再跑目标网络。32K 旧日志的两次 partial 都满足压缩器环槽条件；实际滑窗覆盖和相对默认 `replay_batch` 的数值一致性须验收。当前构建直接调用 `llama_memory_seq_rm(cut,-1)` 会拒绝这类目标尾删；随意打开上游回滚槽也不够。

以下行号以 `/home/user/ds1214-lab/p02-spec-fast/` 的只读现场为准。源码树无 Git 元数据；`server-context.cpp` SHA256 前缀 `980c141d2a1c02cb357f`，与检查点 349 记录一致；`llama-kv-cache-dsv4.cpp` 为 `59aae77c0228efb62`，`deepseek41.cpp` 为 `7f76007912fbcc00`。

## 1. 现有流程：token、检查点和状态

令 `P` 为验证块前 `prompt.tokens.pos_next()`，`N` 为实际草稿数，`k = accepted.size()-1` 为已确认进入缓存的草稿数，`C = P+k+1` 为首个应删除的位置。验证输入行 `0..N` 是 `[slot.sampled, d0, …, d(N-1)]`，位置 `P..P+N`。行 `i` 的 logits 预测位置 `P+i+1`，用于和 `d_i` 比较。partial 时保留验证输入行 `0..k`（含上个块留下的 `sampled`），删除 `[C, P+N+1)`；`accepted.back()` 是新采样的替代 token（全接受时为 bonus，亦可能是提前停止的 EOG），**此时不进入 KV**，下次 decode 才作为输入。`k=0` 仍必须保留锚点行。证据：`engine/tools/server/server-context.cpp:702–705, 784–799, 5328–5368, 5394–5396, 5449–5462`。

| 调用点 | 现场语义与行号 |
|---|---|
| 保存 | `server-context.cpp:743–754`：草拟完、把锚点/草稿加入目标验证批之前，`FULL` 型目标保存 `spec_ckpt`。`engine/tools/server/inferssd/checkpoint.h:6–28`：取内存 `pos_min/pos_max`、保存 prompt 的 `n_tokens`，以 `PARTIAL_ONLY` 先计大小再读数据。`FULL` 在这里是“只能整序列移除”的能力分类，与序列化的 `FULL` 模式无关。`engine/common/common.cpp:1526–1567` 用两 token 实测尾删，`n_rs_seq>0` 才走 RS 分支。 |
| API 与分派 | `engine/include/llama.h:879–904` 定义 `PARTIAL_ONLY=1`（兼容名 `SWA_ONLY`），具体内容由内存实现决定。`engine/src/llama-context.cpp:9135–9148` 的 size 直接分派，get/set 同步目标；`:7881–7910` 用计数 writer、buffer writer（flush）或 reader；`:8144–8176` 只调用 `memory->state_write[_at]/state_read`，不保存 logits、tap 或采样器。`llama_memory_seq_rm` 在 `:8966–8975` 直接分派 `mem->seq_rm`。 |
| 重算入口与全接受 | `server-context.cpp:3283–3298`：先物化待保存的 slot end checkpoint、失效 prompt stage；全接受直接返回，保留目标与已注入草稿状态。这里的注释说缓存已经前进到相同的前缀；没有承诺与顺序重放逐位相同。 |
| 恢复并删尾 | `server-context.cpp:3300–3325`：用 `PARTIAL_ONLY` 恢复并核对字节数；用 `ckpt.pos_max+1` 删尾，再按 `ckpt.n_tokens` 截断 prompt，校验位置。目标 SWA 的 restore 已替换掉整个目的序列的 SWA cells（`engine/src/llama-kv-cache.cpp:7179–7229, 7256–7271`）；此后 SWA `pos_max==P-1`，`seq_rm(P,-1)` 走 DSV4 的 `p0>pos_max` 分支，清理残余 raw/base 元数据。该分支对压缩缓存也调用 `seq_rm`，但 V4.1 压缩行按地址直接存，不靠带位置的 cells 管理，且这里使用 V4 固定除数；不能把这些调用当成 V4.1 压缩 tensor 的物理擦除。 |
| 重放 | `server-context.cpp:3327–3388`：构造 `[slot.sampled] + accepted[:-1]`，位置 `P..C-1`，每个 `logits=false`。`LLAMA_SPEC_REPLAY_BATCH` 未设置/空/非 0 时一次 decode；为 0 时逐行。每次目标 decode 后都调用 `common_speculative_process` 重新注入草稿上下文。`:5384–5391` 用 `recompute_ms` 包住整个函数；`:5458–5462` 写回 `sampled`、再做一次尾删。旧 `recomputed=1/replay_rows>0` 在全接受的 `FULL` 块也会打印，因为 `spec_recomputed` 表示调用过函数，并非实际 replay（`:5384–5391, 5421–5437`）。 |

### 实际内存与可保留范围

- **本目标是 `LLM_ARCH_DEEPSEEK41 → llama_kv_cache_dsv4`。** `engine/src/llama-model.cpp:13964–13987` 直接 new DSV4，不走 `llama_memory_hybrid`。通用 hybrid 对 `PARTIAL_ONLY` 的确跳过 attention、仅存 `mem_recr`，且 `seq_rm` 先问 recurrent，再删 attention（`engine/src/llama-memory-hybrid.cpp:140–147, 233–295`）；普通 recurrent 的尾删受最后 state/可用 rollback planes 限制（`engine/src/llama-memory-recurrent.cpp:196–247`）。不能据此把本目标的 5 MiB 叫作纯 recurrent，更没有独立的 Mamba/RWKV 层可重放。
- **原始 attention latent K（供 K/V 共用）与 cell 元数据。** DSV4 raw 用 iSWA；SWA 有实际逐层 K tensor，non-SWA base 留位置与序列等元数据，对本配置无 K/V 层（`engine/src/llama-kv-cache-dsv4.cpp:658–665, 973–985, 1164–1195, 1719–1734, 1777–1825`；`engine/src/inferssd/state-dsv4.cpp:430–439`）。标称 8192/2304 是日志中的初始 base/SWA 分配，其中 base 之后还有其他容量实例。`engine/src/models/deepseek41.cpp:1176–1214` 将每行投影、RoPE 后 scatter 到其 raw slot；`engine/src/llama-kv-cache.cpp:5235–5315` 登记绝对 `pos`、seq、Engram 所需 `ext.tok`，也可能复用过窗 cells。`iSWA::seq_rm` 同时处理 base/SWA，边界读取 SWA（`engine/src/llama-kv-cache-iswa.cpp:133–138,162–169`）；底层 `seq_rm` 按 `[p0,p1)` 移除所有权并调 head（`llama-kv-cache.cpp:4441–4511`），通常不擦 tensor。需保留提交后的有效 SWA 窗和 token 元数据；若验证批已覆写某个仍需要的祖先 cell，删尾无法找回它（`llama-kv-cache.cpp:5173–5198,5296–5315`）。Engram 读目标位置之前的 token（`llama-kv-cache-dsv4.cpp:1878–1879`、`llama-kv-cache.cpp:6569–6625`）。
- **压缩/索引历史。** V4.1 只让 owner 层发布、reader 通过 alias 共享；两个压缩比来自模型，现场为 2 和 1。两个比率的压缩 K 都进 `kv_csa` 的各 owner 槽，`kv_hca` 没有 V4.1 K 层；`kv_lid` 保存索引 K，V4.1 的索引 K 由已池化 latent 投影，独立 LID compressor 的 state 没有层。证据：`llama-kv-cache-dsv4.cpp:998–1155,1992–2030`；`deepseek41.cpp:1072–1152`。压缩组在位置 `p` 满足 `(p+1)%r==0` 时完成，写 row `p/r`；query `p` 只看前 `floor((p+1)/r)` 个有效 row；未闭组使用的 dummy/padding 地址不可读（`llama-kv-cache-dsv4.cpp:248–320,380–432`；`engine/src/llama-graph.cpp:868–885`）。截断后，owner 各自 `[0,floor(C/r))` 的行应保留；尾部压缩字节可原地留下，靠未来 query 的可见界和组闭合时先覆盖再读。对导出/持久化只比较有效行，尤其混合比率按最细 `ratio_kv` 保存时会跨到粗比 owner 的无效槽（`state-dsv4.cpp:449–462`）。
- **压缩器循环状态。** 每个非重叠 owner 保存投影 `kv/score` 到 `p % state_size`，同槽取最新位置；V4.1 的 `state_size=r`。`deepseek41.cpp:1090–1119,1154–1173` 与 `llama-kv-cache-dsv4.cpp:278–292,424–432,1139–1155`。下一批用该状态拼出未闭组；恢复到提交边界必须保住会再读的环槽，没再读的槽可以保留脏字节。当前 `PARTIAL_ONLY` 存 raw SWA 的窗口（含元数据和 tensor）及 CSA/HCA/LID compressor `kv/score`（空层只占结构头）；跳过 raw base 与大块压缩/索引历史。restore 替换 raw SWA、重置 `raw_valid_begin`、恢复 compressor 并清 `rs_idx`，只有 full 才恢复压缩历史（`state-dsv4.cpp:246–323,367–369,419–515`；`llama-kv-cache-iswa.cpp:306–321`）。
- **DSpark、输出及其他缓冲。** 验证 decode 后先调用 `common_speculative_process(..., batch_view, ...)`，把包括拒绝位置的目标层输入注入草稿独立缓存（`server-context.cpp:4976–4993,5093–5101`；`engine/common/speculative.cpp:782–890`）。V4.1 DSpark 的 embedding 注入分支仅行级投影/归一化/RoPE/scatter 写 SWA K，不运行跨 token 注意力（`engine/src/models/dspark.cpp:8–43`）；草拟用的 noise state 在草拟后已删，`accept` 空实现（`speculative.cpp:903–997`）。因此可尝试从**已注入**草稿缓存同步删 `[C,∞)`，但要验证草稿独立的 SWA 覆盖和满批 vs 短批注入的数值。目标 sampler 只采到首个拒绝/终止，已按次序 accept 输出，概率也当场取了（`server-context.cpp:5316–5361`）；不倒回 RNG/惩罚链，不回采。目标 logits/taps/embedding、indexer top-k、HC 残差等是输出或图内临时数据（`llama-context.cpp:5659–5689,5806–5833,6068–6116`；`deepseek41.cpp:1686–1705,1895–1917`），保留已采结果，临时 buffer 下次覆盖，禁止把拒绝行当新输出或重新注入。专家驻留、SSD 预取、图缓存和统计偏向性能，正常留存；它们的后续耗时不应计作语义上的回滚。

## 2. 为什么可做，以及为何不能直接 `seq_rm(C)`

1. **因果等价与逐位等价分开。** 单文本序列的 raw mask 排除不同序列、未来位置和过窗位置（`llama-kv-cache.cpp:5857–5916`）；压缩行按组终点可见，Engram 仅读过去。给定相同的有效前置状态、布局与计算规则，后缀 token 的内容不应改变已接受行的数学依赖。但默认 replay 是 `k+1` 行、不请求 logits，验证是 `N+1` 行、每行请求 logits；逐行 replay 还会换调度/输入宽度。`server-context.cpp:3338–3340` 仅说明 causal prefix 相同、批内共用专家集；没有 bitwise 承诺。压缩宽度按全批最大可见量向上 pad 256，indexer 候选分支和 tile 随宽度走不同路径（`llama-kv-cache-dsv4.cpp:274–276,419–422`；`deepseek41.cpp:833–882,893–941`）；CUDA 量化 matmul 的路径也随形状选取（`engine/ggml/src/ggml-cuda/ggml-cuda.cu:3325–3396`）。SWA 缩容/restore 换槽还可能改变注意力累加顺序。不能只用 argmax 相同作为等价证据；首版对压缩宽度/候选分支跨界保守回退，保证 A/B 能定位首个差异。
2. **P02/YOCO。** 32K 命令启用了 `INFERSSD_P02_REQUEST_LAYERS=20`、`INFERSSD_P02_REQUEST_GPU=1`。`deepseek41.cpp:1525–1605,1686–1772` 的 request 裁剪只在给定 prefill 终点、0 或末行 logits 等条件下启用；`llama-context.cpp:7153` 在非 prefill 期将终点置为 `-1`。所以正常 decode 验证/重放都不裁剪验证块后 20 层的行。预填充旧 raw 可能是零占位或更早的层无有效值（`deepseek41.cpp:1176–1214,1738–1763`）；`llama-context.cpp:5659–5661` 记录 `raw_valid_begin`，原地提交须保留其水位并证明裁到 `C` 后仍有有效窗，不能仅检查 cell 存在。源层压缩历史和多层共享继续生效，不可按第 20 层简单砍掉后半层的目标 KV。首版拒绝任何碰到裁剪 prefill 段、非标准 mask 或 tap 行缺失的块。
3. **现成 API 的边界。** `llama-kv-cache-dsv4.cpp:1296–1347` 拒绝有限 `p1`；若 `0<p0<=pos_max` 且 `n_rs_seq=0` 返回 false；有 planes 的分支才 raw 尾删，并记一次性 `rs_idx`。现场 `n_rs_seq 5 -> 0`（32K `server.log:209,844`）：`llama-context.cpp:76–80` 只放行两种 Qwen；DSV4 构造默认传 0 且明确拒绝非零（`llama-kv-cache-dsv4.cpp:915–960`）。已有 `dsv4_build_comp_plan` restore/snapshot 索引和 V4.1 图连接（`llama-kv-cache-dsv4.cpp:434–498,1992–2035`；`deepseek41.cpp:95–137,1101,1154–1173`），但此构建不会生成历史槽。另有 `llama_state_seq_*_at` 可按较早的**对齐**边界保存（`llama.h:906–925`；`state-dsv4.cpp:371–418`），该分支保留的较晚 compressor 值在下组全新起算时不会被读；不支持任意边界，更不是原地截断。对齐分支可先用它做独立参考或快速样机：在 `C` 取 partial 快照，再 restore、`seq_rm(C,-1)` 清 base 尾，代价是复制 SWA 并可能改变布局；推荐原地方案绕过这份额外复制。

## 3. 推荐的最小补丁（设计，未实施）

### A. 无快照差量提交，首选

对每个活跃、非重叠的 V4.1 compressor，令 `r=ratio=state_size`、`m=C%r`、`d=(P+N+1)-C`。潜在下一次读的旧槽是 `0..m-1`；拒绝行先写 `m..r-1` 再回绕。因此 **`m==0 || d<=r-m`** 时，无需恢复此 compressor。例：`r=2, C` 为奇数且只拒绝最后一行，该行闭组并写槽 1，接受行槽 0 仍在；拒绝两行就覆盖槽 0，必须回退。`r=1` 无未闭组。此判定假设一个最新、完整且连续的 verifier ubatch，实际写入截止 `P+N`；不能推广给 overlap compressor。环槽公式已用 1,600 组纯位置枚举核对。

| 文件 / 函数插点 | 拟改动 |
|---|---|
| `engine/src/llama-kv-cache-dsv4.{h,cpp}`，紧邻 `seq_rm` (`:1296`) | 新增专用 `can_commit_verified_prefix` / `commit_verified_prefix`，复用 raw `seq_has_range` 与 `kv_raw->seq_rm(id,C,-1)`，保留 `raw_valid_begin`，不触碰压缩 tensor及 `rs_idx`。检查当前目标 `pos_max==P+N`、活跃 owner 无 overlap、各环槽满足公式、`[max(0,C-W),C-1]` 连续且有效（`W` 取 SWA 窗与 Engram 所需历史的较大者），并核对验证输入覆盖；保守验证新增 SWA K 行真实存在。通过目标 raw 尾删后，断言 `pos_max==C-1`。不改通用 `seq_rm` 的探测行为，避免被分类成 `PART`/`RS` 后失去旧 checkpoint。 |
| `engine/src/llama-context.{h,cpp}` / `engine/src/llama-ext.h` | 增加内部入口（不扩公共 `llama.h` ABI）：只认 `DEEPSEEK41`、单 seq、causal 文本、标准 SWA、单 verifier ubatch、无 refit/取消/并行写/移动，核对最后一次成功图的验证位置、行数与代次并同步。按原始 `batch_view` 与实际 ubatch 都必须匹配 `P..P+N`，保护多微批、上下文迁移及其它 decode 覆盖的情况；可从 `llama_context::decode` 的实际 microbatch 循环记录一次性 ticket。预检不得改 KV，新 decode、重置或加载使 ticket 失效。 |
| `engine/common/speculative.{h,cpp}`，V4.1 DSpark 的 `process` 后 | 给单一 `draft-dspark` 实现增加对最近完整注入的 ticket 与 `can_trim_verified_features` / `trim_verified_features`；核对草稿上下文在注入后 `pos_max==P+N`，要求当块 taps 足量、草稿所需滑窗连续且仍在。用独立 draft memory 删除 `[C,∞)` 并确认 `pos_max==C-1`，无需二次注入。其它 speculation 实现或组合先回退。保留当前 `process` 顺序及 `accept(k)`；草稿短批注入仅作为数值对照。 |
| `engine/tools/server/server-context.cpp`，`recompute_speculative_prefix()` `:3299` 附近及调用点 `:5384–5394,5451–5462` | 读取 `LLAMA_SPEC_DIFF_ROLLBACK=0\|1`（默认 0，仅实验）。继续保存原块前 checkpoint。全接受先走旧分支；partial 且 `LLAMA_SPEC_REPLAY_BATCH` 为 batched 时，校验 `P,C`、`spec_ckpt.n_tokens`、prompt 已暂存的 token 以及两端预检；成功提交后只做 `prompt.tokens.keep_first(ckpt.n_tokens+k+1)`，沿用 `sampled=accepted.back()`、输出和 accept 路径。用显式结果 `full/delta/replay/error`，记录真实 `target_replay_rows`、`draft_reinject_rows`、`trim_ms`、fallback 原因；成功 delta 不再走通用二次尾删。断言/返回结果别沿用既有不检查 `seq_rm` 的 `:5461`。 |

核心控制流：

```text
materialize_pending(); invalidate_prompt_stage();
if full: return legacy_full_fast_path
if opted_in && replay_is_batched && exact_prefix_positions && preflight_target_and_draft(P,C,end):
    if commit_target_and_draft(C):
        prompt.keep_first(ckpt.n_tokens + k + 1)
        return delta
    # 若有写入，必须恢复；不得沿用半提交的状态
return legacy_restore_at_P_then_replay(anchor + accepted_without_last)
```

同步及两端预检先于变更；内存层让 commit 成为在调用锁内的无分配、无拒绝路径。若仍发现状态不符，则旧 checkpoint 恢复目标，按 `P` 重新注入草稿、提交之前不发 SSE；若祖先窗损坏、恢复或注入本身失败，沿现有错误路径中止/清理该 slot。`LLAMA_SPEC_REPLAY_BATCH=0` 保持顺序语义；关开关恢复原路径。不以移除 5 MiB 块前 checkpoint 作为首版目标（它也是非候选回退的保障）。

### B. 扩展覆盖：只还原压缩器 / 小范围回算

- **不加图快照的备选：只重放未闭的接受尾行。** A 因环槽被覆盖而拒绝时，可先取 `C0 = C - C % align`（`align` 为活跃比率的最小公倍数），若 `P<C0<C` 且 A 的其它预检在 `C0` 通过，目标和草稿先提交到 `C0`，再用现有无 logits 的 batched replay 和 draft 注入重放 `[C0,C)`。本模型 `align=2`，至多重放 1 行，复用已接受的较长前缀；仍调度所有层，节省的专家 I/O 可能小于行数比例。`C0<=P`、遇到数值不一致或任何预检不过，则继续旧路线。此备选需独立对照 A 的数值门槛，首版先不加入。
- 对真正覆盖活环槽的块，若要完全免重放，优先复用 `dsv4_build_comp_plan` 的 restore/snapshot 思路：在 verifier 图里为每个非重叠 ratio owner 保留块前活槽或每行 `state_kv/score`，验完只 gather/scatter 恢复 `C` 时未闭组需要的行。V4.1 的比率 2 最多一行活状态，比率 1 无需恢复。也可只捕获这些 owner 的 `full_norm`，命中缺槽才重投影 `attn_comp_wkv/wgate`；优先前者，避免小 GEMM 再引入一个数值分支。补偿路径不用跑 40 层，也不应覆盖已完成的压缩行。若复用整套 rollback planes，需要同时核对 snapshot 的多 ubatch 生命周期、restore/写图顺序、state_read/write 的当前 plane、SWA 保留和单 seq 限制；不可只删除构造器的拒绝判定或让服务器全局切 RS。
- 若 A/B 表明前缀的**活 raw/压缩 K** 就已与默认 replay 数值分歧，只修 compressor 无法修回那些差异；若验收要求逐位且无法证明前缀路径一致，保留原 replay。按层重放需要捕获已证明逐位一致的层界完整 HC 残差、`pre_mix`、所需共享压缩/候选和 taps，且重放后半层用同样的 mask/slot/布局。当前 KV 不能还原完整层输入，P02 的层界也只服务 prefill，按层重放不列入小补丁。

## 4. 数值与回归验收（早期设计）

1. **跨两条分支对照同一块。** 同一块前目标/草稿状态、输入、sampler、位置及相同完整 verifier，采样日志固定后分成 A=现有 `LLAMA_SPEC_REPLAY_BATCH=1` 与 B=delta。可用两个独立上下文或固定 token 流复现，不在已提交上下文上反复重置 sampler。另设 A0=`LLAMA_SPEC_REPLAY_BATCH=0` 定位顺序路径差异；A0 不是 B 准入的参照。记录 `P,C,end`、唯一 ubatch/图、owner ratios 与 mask/FA 选择、SWA 读写槽和回退原因。
2. **缓存和 logits 逐位对照。** 按绝对位置归一化 cell 物理地址；比对有效 SWA 的 token/位置/K 字节、每个 owner/ratio 的有效压缩 K/索引 K、compressor 下一批会读的活槽、DSpark 有效 SWA/taps。区分 dead slot、padding、重排；全序列 blob 哈希可定位但不能替代有效状态比对。A 的生产 replay 不请求 logits：取提交后的**同一个替代 token**在 `C` 用同样 decode 设置算下一行 logits，再强制相同输入连跑至少两个压缩组，逐位比较 F32 logits、argmax/Top-K、专家路由和下游接受数；若需比较 accepted replay 行 logits，另开输出开启的诊断运行，不能把它当作生产基线。先做 A/A 重复性，失败时报告首分歧层/节点、最大绝对/相对误差、ULP、top-1 margin、路由和选择差；误差归因前不默认放行，同精度数值偏差须另行认可（源码树 `AGENTS.md:88–102`）。再比固定 seed 的完整 token IDs、停止/概率、DSpark 提议序列和计数；不能用 copy 评分或 verifier audit 自己的 argmax 替代。
3. **2K copy 制造 partial。** 用 `run_spec_fixture.py:13–42,102–149` 的 copy fixture 与旧 `VDIGlO` 参数（实际 prompt 2675、4096 ctx、生成 96、`temperature=0, seed=1234, cache_prompt=false`，5/5 固定 draft，`LLAMA_SPEC_AUDIT=1`）。旧 run 为 75/75，全接受，只作回归。功能 A/B 加测试专用注入点：在 `update_batch` 生成 draft 后、插入 `batch` 前（`server-context.cpp:738–747` 周围），用一次未改验证的 greedy token 轨迹提供正确草稿前缀，位置 `k` 换成固定、不同于轨迹的合法普通 token；A/B 同 fixture、同选定块，校验日志恰在预期 `k` reject，若提前拒绝则修夹具。覆盖 `k=0..4`、对齐和不对齐（可在 prompt 开头增一正常 filler token 改绝对位置，并重建参考轨迹）、一行拒绝且不回绕、两行拒绝触发覆写。再用改写 ledger 尾部或延长输出的自然拒绝样本测真实收益；合成 reject 只用于功能覆盖。
4. **边界与性能。** 加全接受、EOG/限长、连续 partial、SWA 环回/窗口缺行、P02 on/off、压缩宽度跨界、KV 紧张/失败回退；并行/多模态/拆分验证块应拒绝进入 delta。先扩已有 CPU fixture / 模型无关状态测试，后在同模型/量化/线程/placement 配置跑 2K、32K 的 A→B 与 B→A；记录每块 target verify/replay、draft/注入、checkpoint/trim、SSD 路由和 place 时间，测请求总 `predicted_ms`，扣掉 audit 比对本身的开销。本研究只执行了源码与旧日志读取及纯位置枚举。

## 5. 收益：32K 两次 partial 的直接上界是 2.116 s

来源：`spec-copy32768-draft-dspark-20261217T055747Z-DMvovU/server.log:3380,3437`，同目录 `telemetry.jsonl`（按 decode `ssd.place.layer.token` 分组，每组前 40 条为 verify、后 40 条为 replay；本样本两个组各 80 条），`summary.json:8–15`。16 个投机块中只有 1、12 partial。

| 块 | `P→C`；接受/提出 | `step_ms` | `recompute_ms` | 其中 replay place wall |
|---|---|---:|---:|---:|
| 1 | 33334→33336；1/5（偶数对齐） | 16670.359 | 1040.990 | 333.35 ms |
| 12 | 33396→33401；4/5（奇数，只拒绝一行） | 2842.922 | 1075.327 | 457.81 ms |

`recompute_ms` 的计时包含 `llama_decode(replay_batch)` 与其 place，因此 block 12 的 **1.075 s 已含 0.458 s**；加成约 1.53 s 属于重复计时。`decode_ms` 则来自初次 verifier 的外层 `llama_decode(batch_view)`，`step_ms` 还包括草拟、检查点和后处理（`server-context.cpp:718–749,4976–4993,5384–5391,5403–5437`）。旧 `spec-phase-report.py:26–33` 的 pass2 拆分可用来找 replay，但不可额外加到 `recompute_ms` 或从 verifier-only `decode_ms` 扣除以求 verifier gap。

两次都命中且 trim 无开销、后续工作量不变时，单块可省约 **1.04–1.08 s**，合计 **2.116 s / 59.686 s = 3.55%**，Decode 从 59.686 s 降至约 **57.57 s**。只命中对齐条件的 block 1 则约 **1.04 s / 1.74%**；未通过数值门槛收益为 0。真实收益还需扣除同步/检查/提交开销及后续缓存热度变化；该上界只归因于两次旧 replay，不包含首块 VRAM 惰性提交、verify pass1、正常草拟或预填充。
