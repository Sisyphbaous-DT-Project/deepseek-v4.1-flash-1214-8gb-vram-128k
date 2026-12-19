# P02 请求级 20–39 裁剪设计草案（主代理，2026-12-17）

## 1. 从在线后缀窗口到请求级行域

检查点 310 已实现层 38–39 的在线后缀窗口（不知道请求终点也能安全工作：每批层 38 raw 257、输出 129，层 39 raw min(U,129)、有输出末批 2 行注意力/共享 + 1 行 routed，无输出批只写 raw）。在线方式下每层所需宽度按每层 127 个前驱扩张；当 `need[l] > U=512` 时，层 l 在 512 行微批里仍需处理全部 U 行。因此在线无前瞻只能把窗口缩到层 36 附近（width 383），再往前（层 20–35）在 512 行微批里几乎不省。

若在请求开始时拿到**请求终点 L**，则层 20–39 只需要计算位置区间 `[L - width[l], L-1]` 的行；早于该区间的所有中间微批可以直接跳过这些层（层 20 仅保留全位置共享历史发布）。对 64K/128K 这是主要 Prefill 收益：20 层约占总 Prefill 时间一半。

## 2. 终点 L 的来源（复用现有服务端路径）

- `llama_ssd_prefill_begin_batch(ctx, prompt_tokens, prefill_tokens, max_batch_tokens)` 已由服务端在**每个 prompt 批次**调用（`engine/tools/server/server-context.cpp:4640`）：`prompt_tokens=n_prompt`、`prefill_tokens=n_prompt - n_slot_start`。
- `moe_prefill_phase_workspace()` 已在 `llama_context` 记录 `cpu_prefill_requested_tokens = prefill_tokens`，并在 fit pass 记录 `prefill_batch_prefix = requested_tokens - prefill_tokens = n_slot_start`；`decode()` 入口又用当前批 `pos[0]` 更新 `prefill_batch_prefix`（`llama-context.cpp:5216`）。
- 故请求终点绝对位置（下一空位）`L = *prefill_batch_prefix + cpu_prefill_requested_tokens`，仅当 `prefill_batch_prefix.has_value() && cpu_prefill_requested_tokens > 0` 且当前为单序列因果 Prefill 时有效。
- 需要把这些值（例如 `int64_t prefill_end_pos`，-1 表示未知）在 `llama_context::graph_params()` 填入 `llm_graph_params`，传给模型图 builder；不改变任何默认路径（未显式开启时忽略）。
- 自编 harness 需在每块 prompt 前调用 `llama_ssd_prefill_begin_batch`（或等效设置剩余量）以与服务器一致。

## 3. 层 20–39 行域宽度（1-based 位置区间后缀）

设输出只要求末位 logits（可含 2 行 HC 协同；按末 2 行查询，1 行 routed FFN）。每层向下扩张 `n_swa-1 = 127` 行：

- `complete[39]` = 末 2 行（attention 查询 / 共享 expert / HC）；routed FFN 末 1 行。
- `raw[39]` = `complete[39] + 127` = 129 行。
- 对 l=38..20：`complete[l] = raw[l+1]`；`raw[l] = complete[l] + 127`。
- 数值（末位起）：`complete[39]=2, raw[39]=129, complete[38]=129, raw[38]=256, complete[37]=256, raw[37]=383, complete[36]=383, raw[36]=510, ... complete[20]=2415, raw[20]=2542`（与 P02 分析文档的 2420/1912/… 差 5 行来自其额外回退保留余量；本设计如需 6 行回退再统一加）。
- 任意批 [p0,p1) 的行域是上述后缀区间与 [p0,p1) 的交集：空、整批或批后缀。全部是后缀，可沿用现有 `tail_columns/tail_planes` 与 `query_start` 机制。

## 4. 各层角色与依赖

| 层 | 角色 | 需要做的事（已知 L） |
|---|---|---|
| 0–19 | 全宽基线 | 全部 U 行保持原样（层 20 发布共享历史需要层 19 全位置输出） |
| 20 | 共享主 KV/index K owner + 检索查询源 + C1 reader | ① 对**全部 U 行**做 hc_pre/norm 与 `publish_owned_history_v41`（写共享 KV 与 index K、压缩状态）；② 仅对 `complete[20]` 交集行做本层 attention 查询（含 layer20 自己的 top-K）、FFN/HC 输出。若交集为空，只保留发布路径并跳过其余层。 |
| 21–23 | 继承层20 top-K 的 reader | 仅 `complete[l]` 交集行做 attention/FFN；raw 仅 `raw[l]` 交集行。继承 mask 按源层 20 的行域切片。 |
| 24,28,32,36 | 检索查询源 + reader | 仅 `complete[l]` 交集行做 indexer 查询生成 top_k（供自己与 25–27/29–31/33–35/37–39 继承），并计算自身 attention/FFN；mask 切片需按源层行域偏移。 |
| 25–27,29–31,33–35,37–39 | reader/输出 | 仅 `complete[l]` 行做 attention/FFN；raw 仅 `raw[l]` 行；继承 mask 从最近查询源按绝对位置切片。 |

所有层仍须满足 raw KV 写入窗口不变量：层 l 的 raw 集覆盖本层所有被计算查询的 127 个前驱；由 `raw[l]=complete[l]+127` 保证。层 l 的 raw 投影输入来自层 l−1 输出，由 `complete[l−1]=raw[l]` 保证；层 20 的 raw 输入只需层 19 全宽输出，故层 0–19 不必缩。RC 状态/压缩器状态持久化：层 20 始终按原全位置写入；早批跳过层 20–39 其余副作用不得改变压缩器 next-position/owner 计数。`raw_valid_begin` 在请求级模式下应设为最终有效 raw 前缀起点（或保守拒绝早于尾窗的 snapshot），保持现有状态检查语义。

## 5. `build_attention_v41`/indexer 需要的推广

- 现状：`batch_rows=U`，`full_norm` 为 raw 行后缀，`cur` 为 query 行后缀；支持任意 `query_rows`（检查点 310 已推广到 129），`query_columns` 以 `{0,U}` 为源切后缀。
- 需要进一步支持：**源 mask 的行域本身也是后缀子集**。例如层 36 的 `top_k_mask` 只为 `complete[36]=383` 行构建，而层 37 查询行域是 `complete[37]=256` 行（在 383 行域内再取后缀 256）。给 `query_columns` 增加源区间参数 `[source_begin, source_end)`（当前固定 source=0..U），用绝对位置偏移；同时调整继承断言 `top_k_mask->ne[1] == source_width`。
- 检索查询源层（24/28/32/36）在 `complete[l]` 子集上调用 `build_indexer_mask`：需要把 `history.mask`/`kq_visible` 切到相同查询行，保持 key 轴（压缩行/候选块）不变；检查 `build_indexer_mask` 的 `nt`/tile 假设与 `n_top_k` 不变。I32 稀疏路径需另外验证，首版固定在 dense FA（`GGML_FA_SPARSE_IDX=0`）。
- 层 20 owner 发布路径需要从全 U 行 `attn_norm` 计算（与原版完全同形），而查询路径只取后缀 `complete[20]`；两者共享该层 HC pre/norm，但不要对发布路径做行裁剪。
- 早批跳过层 21–39 时，图仍必须保留合法的 `inpL` 路径/输出头（0 输出批可用 1 行 dummy，参考检查点 310）；压缩器状态/共享 KV 写入的图根仍要展开。

## 6. 验证门槛（逐步）

1. 先加 endpoint plumbing（不开裁剪），在 512/600/1024 harness 断言 `prefill_end_pos` 等于设计终点；服务器 2K 短跑日志确认 `L=prompt_len`。默认关闭。
2. 请求级 38–39：与在线版相同宽度；增加早批（终点远）整层跳过与末批跨微批窗口测试：1024 = 2×512、600 = 512+88、2048 = 4×512（多早批全跳过 + 最后批部分后缀）。三臂逐位验收（prefill/decode/restored logits 与 state、Top-6 IDs/weights）。
3. 扩到 32–39，再扩到 20–39：每步都保留固定基线/候选默认/候选开启三臂逐位；覆盖早批全跳过、跨层继承 mask 源行域（源宽度 > 读者宽度）、无输出/有输出批、状态快照恢复。
4. 性能对照：2K/4K 短任务先量方向，再上 8K/32K/64K 与 flash-float CUDA 路径联合。

## 7. 预期收益

以 64K 为例，层 20–39 的 20 层占 Prefill 计算与专家读取约一半；请求级裁剪只在最后 `raw[20]=2542` 行（约 5 个 512 微批）运行这些层，前置 123 个微批跳过其 attention/FFN/专家读取，仅保留层 20 共享历史发布。若 64K flash-float Prefill 为 1943 s，粗估仅此一项目标可节省数百秒（30–45% Prefill），显著高于在线 38–39 的约 5–7%；最终以逐位三臂与真实服务器计时为准。
