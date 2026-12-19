# P02 请求级 20–39 行域裁剪：实现说明（检查点 311，512/600/1024 三档通过）

隔离树：`/home/user/ds1214-lab/p02-request-tail`（由检查点 310 的 `p02-multilayer-multibatch` 复制，保留其在线 38–39 模式）。
开关：`INFERSSD_P02_REQUEST_LAYERS=20`（允许 20..39；默认关闭；与 `INFERSSD_P02_MULTI_LAYERS` / `INFERSSD_P02_FINAL_QUERY` 互斥）。
当前仅支持全 CPU 构建（`model.n_gpu_layers()==0`）、关闭图复用、单序列连续因果文本预填、`n_tokens>=2`、输出仅末位或全无（`n_outputs==0`）。

## 1. 端点管线

- `llama_context::moe_prefill_phase_workspace(active, requested_tokens, prefill_tokens, ...)`：
  - `active && requested_tokens>0 && 0<prefill_tokens<=requested_tokens` 时记录 `prefill_request_end = requested_tokens`（即请求绝对终点 L，exclusive）；
  - `!active` 时清为 -1。
  - 服务器每次调用 `llama_ssd_prefill_begin_batch(ctx, n_prompt, n_prompt - n_slot_start, ...)` 都会刷新；harness 在每个微批前同样调用。
- `llama_context::graph_params()`：`params.prefill_end_pos = prefill_phase_active ? prefill_request_end : -1;`
- `llm_graph_params` 新增 `llama_pos prefill_end_pos = -1`，并纳入 `allow_reuse` 比较。

## 2. 行域计划（运行时由 L 与当前批位置 [p0, p0+U) 计算）

- `n_swa=128`；`left = n_swa - 1 = 127`。
- 宽度递推（自顶向下）：`complete[39] = 2`，`raw[l] = complete[l] + 127`，`complete[l-1] = raw[l]`。
  - 数值：complete[39]=2, raw[39]=129, complete[38]=129, raw[38]=256, …, complete[20]=2415, raw[20]=2542。
- 当前批行数：`count_tail(w) = clamp(p0+U - max(p0, L-w), 0, U)`，恒为批的后缀；层 l（>20）的输入行数 `H(l)=count(raw[l])=count(complete[l-1])`。
- 每层：`Qw = count(complete[l])`，`Rw = count(raw[l])`；`Qw==0` 且 `Rw>0` 时走 raw-only（`build_raw_write_v41`），随后 `break`（后续层域严格更小）；`Qw>0` 时 `build_attention_v41(full_norm=norm_tail[Rw], query=norm_tail 的后 Qw 行, raw_start=U-Rw)`，注意力后把 residual/comb（plane 轴）与 post/attn_pre（列轴）切到后 Qw 行。
- 层 20（`req_first`）：输入域为整批 U 行；对全 U 行计算 HC mixes / hc_pre / attn_norm；用完整 norm 调用 `publish_owned_history_v41`（共享主 KV + index K + 压缩器状态）；随后按上述 `Rw/Qw` 走 raw-only 或 attention（`skip_owner_publish=true` 防止重复发布）。
- 层 39：`split_shared` 恒开（共享专家/attention/HC 在 Qw 行，routed FFN/输出取末 1 行，尾行即 L-1）。Qw39=2 时的 `full_query_projection` 路径与原在线 38–39 完全相同。
- 循环提前 `break` 后，输出头前将 `inpL/pre_mix` 切到末 1 行 dummy（`n_outputs==0` 不拷贝 logits，避免整批 vocab 投影）。
- `res->dsv41_raw_prefix_end`：仅当批末位置 = L-1 时设为 `max(0, pos[n-1]-128)`，否则 0（中间批的每层 raw 域并不完整；不从中间批保存快照）。

## 3. `build_attention_v41` 的推广

- 新参数 `skip_owner_publish`（层 20 显式发布后跳过内部发布）。
- 查询后缀仍为批的后缀：`full_pos = view(inp_pos, Rw, raw_start*nb)`，`inp_pos`（查询 RoPE）切到尾 Qw 行。
- 索引源层（20/24/28/32/36）：
  - 若 `final_query_only`：把 `history.mask` 列切到尾 Qw 行、`history.visible` 切尾 Qw 元素后传入 `build_indexer_mask`；`qr` 在 `full_query_projection` 时切尾 Qw 行；稀疏索引开启时 `raw_idxs` 同样切尾 Qw 行（新增 `raw_idxs_override` 参数）。
  - 记录 `top_k_rows[il] = cur->ne[1]`；候选块源（层 20）记录 `candidate_rows`。
- 读者层：`top_k_mask = top_k_masks[source]`，若 `top_k_rows[source] != query_rows` 则按 `query_columns(ctx, mask, {0,source_rows}, {source_rows-query_rows, source_rows})` 取后缀（绝对位置锚定在批末，源域与读者域都是批后缀）。
- 候选块（层 20 为源，24/28/32/36 为消费者）：`cand_row = (candidate_rows - nt) + i0` 偏移读取 `candidate_blocks`。
- `raw_mask`/无 top_k 时的 `comp_mask` 仍按尾 Qw 行切列；删除原先对 top_k_mask 的二次切片。

## 4. 测试与验收

- Harness `p02-request-tail-real.cpp`：每批前调用 `llama_ssd_prefill_begin_batch(total, total-off, n)`（按返回 limit 截断），观测层 20/24/32/36/38/39 的 7 类张量宽度；其余与检查点 310 harness 相同（prefill/decode/restored snapshot、Top-6、events、telemetry）。
- 验收 `verify-p02-request-tail.py`：三臂（fixed-base / request-off / request-on）8 文件逐位；事件序列与按公式推导的期望宽度完全一致；全宽层读量与基线一致、裁剪层不超过基线、总读量下降。
- Token 文件：512/600/1024 复制自检查点 310；2048/4096/8192/16384/32768/65536 由对应规模检索 prompt 前缀 + 下一 token 生成（`p02-request-tail-tokens-<total>.i32`）。

## 5. 已识别边界/风险

- 内核行数变化可能引起非逐位舍入差（CPU BLAS 行数档位）；以 512/600/1024/2048 实测为准。
- 中间批快照：请求级模式仅在末批可保证每层最后 128 行 raw 有效；中间批不设置 `raw_prefix_end`，且不支持在中间批保存/恢复。
- 请求中途请求 logits（非末位输出）会在该批判为不允许而回退普通路径；在已裁剪状态上回退可能不完整（本阶段测试 harness 仅在末位输出）。
- 候选过滤路径（`n_comp > 16384`，即 32K+）已在代码上处理行域偏移，待 32K/64K 真实验证；首版固定稠密 FA（`GGML_FA_SPARSE_IDX=0`），稀疏 I32 路径做了切片但未实测。
- `split_shared` 在 Qw39=1（末块仅 1 token 或 L-2/L-1 被批边界拆开）时可运行但预计非逐位；测试长度均满足 Qw39∈{0,2}。

## 6. 首次实测记录

### 512（单微批，三臂）

目录：`benchmarks/wsl-baseline/p02-request-tail-512-20261216T191233Z-nGjtdi`；`task_gate=true`。

- 三臂 8 文件全部逐位一致（`fixed-base_vs_request-off`、`request-off_vs_request-on` 均 identical）。
- 观测事件序列 42 条与公式完全一致：层 20/24/32/34 全宽 512；层 36（索引源，clip）`q=383, kv=510, attn=383, ffn=383`；层 38 `q=129, kv=256, attn=129, ffn=129`；层 39 `q=129 (full projection), kv=129, attn=2, shexp=2, moe=1`；层 35 也裁剪（未见观测事件）。
- Prefill 读量：`51,215,253,504 → 48,608,387,072 B`（−5.090%）。层 0–34 逐层一致；层 35 `1,394,388,992→1,379,069,952`；层 36 `1,141,583,872→865,771,520`（−24.2%）；层 38 `1,218,207,744→704,901,120`（−42.1%）；层 39 `1,443,495,936→54,812,672`（−96.2%）。
- Prefill ms（fixed / off / on）：`74,915.061 / 71,276.936 / 67,950.388`（on 对 off −4.67%）；Decode ms：`863.785 / 867.876 / 865.701`。
- 结论：请求级行域公式、索引源裁剪与读者 mask 后缀偏移、层 20 全宽发布、层 39 split_shared 路径在单批 512 上全部成立且逐位无损。

### 600（512+88，两微批，三臂）

目录：`benchmarks/wsl-baseline/p02-request-tail-600-20261216T191637Z-f3r8zT`；`task_gate=true`。

- 8 文件逐位一致；事件序列 78 条与公式吻合（`order_ok`）。
- 宽度（request-on）：层 20/24/32 两块均 `512 / 88`（全宽 identity）；层 36 `[295, 88]`（`q/kv=[422,88]`）；层 38 `[41, 88]`（`kv=[168,88]`）；层 39 块 1 raw-only（`kv=41`，无 attention/FFN 事件），块 2 `q=88 (full projection), kv=88, attn=2, shexp=2, moe=1`。
- Prefill 读量：`79,060,738,048 → 75,046,998,016 B`（−5.077%）；全宽层 0–34 逐层读量一致（35 层）；层 35 `[1394388992, 743182336]→[1187540992, 743182336]`；层 36 `[1141583872, 551649280]→[773844992, 551649280]`；层 38 `[1218207744, 789168128]→[605294592, 789168128]`；层 39 `[1443495936, 931868672]→[54808576]`（块 1 零专家读，块 2 单行 routed）。
- Prefill ms（fixed / off / on）：`96,251.132 / 88,060.386 / 81,566.642`（on 对 off −7.37%）；Decode ms：`877.383 / 903.971 / 876.650`。
- 结论：跨微批 raw-only、部分索引源（36）与读者（37/38/39）后缀 mask 偏移、末批全宽 identity 路径均逐位无损。

### 1024（2×512，两微批，三臂）

目录：`benchmarks/wsl-baseline/p02-request-tail-1024-20261216T192114Z-s1CKPp`；`task_gate=true`。

- 8 文件逐位一致；事件 63 条与公式吻合（`order_ok`）。
- 宽度（request-on）：层 20/24 两块全宽；层 32 块 1 `q=379, kv=506`、块 2 全宽 512；层 36 块 1 `Qw=0, Rw=0`（整层跳过，无事件），块 2 `q=383, kv=510`；层 38/39 仅块 2 有事件（层 38 `q=129, kv=256`；层 39 `q=129, kv=129, attn=2, shexp=2, moe/topk/weights=1`）。
- Prefill 读量：`92,721,778,688 → 82,950,717,440 B`（−10.538%）。遥测可用全宽层（0–30 与 0/19/20/24 等）一致；层 32 `3,170,250,752→2,896,175,104`（−8.65%）；层 34 `3,161,038,848→2,357,096,448`（−25.43%）；层 35 `2,467,028,992→1,064,976,384`（−56.83%）；层 36 `1,923,080,192→658,923,520`（−65.74%）；层 38 `2,321,498,112→804,478,976`（−65.35%）；层 39 `2,612,899,840→54,820,864`（−97.90%）。
- Prefill ms（fixed / off / on）：`148,854.009 / 148,636.036 / 132,083.000`（on 对 off −11.14%，对 fixed −11.27%）；Decode ms：`885.902 / 874.696 / 882.261`。
- 结论：更大 L 下多块行域、整层跳过（块 1 的层 36–39）、跨块索引/候选后缀偏移在 L=1024 上全部逐位无损，读量降幅随请求长度增加（L 越大尾窗占比越小）。

## 7. 封存与后续

- 补丁：`p02-request-tail.patch`（相对固定原版，13 文件 +898/−112，SHA-256 `b963b4af87aecb36a8e6137898a7f42959c4626cc2f28462852fddc582f7064f`）；`p02-request-tail-incremental.patch`（相对 `p02-multilayer-multibatch`，4 文件 +209/−18，SHA-256 `059d0d4458f1c6d849bd02dd2126c40ab38686dbc5c98748dba0e2b566449b73`）；均 `git apply --check --whitespace=error-all` 通过。
- 已验证 CPU 库快照：`benchmarks/wsl-baseline/p02-request-tail-lib-cpu311/`。
- 三档封存：`p02-request-tail-{512,600,1024}-*/checkpoint.sha256`（各 61 条）；512/600/1024 合计读量降幅 −5.090% / −5.077% / −10.538%，Prefill 时间 on 对 off −4.67% / −7.37% / −11.14%。
- 后续：(a) 独立副本 `p02-request-hybrid` 增加 `INFERSSD_P02_REQUEST_GPU=1` 放行 GPU 层，构建 CUDA 混合服务；(b) 2K 检索冒烟三臂对照；(c) 2048 CPU 三臂覆盖候选/多块裁剪（L=2048 时层 28 起裁剪）；(d) 8K/32K/64K 真实检索 Prefill 时间、读盘、质量与状态一致性实机对照；(e) 稀疏索引与长上下文候选路径实测。
