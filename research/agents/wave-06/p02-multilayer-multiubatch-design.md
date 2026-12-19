# P02 多层尾部裁剪：多微批在线后缀窗口设计（分组实验 任务说明）

日期：2026-12-17。固定基线：`7da63328aa6d46462cc29ca2a6101402dca167dc`；现有原型树：`/home/user/ds1214-lab/p02-multilayer-engine`（检查点 303/307，仅支持整请求单微批、`n_tokens>129`、仅层 38–39、全 CPU、关图复用、默认关闭 `INFERSSD_P02_MULTI_LAYERS=1`）。

## 1. 目标

把层 38–39 的尾部裁剪推广到**任意多微批的连续单序列 Prefill**（ubatch 可 512+512、512+88 等，可跨 `llama_decode` 调用），保持完整 Top-6 路由、logits、raw KV 与压缩历史状态逐位一致，并默认关闭。**不要实现 32–39/20–39，不要改 Decode 路径（n_tokens==1 仍走原版完整路径）。**

## 2. 行域不变量（不需预知请求终点）

设当前 ubatch 长度 `U=n_tokens`，位置连续 `pos[i]=p0+i`（单序列、因果、非 warmup、`n_pos==1`、`n_seqs_unq==1`、`n_seq_id==1`、`batch_idx` 连续、`get_n_write()==n_tokens`、非既存多序列/coupled）。对每个 ubatch 维护在线后缀不变量，使后续任意 ubatch 或普通 Decode 只需窗口内 128 个 raw key：

- 层 38（`last_layer-1`）：
  - raw KV 投影/写入：本批最后 `row_raw38 = min(U, 257)` 行（`wkv` 用对应位置的 `attn_norm`；RoPE 用真实绝对位置）。
  - Attention 查询与 FFN/HC 输出：本批最后 `row_q38 = min(U, 129)` 行。其 raw 窗口起点是本批第 `U-257` 行；若 U<257，更早的 128 窗口来自之前 ubatch 已写入的 raw cache（上一批已保证最后 257 行）。
- 层 39（`last_layer`）：
  - raw KV 投影/写入：本批最后 `row_raw39 = min(U, 129)` 行，输入为层 38 输出（层 38 已产出最后 129 行）。
  - 若本 ubatch 有输出（`n_outputs==1` 且仅 `output[U-1]` 为真）：执行层 39 Attention（查询取最后 `min(U,2)` 行，保持现有 2 行 shared/精确 gate 路径，routed FFN 1 行；U 必须 ≥2，因此 **n_tokens==1 不进入裁剪路径**）。
  - 若本 ubatch 无输出（`n_outputs==0`，中间 Prefill 微批）：只做层 39 raw KV 写入，**跳过层 39 Q 投影、Attention、FFN/HC post**；构造一个合法但无科研意义的末行隐藏状态供输出头（0 输出时上下文不会拷贝 logits）。
- 对跳过的 raw 槽仍调用 `cpy_k` 写零（保持 raw slot 元数据推进与稠密 Attention 掩码列有限），沿用现有 `raw_start` 做法；`apply_ubatch` 仍会登记所有位置。
- 推理依据：任意未来查询只读其位置前 128 个 raw key；层 39 任意未来查询的 raw key 来自过去 129 个位置，这些位置当时都在所在 ubatch 的最后 129 行内 → 均写过层 38 输出与层 39 raw KV。层 38 查询的 raw 窗口 129+128=257 行 → 写最后 257 行。层 38 的 raw key 被未来查询使用时同理覆盖。第 20 层共享历史 owner 与层 0–37 保持全宽不变。

## 3. 实现要点

1. **准入放宽**：`multi_layers` 去掉 `n_outputs==1` 与 `inp_attn->mctx->is_single_ubatch()` 的硬限制；允许 `n_outputs==0` 或仅末行输出；允许 `pos[i]=pos[0]+i`（不要求从 0 开始）；要求 `n_tokens>=2`。保持 CPU-only、`graph_reuse_disabled`、`cpu_sink_prefill` 约束、无 embeddings/taps/samplers/warmup、`is_single_ubatch` 不再需要；检查 `get_n_write()==n_tokens`。
2. **一般化 `build_attention_v41` 行域**：目前支持 `batch_rows=U`、`full_rows`（raw 行）≥`query_rows`、`raw_start + full_rows == U`、`query_start = U - query_rows`。把层 38 调用改为 `full_norm` = 最后 `min(U,257)` 行（先对 `attn_norm` 输入做 view），`cur` = 最后 `min(U,129)` 查询行，`raw_start=U-min(U,257)`；层 38 是 C1 reader，无 owner/index-source 发布。注意 `history.mask`、`kq_visible`、`raw_mask`、继承的 `top_k_mask`（层 36 源，全宽构建）及 I32 路径都需按 `query_start..U` 切查询列；`raw_start` 时仅给 `full_rows` 的 kv 传真实位置。
3. **层 38 HC 行域**：可在层 38 顶部把 `inpL`、`pre_mix` 切到最后 257 行再做 `build_hc_mixes/hc_pre/attn_norm`；Attention 输出 129 行后，把 `residual/post/comb/attn_pre/pre_mix` 在 `hc_post` 前切到 129 行，随后 FFN/ gate / shared 全部 129 行（现有 `trim_ffn` 的 gate 全宽 slice 改成 129 行真实宽度，先测试是否逐位；若 gate 129 行与基线不逐位，再回报差异并分析，不要静默保留近似）。若切 HC mix 到 257 行造成非逐位，先查内核形状依赖，必要时恢复该算子全宽并切片。
4. **层 39 无输出分支**：新增 raw-only 路径，只计算 `kv = RoPE(norm(wkv * full_norm))`（full_norm=层 38 输出 129 行），按 `raw_start=U-min(U,129)` 写零+写 kv；不建 Q/Attention/FFN。循环结束后构造 1 行 dummy `inpL`/`pre_mix`（如最后一行 view）走原输出头，确保 `n_outputs==0` 时 `llama_context` 不会读取 logits；若实测 0 输出输出头仍产生开销/问题，可跳过输出头但需验证 `llama_context`/graph result 安全。
5. **有输出分支**：沿用现有 `trim_final` 路径，`full_norm`=层 38 输出最后 `min(U,129)` 行，`raw_start=U-min(U,129)`，`query_rows=2`（U≥2）；FFN 1 行 routed、2 行 shared/gate。输出 `inpL` 1 行；`inp_out_ids=nullptr`，由上下文取第 0 行 logits。
6. **状态/恢复**：单序列 raw/snapshot 仍需正确；保持 `raw_valid_begin`/`state_write_until` 现有逻辑。跨微批窗口不改变 seq pos；验证快照恢复后固定追加。
7. **默认关闭**：`INFERSSD_P02_MULTI_LAYERS` 未设/0 时行为与未裁剪候选一致；补丁默认关闭。保留现有 141/512 单微批逐位行为与指标。

## 4. 必做验证

- 隔离新树（建议 `p02-multilayer-multibatch`，从 `p02-multilayer-engine` 复制源码、重建 `build-linux-cpu` 并确认 CMake 指向新源树；不要修改 `p02-multilayer-engine` 与固定原版）。
- **重要：当前 64K 实验 `inferssd-server` 正在运行（预计 02:15 左右结束）。在任何编译/构建/测试前先 `pgrep -x inferssd-server`；仍在运行就等待/先只做源码编辑，不要抢 CPU/GPU 或破坏性能计时。** 测试一律持共享锁 `flock -w 3600 /home/user/ds1214-lab/d02-cuda-factorial.lock`。
- 合成小模型（现有 6 层 CPU fixture 扩展多 ubatch：例如 prompt 300 拆 200+100、600 拆 512+88、n_outputs=0 中间批；覆盖 Flash off/on、`raw_start` 边界、快照恢复追加、越界小批）。至少验证输出/状态逐位与裁剪宽度符合预期。
- 五片真实权重 CPU harness（复制 `p02-multilayer-real-512.cpp` 改多 ubatch）：`cp.n_batch=cp.n_ubatch=512`，prompt 1024 拆 2×512（第一微批无输出、第二末位输出）+ 强制追加 + 恢复追加；另加 600 拆 512+88（跨微批窗口）或 512+129+? 边界。三臂：固定原版 CPU / 候选默认 / 候选 `INFERSSD_P02_MULTI_LAYERS=1`；要求 Prefill logits、追加、恢复追加 logits/状态、末位 Top-6 ID/权重全部逐位一致；记录每层读量与墙钟。若出现位差，定位到首个算子并修正或缩小裁剪域，不要接受近似。
- 单微批 141/512 回归仍通过。

## 5. 交付

- 新树路径、增量/累计补丁（对固定快照可 `git apply --check --whitespace=error-all`）、SHA-256、构建日志、合成测试日志、五片多微批三臂 `verification.json`（含逐位、宽度、读量、墙钟）、报告写到 `/workspace/research/agents/wave-06/p02-multilayer-multiubatch-report.md`。不要改研究进度文档（由主代理封存检查点）。
