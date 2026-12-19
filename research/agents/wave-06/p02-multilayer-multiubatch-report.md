# P02 多微批在线后缀裁剪（层 38–39）实现与验收报告 · 检查点 310

## 1. 目标与范围

把检查点 303/307 的单微批尾部裁剪推广到**任意多微批连续预填**（`n_tokens>=2`、单序列因果、位置连续），每批在线决定尾窗，不需要预知请求终点。层 0–37 保持全宽；层 38 仅裁查询/FFN；层 39 无输出块只写原始 KV，有输出块走原有的精确 2 行共享 + 1 行 routed 路径。默认关闭（`INFERSSD_P02_MULTI_LAYERS=1`），保持候选默认与固定原版逐位一致。

## 2. 代码改动（隔离树 `p02-multilayer-multibatch`，相对 `p02-multilayer-engine` 增量 2 文件 +92/−27）

- `engine/src/models/models.h`
  - `build_raw_write_v41(llm_graph_input_dsv4* inp, ggml_tensor* full_norm, ggml_tensor* inp_pos, int il, uint32_t raw_start) const`：层 39 无输出块仅写 raw KV。
- `engine/src/models/deepseek41.cpp`
  - `build_raw_write_v41`：`wkv → attn_kv_norm → reshape → RoPE(full_pos, raw_start) → 可选 Hadamard → cpy_k（跳过槽零填充，仅真实 full_rows 槽）→ expand`。
  - `build_attention_v41`：`final_query_only` 的宽度断言由 `query_rows == full_rows` 放宽为 `query_rows >= 1 && query_rows <= full_rows`（使层 38 的 129 行可运行）；`full_query_projection` 仍仅对 `query_rows == 2` 开启。
  - 准入（`multi_layers`）：
    - `multi_out_last = n_tokens >= 2 && n_outputs == 1 && ubatch.output && ubatch.output[n_tokens-1]`；
    - `multi_out_none = n_outputs == 0`；
    - 要求 `(!trim || strcmp(trim,"0")==0)`、`graph_reuse_disabled`、`model.n_gpu_layers()==0`、cpu_sink 条件、`last_layer >= 2`、`n_swa == 128`、单序列因果非 warmup、`c1_reader(38)`/`c1_reader(39)`、`topk_source[39] >= 0`、`get_n_write() == n_tokens`；
    - 移除 `is_single_ubatch()` 限制；校验 `pos` 与 `batch_idx` 自首元素起连续、`n_seq_id == 1`、`seq_id` 相同、输出掩码仅末行（或全无）(`out_ok = bool(ubatch.output[i]) == (i == n_tokens - 1)`；`multi_out_none` 时 `n_outputs == 0`)。
  - `res->dsv41_raw_prefix_end = multi_layers ? max(0, ubatch.pos[n_tokens-1] - 128) : 0`（与旧单微批 `raw_start` 等价，跨微批保守窗口）。
  - 层循环：
    - 层 38（`trim38`）：`inpL`/`pre_mix` 切到 `raw38_rows = min(U,257)`；hc mixes / hc_pre / attn_norm；`q38_rows = min(U,129)`，`raw38_start = U - raw38_rows`；`build_attention_v41(ctx, cur, tail_columns(cur,q38_rows), inp_pos, il, raw38_start)`；attention 后把 `residual/comb/post/attn_pre` 切到 `q38_rows`；再走常规 hc_post / FFN mix / FFN。
    - 层 39 有输出（`trim39 && multi_has_output`）：`raw39_rows = min(U,129)`，`raw39_start = U - raw39_rows`；`build_attention_v41(..., tail_columns(cur,2), inp_pos, il, raw39_start)`；HC 张量切到 2 行；沿用 `split_shared=true` 的精确 2 行共享/gate 与 1 行 routed FFN。
    - 层 39 无输出（`trim39 && !multi_has_output`）：`build_raw_write_v41(ctx, cur, inp_pos, il, raw39_start)`；`inpL = tail_planes(residual,1)`、`pre_mix = tail_columns(pre_mix,1)`、`continue`，跳过层 39 FFN/HC post；输出头用 1 行 dummy，`n_outputs=0` 不拷贝 logits。
    - 旧 `final_query_only` 单层路径保留（`trim_final = !multi_layers && final_query_only && il == last_layer`，`raw_start` 传 0；`split_shared = trim39 || (trim_final && final_shared_pair)`）；全局 `raw_start` 变量移除，旧 `trim_ffn` 分支移除。
- 复用检查点 303/307 已固化的其他文件（`dsv41-query-view.h`、`dsv41-tail-plan.h`、`llama-kv-cache-dsv4.*`、`state-dsv4.cpp` 等），增量补丁只含上面两个文件。

## 3. 补丁与复现

- 累计补丁（相对固定原版 `inferssd-7da63328…`）：`benchmarks/wsl-baseline/p02-multilayer-multiubatch.patch`，13 文件 +756/−124，SHA-256 `93162533929833567b3e17ce7ce5edd6402e02f03dc9b6b70dafef978f88654e`。
- 增量补丁（相对 `p02-multilayer-engine`）：`benchmarks/wsl-baseline/p02-multilayer-multiubatch-incremental.patch`，2 文件 +92/−27，SHA-256 `ee7bd6d9f74aeb999ee6cccf24cbe6859459bd3a0f563cd68a1549d62dff5eec`。
- 导出脚本：`export-p02-multilayer-multiubatch-patch.sh`（SHA `6baa466d…`），两份补丁均通过 `git apply --check --whitespace=error-all`。
- 构建：`cmake -S engine -B build-linux-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=ON -DGGML_CCACHE=OFF; cmake --build build-linux-cpu -j 12 --target llama`；`libllama.so.0.0.0` SHA-256 `a99a5c3ec36b98e1c08bb6559ff76cca1daa3f6ea19fa3e2e44700b6295ee942`。
- 测试入口：`run-p02-multilayer-multiubatch.sh {512|600|1024}`（持有共享锁；编译 probe、跑 fixed-base/multi-off/multi-on 三臂并调用 `verify-p02-multilayer-multiubatch.py`）。脚本 SHA `f7b068eb…`、harness `6235d63d…`、verifier `5085d1cb…`。

### 调试记录

- 首次 512 运行（`p02-multilayer-multiubatch-512-20261216T182004Z-BYZAJ9`）中 `out_ok` 表达式写错导致三臂均未触发裁剪（逐位仍过、宽度门控失败）；修正 `fix_out_ok.py` 后通过。
- `multi_out_last` 增加 `n_tokens >= 2` 守卫（`fix_p02_guard.py`），避免单 token 批进入多层分支。
- 调试用 `add_p02_debug.py` 的临时日志代码已全部移除（重建后 `strings` 无 `p02_multi_admit` 等）。

## 4. 验收结果（三档三臂）

全部三档 `task_gate=true`：`bitwise` 两两一致（8 文件：`prefill.f32/prefill.state/decode.f32/decode.state/restored.f32/restored.state/last-route.i32/last-weights.f32`）、`widths.gate=true`、`baseline_gate=true`、`unexpected={}`、`layers_0_37_identical=true`。

| 档 | Prefill 读量 fixed=off → on | 降幅 | Prefill ms（fixed/off/on） | on 对 off | Decode ms |
|---|---:|---:|---|---:|---|
| 512×1 | 51,215,253,504 → 49,313,263,616 | −3.714% | 74,484.345 / 71,916.713 / 68,994.263 | −4.06% | 893.758 / 881.281 / 880.620 |
| 600×2（512+88） | 79,060,738,048 → 76,226,875,392 | −3.584% | 87,913.596 / 89,837.583 / 86,094.257 | −4.17% | 882.772 / 880.420 / 879.249 |
| 1024×2（512+512） | 92,721,778,688 → 89,351,581,696 | −3.634% | 149,531.592 / 148,822.521 / 143,257.291 | −3.74% | 887.126 / 883.430 / 887.164 |

宽度（multi-on）：
- 层 38：`q-38=129`、`kv-38=257`、`attn_out_raw-38/ffn_shexp-38/ffn_moe_out-38/ffn_moe_topk-38/ffn_moe_weights_scaled-38=129`；600/1024 为两块 `[129,129]` / `[257,257]`。
- 层 39：有输出块 `q-39=129`、`kv-39=129`、`attn_out_raw-39/ffn_shexp-39=2`、`ffn_moe_out/topk/weights-39=1`；无输出块仅 `kv-39=129`。
- 基线臂（fixed-base/multi-off）全部全宽 512。

逐层读量：
- 层 38：512 `1,218,207,744→704,901,120`（−42.13%）；600 `[1,218,207,744, 789,168,128]→[704,901,120, 789,168,128]`（尾块 88 行 <129 不裁剪）；1024 `[1,218,207,744, 1,103,290,368]→[704,901,120, 804,478,976]`（−42.13% / −27.09%，两块路由不同）。
- 层 39：512 `1,443,495,936→54,812,672`（−96.20%）；600 `[1,443,495,936, 931,868,672]→[54,808,576]`（块 1 无 MoE 读）；1024 `[1,443,495,936, 1,169,403,904]→[54,820,864]`（块 1 无 MoE 读）。
- 层 0–37 三档三臂完全一致。

## 5. 局限与下一步

- 仅限全 CPU 构建（`model.n_gpu_layers()==0`）、关图复用、零缓存零预取、`-fa on`；收益仅约 3.6% Prefill 读量和 4% 单次墙钟，未做 ABBA。
- 层 38–39 只是末两层；64K 主战场是层 20–39 请求级行域裁剪（见 `p02-request-level-20-39-plan.md`）。
- 下一步：
  1. 请求级 20–39 裁剪：块内在线行域（`complete[39]=2, raw[39]=129, complete[38]=129, raw[38]=256, …, complete[20]=2415, raw[20]=2542`），层 0–19 全宽；需把 `prefill_end_pos` 从 `llama_ssd_prefill_begin_batch` 传入图参数，并在自编 harness 中每块前调用该入口。
  2. 为 `p02-multilayer-multibatch` 构建 CUDA 版本（编译参数参考 `p01-cuda-dual-upload/build-p01-cuda/CMakeCache.txt`），验证 `-ngl 8` hybrid 路径，再与 64K flash-float 联合。

## 6. 封存

- 512：`benchmarks/wsl-baseline/p02-multilayer-multiubatch-512-20261216T182954Z-sb09H6/checkpoint.sha256`
- 600：`benchmarks/wsl-baseline/p02-multilayer-multiubatch-600-20261216T183349Z-IBHZp1/checkpoint.sha256`
- 1024：`benchmarks/wsl-baseline/p02-multilayer-multiubatch-1024-20261216T183835Z-3nuUEC/checkpoint.sha256`（61 条，SHA-256 `94b248483f2b5cf7663b0c5619e84a3c511c6c190a5fe277f773c461baeb6533`）
