# InferSSD P02：YOCO 后半模型尾部裁剪源码审查

**可裁剪性结论：可以把 20–39 层的完整 Attention／FFN 计算收缩到请求尾部，但必须分别规划三种行域：第 20 层的全长共享历史、每层私有 raw KV 的写入范围、每层实际执行 Attention／FFN 的查询范围。** 建议第一个多层原型只做 **38–39 两层**，验证缩窄一层的输出后，下一层仍能写出精确 raw KV、继承正确的 Top-K，并从原生快照恢复后逐位续算。随后扩到 32–39，再扩到 20–39。

本次只读核对两棵源码树、补丁和归档结果；没有修改文件、编译或运行实验。下文 `B/` 指固定原版 `//wsl.localhost/archlinux/home/user/ds1214-lab/inferssd-7da63328aa6d46462cc29ca2a6101402dca167dc/`，`P/` 指实验树 `//wsl.localhost/archlinux/home/user/ds1214-lab/p02-owner-split/`，`R/` 指 `/workspace/research/`。层号均从 0 开始。

## 1. 已核实的依赖结构与 2560 的定义

五片权重的归档事实与加载器的三个权重探针吻合：压缩主 KV owner 和 index K owner 都是 `2, 8, 14, 20`；检索查询源是 `2, 8, 14, 20, 24, 28, 32, 36`。加载器分别用 `attn_comp_wkv`、`indexer_attn_k`、`indexer_attn_q_b` 建立映射；缓存按前两套 owner 映射复用。见 `B/engine/src/llama-model.cpp:8291–8336`、`B/engine/src/llama-kv-cache-dsv4.cpp:1047–1128`、`R/36-Prefill源码研发与实测门槛.md:1123–1129`。

| 层 | 位置 `p` 的注意力依赖 |
|---|---|
| **20** | 本层的 `p` 行生成主 Q 和检索 Q／权重；读本层 `[max(0,p−127),p]` 的私有 raw KV；用第 20 层共享 index K 的因果可见前缀做 Top-K，读取选中的共享主 KV。长历史路径另为同一个 `p` 发布候选块。 |
| **21–23** | 私有 raw 窗和主 Q 各层独立；用第 20 层**同一个 `p`** 的 Top-K，读取第 20 层主 KV。 |
| **24 / 28 / 32 / 36** | 各自用当前层 `p` 行生成检索 Q／权重，读取第 20 层的 index K 并重选 Top-K；候选启用时使用第 20 层**同一个 `p`** 的候选块。私有 raw 窗仍各层独立。 |
| **25–27 / 29–31 / 33–35 / 37–39** | 私有 raw 窗和主 Q 各层独立；分别继承 `24 / 28 / 32 / 36` 的同位置 Top-K，读取第 20 层主 KV。 |

20–39 的压缩比均为 1，所以绝对位置 `p` 有 `p+1` 条因果可见的 C1 历史行。归档配置的 index Top-K 为 512；源码取 `min(n_comp, indexer_top_k)` 并保留每行的因果掩码。单流且 `n_comp > 2048×8` 时启用候选：层 20 按 8 行一块取块内最大分，固定保留最新可见块，再选 2048 块。后续查询源当前实现是**先算分、再屏蔽候选外条目**，因此只缩查询轴不会把历史打分轴自动缩成候选大小。见 `B/engine/src/models/deepseek41.cpp:141–143,776–842,880–956,958–1059`、`B/engine/src/models/deepseek41-candidate.h:28–61,73–96`、`B/engine/src/llama-kv-cache-dsv4.cpp:265–302`。

### “第 20 层保留完整共享历史及索引写入”对应什么

在实验树 `publish_owned_history_v41()` 中，完整的是第 20 层对**所有新位置**的 attention norm 输入和以下写入；冷启动覆盖全请求，暖接续只追加新位置：

- `full_norm → attn_comp_wkv → comp_state_kv`；`comp_state_score` 在有 gate 时走 `attn_comp_wgate`，C1 无 gate 时复用投影。压缩构造用 `state_read_idxs` 聚合，按 `state_write_pos` 做 RoPE；同时保留 RoPE 前的 `latent_pre`。见 `P/engine/src/models/deepseek41.cpp:1070–1117`。
- **共享主 KV**：`latent` 经可选 Hadamard 后，以 `inp_comp.state_write_idxs` 调用 `get_csa()->cpy_k(...)`。**共享 index K**：`latent_pre → indexer_attn_k → RMSNorm → RoPE → 可选 Hadamard`，用同一压缩写索引调用 `get_lid()->cpy_k(...)`。两处 `cpy_k` 均显式展开为图根。后半没有另存一份共享 V；注意力将 `k_all` 同时作为 K/V。见同文件 `:1119–1145,1294–1305,1336–1337`。
- **压缩器状态**：保持 restore／snapshot 图根，以及 `state_persist_src_idxs → cpy_kv/cpy_score(...state_persist_dst_idxs)`。C1 每位置闭组，没有 C2 的半组依赖，但现有图仍有状态写入；前半 C2 owners 的未闭组和恢复语义必须保留。**Top-K 和候选块是本次前向的按 query 临时张量**，与持久 index K 属于不同对象。见同文件 `:1147–1166,1245–1275` 和 `B/engine/src/llama-graph.cpp:871–888`。

### 2560 是请求尾部的对齐宽度

设 `L` 是冷请求的逻辑长度，所取矩形为 **`[max(0,L−2560), L)`**。在第 20 层全长共享历史已经准确可用的条件下，每反推一层私有 raw 窗，左边界最多再扩 127：

| 承诺的观测 | 第 20 层局部输入所需最大宽度 |
|---|---:|
| 仅请求末位 logits | `1 + 20×127 = 2541` |
| 另允许回退最多 6 行，再直接输入一个新 token | `127+6 + 19×127 = 2546` |
| 另精确保留／比较每层最后 134 个 raw 位置 | `134 + 19×127 = 2547` |

`2560 = ceil(2547/128)×128`，是归档选择的对齐矩形。134 行合同下，20、24、28、32、36、39 层的完整 Q／FFN 宽度分别是 `2420 / 1912 / 1404 / 896 / 388 / 1`；20–39 共 **24,264** 个完整层行、**26,810** 个 raw 投影行。矩形中最左侧的中间行可能缺少真实前驱，只能发布闭包内有效的结果。原版图没有 `2560` 裁剪开关；实验树已有离线行域规划器 `P/engine/src/models/dsv41-tail-plan.h:10–40`。推导与合同见 `R/24-DeepInfer技术移植.md:9–17`、`R/agents/wave-05/closure/report.md:26–53`、`R/36-Prefill源码研发与实测门槛.md:27–31,1123–1129`。

## 2. 现有末层补丁：文件与逐块机制

实验树里是已应用源码。P02-24 的实际归档名为 `router-pair.patch`，它只改 `engine/src/models/deepseek41.cpp` 的两个 hunk；完整末层功能依赖前序补丁。

| 补丁／位置 | 实际机制 |
|---|---|
| `R/benchmarks/wsl-baseline/p02-owner-query-view.patch`；`P/engine/src/models/models.h:299–318`、`P/engine/src/models/deepseek41.cpp:1070–1167,1240–1275` | 前序 owner 拆分与查询接口。抽出 `publish_owned_history_v41()`；`compressed_query_view` 将查询 mask／可见计数与写入计划分开，写入计划继续消费全宽 norm。 |
| `R/benchmarks/wsl-baseline/p02-query-columns.patch`；`P/engine/src/models/dsv41-query-view.h:10–30` | 新增按源、目标行域求偏移的 GGML view，并配套测试及构建登记。支持单流二维 F16/F32/I32；只切查询列，保留 key 轴、stride 和编码值。 |
| `P/engine/src/models/deepseek41.cpp:1346–1379,1450–1460` | `INFERSSD_P02_FINAL_QUERY=1/2/3` 选择实验档。准入锁住关闭图复用、真实文本微批、单流、因果、唯一末位输出、无 embedding/tap/图内 sampler，以及末层为压缩历史 reader、非检索源。CPU SSD 只放行模式 3 的纯 CPU Prefill，禁用 Prefill lookahead。 |
| `P/engine/src/models/deepseek41.cpp:1169–1222,1278–1343` | 模式 3 的 `wq_a → norm → wq_b → RoPE → 可选 Hadamard` 仍走原微批全宽，在 MHA 前取末两行。raw KV 投影、RoPE、`cpy_k` 全宽；继承的 I32 稀疏索引或 dense mask 同步取 query 尾部，保留原 `raw_k + comp_k` 布局。逆 RoPE 用相同的绝对位置切片。 |
| `P/engine/src/models/deepseek41.cpp:1488–1542,1564–1604` | Attention 后把 residual／comb／post／attn-pre 缩到两行，FFN norm 与共享专家走两行，routed 专家走一行。相加前再将共享专家结果与 HC 状态切到末行；已有末位 tensor 直接进 HC collapse、norm 和词表输出头。 |
| **P02-24 两个 hunk**：归档补丁 `:3–19,20–29`；已应用源码 `P/engine/src/models/deepseek41.cpp:1540–1560` | 在 `split_shared && n_gpu_layers()==0 && gate 为 F32` 下，按原精度规则用两行 `cur` 做路由投影，取末行**偏置前 logits**，经现有 `probs_in` 参数传给 `build_moe_ffn`。同一个 builder 继续做 bias、门控、Top-K、归一化、缩放和专家执行。 |

归档区分了红测与绿测。P02-21 的一行 gate 让 279/384 个末位路由 logits 出现位差，Top-6 ID 未变，但六个权重改变。P02-24 修正后，五片 CPU、8 线程、17 输入的三份 129,280 维 logits 和三份序列快照逐位一致；层 39 专家请求 `66→6`、`602,976,256→54,812,672 B`，整网 Prefill `15,254,966,272→14,706,802,688 B`（**−3.59%**）。见 `R/36-Prefill源码研发与实测门槛.md:1267–1273,1399–1426` 和 五片验收 JSON。

## 3. 多层补丁设计

建议先实现**请求级反推、原微批顺序执行**。`llama_ubatch` 继续描述整个物理批；模型 builder 在每层取该批与计划区间的交集。这样前半 Engram／C2 和第 20 层 owner 仍按原微批顺序提交，查询也保留原历史边界。首版无需把整段后半延迟到第二张图；后续若要独立调度后半或复用更宽的专家组，再单独处理跨图交接和租约。

| 文件与函数 | 设计改动 |
|---|---|
| `P/engine/src/models/dsv41-tail-plan.h:10–40` | 扩展为 `LayerRows{hidden_in, raw_write, complete, index_query}`，另存 `owner_history`、输出位置和承诺的 raw 范围。末位起反推 `raw = expand_left(complete,127) ∪ committed_raw`，上一层输出须覆盖当前层所需输入。再反推同位置候选、检索源和 tap 依赖。首版只收连续后缀；指定任意层组时，未改层要求的行也要加入反推，不能在层间把已经丢掉的行补回来。 |
| `P/engine/src/models/deepseek41.cpp` 构造函数 `:1438–1517,1564–1604` | 在每层入口给 `inpL` 和 `pre_mix` 同时携带行域。完整 hidden 为 `[n_embd,hc,|X|]`，`pre_mix` 为 `[hc,|X|]`，归一化后 `[n_embd,|X|]`。raw-only 行做到 attention norm／raw 投影即止；完整 Attention／FFN 只对 `complete` 运行。`residual/comb` 按第 2 轴、`post/attn_pre/pre_mix` 按第 1 轴对齐。输出头按“原输出位置减 վերջ层行域起点”取行；单末位可直接传末行，同时保留原 API 的输出索引映射。 |
| `P/engine/src/models/models.h:299–318`、`P/engine/src/models/deepseek41.cpp` 的 `build_attention_v41()` `:1169–1343` | 用显式 `owner_norm/write_plan`、`raw_norm/raw_pos/raw_write_ids`、`query_norm/query_pos/query_masks` 取代 `full_norm != cur` 和 1/2 行假设。层 20 先保留全批 norm 和 `publish_owned_history_v41()` 副作用；每层 private raw 用真实绝对位置做 RoPE，以同域的 I64 槽号写入。保留现有 `k_all` key 布局，先只切查询轴。无完整查询的批允许只有 owner/raw 写入，不能把空视图交给 Attention 或专家执行器。 |
| `B/engine/src/models/deepseek41.cpp` 的 `build_indexer_mask()` `:776–1059`；实验接口在 `P/engine/src/models/models.h:299–318` | 给 Top-K、候选块记录 `{绝对查询域, raw 布局标识, n_raw}`。继承和候选消费者按 `reader_abs_begin − source_abs_begin + tile_offset` 取列；同步切 `kq_visible`、压缩 mask、raw mask／raw extras。首版继续生成原检索路径的候选与 Top-K；后续才把检索查询本身缩到其消费者的并集。若 raw 布局变动，从原始 compressed ID 和本层 raw slot 重新打包 I32。 |
| `B/engine/src/llama-graph.cpp` 的 `build_moe_ffn()` `:2199–2347,2510–2629` | 复用 `probs_in` 和现有 SSD sink。只传实际执行行的 activation、`ids[K,T]`、`weights[1,K,T]`；保持原槽顺序和缩放。原型可先保留选定层中尚有准确输入的全宽 gate／共享投影，再切专家执行，在得到首差证据后逐项缩窄。无路由行不建 sink；一行专家仍属于原 Prefill 图。关闭 lookahead，后续再给提示加对应行域。 |
| `B/engine/src/llama-kv-cache-dsv4.{h,cpp}` 的 raw context，重点 `.cpp:1769–1863,2047–2074`；`B/engine/src/inferssd/state-dsv4.cpp:367–509` | 首版保留原物理槽和 key 轴；单流下 `cpy_k` 已有行数匹配的快路，可传窄 `k_cur` 和对应窄 `k_idxs`。但元数据仍一次给整批所有层登记位置。多批版本应记录各层有效范围／版本，在读 mask、snapshot 许可和提交处检查；首次实验可将范围约束为单批、只准最终快照和向前追加，并断言所有可读槽都已写入。 |
| `B/engine/src/llama-context.cpp:4520–4684,5114–5217,5433–5779`；`B/engine/tools/server/server-context.cpp:4630–4645,4851–4855` | 请求入口冻结**整个请求**的绝对结束位置和观测合同；`decode_batch()` 与 `process_ubatch()` 传实际批域和 plan，不把可变的 `prefill_batch_prefix` 当作请求端点。按原输入推进 token/KV 光标，按原输出映射提取 logits。准入失败且未提交时可回退整图；一旦已有裁剪批提交且不满足普通图读集，须从有效检查点或请求起点重放，不能直接在缺行的状态上切回普通图。 |

核心伪代码：

```cpp
// 请求级。M = 所需 logits 绝对位置；P[l] = 承诺的 raw 状态位置。
need = M;
for (l = 39; l >= first_trim_layer; --l) {
    complete[l] = need | required_full_rows[l];
    raw[l]      = P[l] | causal_window(complete[l], /*W=*/128);
    hidden[l]   = complete[l] | missing_exact_raw_inputs(raw[l]) | tap_rows[l];
    need        = hidden[l];
}
add_index_source_and_candidate_query_dependencies();  // 按同一绝对位置补输入
owner_history[20] = all_new_positions;

// 原微批顺序；每层取绝对行域与当前微批的交集。
for (l : layers) {
    if (is_owner(l))
        publish_owned_history_v41(norm(all_new_owner_rows_in_this_batch), original_write_plan);

    write_raw(l, norm(raw_rows), abs_pos(raw_rows), original_slots(raw_rows));
    if (complete_rows.empty()) continue;                 // KV 写入图根仍执行

    topk = produce_or_slice_topk(l, complete_rows, key_layout);
    h = attention_and_hc(h, complete_rows, topk);
    h = shared_and_routed_ffn_and_hc(h, complete_rows);    // 带同域 pre_mix
}
emit_original_output_rows(h);
```

## 4. 风险、反例与隐含全量假设

1. **缓存正确性是首要阻塞项。** 原版 `apply()` 按整批登记 raw 元数据，`get_k()` 再按同一物理读域取张量。若 layer 39 少写了一个下一 query 仍可见的槽，metadata 正确也可能读到旧内容。原生单序列 `state_write_until()` 保存截止位置前的 **128 个 raw 位置窗口**，外加压缩历史和 compressor 状态；它没有“每层哪些槽有效”的字段。旧 cutoff 快照还要求压缩组对齐、raw 窗现存；`seq_rm` 的后缀回退受 `n_rs_seq` 限制。134 行研究合同不能直接视为原生任意 6 行回退能力。见 `B/engine/src/llama-kv-cache-dsv4.cpp:1289–1339,1746–1783`、`B/engine/src/inferssd/state-dsv4.cpp:371–462`。物理 SWA 容量还依赖 `n_ubatch` 和 padding（`B/engine/src/llama-kv-cache-iswa.cpp:71–93`），不能拿 128 或 134 代替分配容量。
2. **稀疏索引同时依赖 query 坐标和 key 布局。** 例如 134 行合同下，层 24 的首个查询对应层 20 候选表偏移 **508**；拿窄 tile 的本地 `i0=0` 直接读候选表会取错。I32 稀疏索引又混装了原 raw 槽和加 `n_raw` 偏移的压缩槽，`-1` 有独立语义。仅切查询列可保留编码；重排 raw 后必须重建或重编码。正常 query 还须保留原因果可见数，防止跨阶段已物化的未来 key 被读到。见 `B/engine/src/models/deepseek41.cpp:925–935,958–1050`、`B/engine/ggml/src/ggml-cuda/top-k-mask.cu:154–183`、`R/36-Prefill源码研发与实测门槛.md:1125–1131`。
3. **路由是逐位置的；上下文经该位置的 Attention 表示进入路由。** `build_moe_ffn` 在 `[n_expert,T]` 上按 token 选专家，归一化沿每行的专家轴。HC 和共享 FFN 也按位置交接；少切一个 `pre_mix`／residual 轴就会让下一层同位置输入失配。前半 Engram 在层 1、14，由 token n-gram 与上一批历史生成；保留 0–19 全宽时沿用原计划。全 prompt logits、逐层 embedding、DSpark 的 37/38/39 taps、其他输出位置都需另加观测根。图内 sampler 及服务器采样应继续按原 token/output 映射推进；首版用固定追加 token 隔离 RNG、grammar 和惩罚状态。见 `B/engine/src/llama-graph.cpp:2199–2347`、`B/engine/src/models/deepseek41.cpp:243–274,291–444,1384–1388`、`B/engine/tools/server/server-context.cpp:5159–5168`。
4. **结构等价可以证明，逐位等价必须绑定内核与执行路径。** 已有反例分别落在单行 Q 投影、固定 Q/K/V 的 CPU Flash 分支、共享专家矩阵乘和 F32 gate。P02-24 的两行修复覆盖固定 CPU 构建的末层，推广时须比较 Q/K／index 分数与 tie、Top-6 顺序与权重位、CPU/GPU 专家分派及归约。若改动批宽后首差出现在某个内核，先保持该算子的参考形状或分派，再单独缩宽。见 `R/36-Prefill源码研发与实测门槛.md:1175–1208,1406–1426`；`B/engine/ggml/src/ggml-cpu/ggml-cpu.c:1426–1451`、`B/engine/ggml/src/ggml-cpu/ops.cpp:10413–10464`。

其余需要显式处理的全量假设：

| 环节 | 原版锚点与处理 |
|---|---|
| **Shape／输入** | `B/engine/src/llama-graph.cpp:960–1074,4095–4135` 以物理 `ubatch.n_tokens` 创建并填充 raw／compressed 输入。首版保留全批输入，在模型内部切视图；最后的 HC flatten 不能再用全局 `n_tokens`。 |
| **Graph workload／资源准入** | `B/engine/src/llama-context.cpp:6165–6225,6338–6390,6611–6623,6727`：DSV4.1 graph 节点预算为 `max(n_tokens*40,32*n_tensors)`，reserve 有放置保护，专家工作区仍可按整批保守预留。实际图走 `process_ubatch():4653–4684` 的真实 reserve/alloc。测试须覆盖裁剪图、原图回退和最长历史；缩行后 kernel/offload 可能换档，准入不宜当作关于行数的单调函数。 |
| **图复用／捕获** | `B/engine/src/llama-graph.h:874–937` 的复用条件比较 `n_outputs`，逐行 output 标志主要在 sampler 路径检查。`B/engine/src/llama-context.cpp:4556–4608` 还有旧图缓存；`B/engine/ggml/src/ggml-cuda/ggml-cuda.cu:4471–4538,6089–6182` 是独立 CUDA 捕获／重检。首版全 CPU 且关闭图复用；CUDA 阶段让裁剪方案、各层域、key 布局及数值分派纳入图身份或禁止复用。CPU 侧另有按实际图和线程池生成工作区计划的路径（`B/engine/ggml/src/ggml-cpu/ggml-cpu.cpp:177–219`）。 |
| **线程／SSD sink** | `B/engine/src/llama-context.cpp:7329–7373` 按图的 batched 状态选择线程池；`B/engine/src/llama-graph.cpp:2511–2629` 的 sink 张量按层局部宽度。`B/engine/ggml/src/ggml-cpu/ssd/cpu-prefill.cpp:323–416,648–674` 按实际 `ntokens×nslots` 建任务和归约。一行 routed tensor 仍应走本图的 Prefill 线程／sink 合同，不能因张量变成一行而切到 Decode。 |

## 5. 第一个原型、验收与 I/O 估算

**第一片做 38–39，先缩第 38 层 FFN，再缩第 39 层 raw 写入。** 层 0–37 全宽，层 38 raw 与 Attention 先保持全宽，层 36 的检索结果也原样生成。若层 39 仍用 P02 的末两行 Attention，其 raw 前驱最多需尾 **129** 行；于是层 38 的 FFN／HC 输出只需提供这 129 行，层 39 写对应的真实 raw 槽后，用末行 routed FFN 和末位输出头收尾。先用**单物理批宽大于 129** 的测试；17 行五片绿档适合作回归锚点，在冷启动 `W=128` 下没有足够行让第 38 层产生可观测裁剪。该原型可验证状态能否跨裁剪层传播，且无需先改层 36 检索源或第 20 层 owner。

建议按以下门槛推进：

1. **两层 CPU。** 先用有变动路由的 reader 小模型，测试窗口边界和非对齐输入；要求按绝对位置比较保留的 HC、raw、索引、Top-6 ID／权重、完整 logits、原生最终序列快照，以及直接／交叉恢复后固定追加。Flash 两档分别与自身基线对照。红测覆盖少一行 raw、同输出数但输出位置改变、错一列继承索引、提交前分配失败和提交后取消。
2. **末 8 层（32–39）。** 引入 32、36 两个查询源、组内继承和候选表偏移；层 20 全宽发布。覆盖跨原物理微批的左依赖、实际 `n_comp` 越过候选阈值、dense 与 I32 两路径。先验有效行／状态，再接回专家预算与设备放置。
3. **20–39 请求级版本。** 保持第 20 层全长共享历史写入，裁其私有 raw／查询／FFN；审计零查询微批、C2 奇数边界、故障恢复和请求完成前外部状态可见性。先固定 CPU 数值路径做 A/B，再单列 CUDA 与混合放置验收；按同一组宽、缓存预算和热状态分别计读量、TTFT、峰值。

**专家读量按每层、每个实际复用组求并集。** 令 `E[l,g]` 为层 `l` 在组 `g` 保留位置的实际 Top-6 并集，`C[l,g]` 为其中需从 SSD 读的专家；`w[l,e]` 是该专家 gate/up/down 三个文件区间各自按 4 KiB 对齐后的读取字节：

\[
B=\sum_{l,g}\sum_{e\in C[l,g]} w[l,e],
\qquad
\mathrm{降幅}=(B_\text{base}-B_\text{candidate})/B_\text{base}.
\]

同组内单专家大小近似相同、冷热标签冻结时，可用 `每层并集减少量 × 每专家字节` 再对层和组求和。只有层间并集变化与权重大小都近似相同时，才能再简化成“单层均值 × 层数”。例如末层 `66→6` 少读约 548 MB，不能用这个数直接乘 8 或 20：短窗基线的并集、长窗的专家饱和、跨批复用和动态冷热都会改变差值。

**归档中的 9–18% 有明确分母。** `R/38-非对称专家复用与自适应分组.md:5–18,90–97` 的 `17.77% / 14.56% / 9.10%`，是两条 8K 和一条 16K 轨迹在**两边均已假设后半只保留 2560 行**的前提下，把 `2048/2048` 改成 `2048/2560` 的**额外尾部合组收益**。它对应尾部前四批与末批冷专家交集的去重，不是 P02 裁剪本身的预测。实际报告应分别列出固定组宽下“只裁剪”、固定行域下“只合组”、以及联合结果，并以实测冷热和逐位验收决定能否沿用离线轨迹。