# 成本感知动态投机解码：控制器与离线回放

**建议：现阶段保留固定 5，先做影子评估，并用同任务的固定宽度实验标定成本。** 默认反事实里，成本策略在中文对话约快 2.2%，代码和 copy 持平，数学题约慢 5.6%。数学题最终接受率为 47.8%，且全接受与零接受交替出现；按任务名关闭草稿会错过大量高收益段。长读样本首个投机块即 EOS，只用于覆盖冷启动。

## 1. 样本与实测口径

读取 `server.log`、`telemetry.jsonl` 与 `completion.json` / `spec-score.json` / `summary.json`；摘要缺失时优先取完成响应的 `timings`，再回退日志的 `eval time`。所有样本为 `p02-spec-fast`、DSpark、UB 2048、目标 `-ngl 9`、草稿 `-ngl 1`、`-t 10`、RAM cache 11264 MiB、prefetch depth 8，固定 `n_max=n_min=5`、`p_min=0`；目录标称长度与实际 prompt token 数分别列出。以下时间是解码，不含 prefill；`predicted_n` 含首个由 prefill 采样的 token，并按引擎口径可能计入 EOS。

| 任务 / run 后缀 | prompt tokens | 结束 | Decode tokens / 秒 | tok/s | 块数 | 接受 / 提议 | partial 块 | A=0/1/2/3/4/5 的块数 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| zh-dialogue2K `49wOp6` | 117 | limit | 48 / 41.470 | 1.1575 | 12 | 30/60 (50.0%) | 9 | 5/0/0/1/3/3 |
| code2K `sGrETv` | 35 | EOS | 54 / 35.758 | 1.5102 | 12 | 41/60 (68.3%) | 6 | 1/2/1/1/1/6 |
| math2K `nom4XR` | 48 | EOS | 160 / 105.275 | 1.5198 | 46 | 110/230 (47.8%) | 33 | 11/9/4/8/1/13 |
| longread8K `Rlsdnq` | 8438 | EOS | 4 / 20.782 | 0.1925 | 1 | 2/5 (40.0%) | 1 | 0/0/1/0/0/0 |
| copy2K `dsMdSh` | 2675 | limit | 96 / 44.118 | 2.1760 | 15 | 75/75 (100%) | 0 | 0/0/0/0/0/15 |
| copy2K `tUeQuA` | 2675 | limit | 96 / 43.289 | 2.2177 | 15 | 75/75 (100%) | 0 | 0/0/0/0/0/15 |
| copy2K `hyogZZ` | 2675 | limit | 96 / 44.816 | 2.1421 | 15 | 75/75 (100%) | 0 | 0/0/0/0/0/15 |
| copy32K `DMvovU` | 33334 | limit | 96 / 59.686 | 1.6084 | 16 | 75/80 (93.8%) | 2 | 0/1/0/0/1/14 |

`proposed=draft_len=5` 对全部 132 个审计块成立；`sampled=1+A`，因此上表直方图也按顺序对应 `sampled=1…6`。`partial=1` 表示 `sampled<6`，可能是拒绝或提前 EOS（末块有典型风险）。`recomputed=1` 和 `replay_rows` 只说明进入了回滚判断：全接受命中快路径，recompute 实测通常约 0.001–0.002 ms。`sampled` 是审计时采样计数，末块需核对 stop/limit 后真正提交数。本批的引擎 token 总数减审计 sampled，依序为 6、1、4、1、6、6、6、5；引擎墙钟减审计 `step_ms` 总和依序为 4.485、0.023、1.172、0.043、3.261、3.500、3.823、3.126 秒。这些差值含普通步、首 token 口径及审计边界外间隔，回放沿用实测差值。`post_ms` 包含 recompute，不能与其相加；`step_ms` 从发起草稿到本块采样与回滚完成，采样之后的输出/flush 及步间间隔另计。

### 时间分布

下表用第 3 块起计算中位数 / 最近秩 P90（毫秒）。首两块单列，P90 在小样本下接近极值。`decode_ms` 是现有审计计时区间；32K 旧格式无该字段。

| run | 第 1 / 2 块 `step_ms` | `draft_ms` | `decode_ms` | `step_ms` | `recompute_ms` | partial 稳态 `recompute` p50 |
|---|---:|---:|---:|---:|---:|---:|
| `49wOp6` | 11206 / 3909 | 334 / 382 | 988 / 1611 | 1995 / 3088 | 306 / 1795 | 453 |
| `sGrETv` | 12252 / 3515 | 335 / 386 | 1135 / 1515 | 1733 / 2852 | 144 / 655 | 472 |
| `nom4XR` | 17985 / 4904 | 321 / 346 | 923 / 1387 | 1670 / 2489 | 300 / 748 | 404 |
| `Rlsdnq` | 20740 / — | — | — | — | — | — |
| `dsMdSh` | 12133 / 3258 | 362 / 429 | 1220 / 2193 | 1682 / 2888 | .001 / .002 | — |
| `tUeQuA` | 9475 / 4248 | 368 / 398 | 1294 / 2109 | 1724 / 2563 | .001 / .002 | — |
| `hyogZZ` | 12434 / 3697 | 367 / 411 | 1268 / 1627 | 1724 / 2065 | .001 / .001 | — |
| `DMvovU` | 16670 / 7029 | 361 / 388 | — | 2231 / 2938 | .002 / .003 | 1075 |

longread 唯一一块：draft 925 ms、decode 18032 ms、recompute 1685 ms。32K 首块 draft 640 ms、recompute 1041 ms；背景给出的 placement 约 10.9 s 和 gap 约 3.75 s 是独立审计分解，未用于回放。以 zh 为例，稳态 `draft_ms/5` 约 67 ms/提议，数学约 64 ms；两者都是平均成本，DSpark 并行草稿的边际成本需另测。

### 遥测与预测信号

- JSONL v1 观察到 `ssd.settings`、`ssd.controller.begin`、`ssd.prefill.graph`、`ssd.prefill.layer`、`ssd.place.layer`。解码选 `ev=ssd.place.layer && decode=true`，关注 `seq/epoch/token/layer/rows`、`wall_us/wait_io_us/compute_us`、`read_bytes/read_requests/demand_bytes/cache_hits/vram_hits` 等；部分事件无 `rows`，保留为未知。`(epoch,token)` 是遥测位置，验证、回滚和普通步可能共享位置或插入额外位置，不能按第 i 组直接对第 i 审计块。例：32K 有 16 审计块、20 解码位置、880 条解码 placement；code 有 12 块、12 位置、840 条。不要把 layer wall 累加到 step wall，也不要把目标 `read_bytes` 当成草稿耗时。
- 物理 demand 读量（`sum(read_bytes)/predicted_n`，十进制 GB）：copy2K 0.391–0.394，32K 0.406，zh 0.489，code 0.540，math 0.489。`demand_bytes` 为逻辑路由需求（如 copy2K 约 1.21 GB/token）。由进程销毁行累计 `prefetch.reader_bytes` / 解码 demand 估计总读放大：copy2K 1.374–1.387×、32K 1.422×、zh/code/math 1.458/1.350/1.358×。该计数未按块或阶段归属，比例只作近似，不用于成本拟合。

| run | 相邻对数 | 上一块/下一块 Pearson | 只用上一块 MAE | 截至上一块历史均值 MAE | 上一块为零后：样本数 / 下一块平均接受率 | 上一块非零后 |
|---|---:|---:|---:|---:|---|---|
| zh | 11 | +.097 | .436 | .438 | 4 / .350 | 7 / .543 |
| code | 11 | +.288 | .291 | .398 | 1 / .400 | 10 / .720 |
| math | 45 | +.192 | .373 | .371 | 11 / .418 | 34 / .494 |
| copy2K（各 run） | 14 | 常量，无定义 | 0 | 0 | 无 | 14 / 1.000 |
| copy32K | 15 | −.088 | .080 | .185 | 无 | 15 / .987 |
| longread | 0 | — | — | — | 无 | 无 |

接受率是 `A/5`。math 最后十块接受序列为 `3,3,0,0,1,0,0,0,5,3`：同一低接受窗口内也会恢复；单块预测整体弱，按 run / prompt 做留出比把块当独立样本更适合。所有宽度同为 5，全部已接受 token 的 argmax 为 483/483，全部采样为 615/615；因此二者均无宽度对照。`accepted_argmax_matched` 在本样本基本就是 A，A=0 无已接受分母，且该量发生在验证后。如需衡量可提前利用的信号，记录草稿自身置信度和真正受验证的首失败位置；在留出样本上做分位置校准。

## 2. 可在线计算的成本模型

动作是 `(mode, n)`。`mode=plain` 即 `n=0`；DSpark 取 `n∈{1,…,5}`，还要受 context、输出余量、checkpoint / recurrent 容量限制。ngram 可成为独立低成本来源，需单独统计命中率、命中后接受分布、未命中开销；当前没有同任务反事实，不加入收益表。首版 `p_min=0`，先标定宽度。`p_min` 作为所算候选的验证截断门控，或依据历史在调用草稿前缩短分配宽度，分开实验。

令 `A` 为连续接受前缀长，`S_j=P(A≥j | 当前已知信息, mode)`、`S_0=1`。远离停止边界时，正常验证每步提交 `1+min(A,n)`；1 是不匹配时由目标模型采样的 token，或全接受时的 bonus。

\[
E[C_n]=1+\sum_{j=1}^{n}S_j,\qquad
\Pr(A=j)=S_j-S_{j+1}\;(0\le j<n).
\]

如果用同一条件存活概率 `p` 近似所有位置，则 `S_j=p^j`，以及 `E[C_n]=1+p(1-p^n)/(1-p)`（`p=1` 时 `n+1`）。`EMA(A/n)` 是简单启发式，受到宽度和前缀截断影响，不直接当逐位置条件概率。成本版用位置风险集：第 `j` 个候选仅当 `K≥j` 且前 `j−1` 个均匹配时才获得一次观测。各位置指数衰减成功数 `H_j`、风险数 `N_j`；`p_j=(H_j+1.5)/(N_j+2)`，`S_j=∏_{i=1}^j p_i`。切换后未提议的位置属于删失样本，不能记成失败；线上将显式 EOS 删失与拒绝区分，末步提交数以输出口径为准。

定义 `c_v` 为目标验证一行的基础时间，`Δc_v` 为每新增候选行的边际时间，`d_0+c_d n` 为草稿准备与增量，`k_n` 为 checkpoint/编排/收尾等额外成本。`R(j+1)` 为第一次拒绝时恢复并重放 `j+1` 行的时间（实测默认是一次批量 replay；按行数分桶优于 `j` 倍单行）。令 `ε` 是控制开销。则

\[
T_0=T_{plain}+\epsilon,\qquad E[T_n]=d_0+c_d n+c_v+n\Delta c_v+k_n+\sum_{j=0}^{n-1}(S_j-S_{j+1})R(j+1)+\epsilon.
\]

如只知道一个拒绝成本 `c_r`，回滚项简化为 `(1-S_n)c_r`。策略比较 `E[C_n]/E[T_n]`，整体评估用 `sum(C)/sum(T)`。相对 plain，投机要求新增提交期望 `sum(S_j) > (E[T_n]-T_0)/T_0`；当 `p=0` 且草稿、验证增量和回滚为正，关闭必然有利。目标含验证全批、调度和回滚；即时目标是局部代理，图/缓存被改变时需比较请求端全程。临近 EOS/limit 或动作 `p_min` 提前停止时按实际候选数 `K` 和剩余预算取截断期望，空草稿计入已发生的草稿开销加 plain 成本。

**实机估计：** 每 slot 更新缓冲，按 `mode / 请求宽度 / 实际验证行数 / context bucket / cold/rebuild` 用 EWMA 或抗离群中位估计。用同机固定 `n` 扫描或小预算探索测 `D_n`、`V_{n+1}`；`Δc_v≈(V_{n+1}−V_{m+1})/(n−m)`，DSpark 的 `D_n` 同理，明显非线性时直接保留 0–5 查表。plain 用现有 `on_plain` 区间再加经相同边界测得的输出/步间开销；至少区分保持草稿 ingest 的 plain 与 `--spec-type none`（后者内存/placement 不同）。`R` 只在实际恢复和重放时更新；`step_ms-draft_ms-decode_ms-recompute_ms` 单列作残余，线上计入被新埋点覆盖的尾部。只依赖已完成的步、当前上下文桶和硬件状态；路由、缓存扰动纳入时间波动，不使用未来专家信息。

## 3. 等 token 前缀回放

脚本默认读取表中八条 run；额外路径可逐个传入，`--json` 输出完整块行、遥测汇总和动作序列。WSL 内复算：

```bash
cd /workspace/research/benchmarks/wsl-baseline
python3 -B offline-cost-aware-spec.py
python3 -B offline-cost-aware-spec.py --json
```

1. **实测锚点。** 固定 5 直接使用日志中的块 `step_ms/sample` 加引擎墙钟残差和未覆盖 token，使整条请求与 `predicted_ms/n` 对齐。只用历史观测选择下一动作；按 run 重置。首两块保护，成本历史从第 2 块初始化，此后由已执行的宽度 5 块更新。主要比较两种候选：`ema`（初值 .80、α=.30；低于 .25→0，低于 .55→2，否则 5）；`cost`（位置存活 + 分桶回滚，优势至少 8% 才离开 5；连续两次投机零接受门控后才允许选 0）。两者在连续 4 个锚点不投机后用 5 探测，跳过时不更新接受。回放中 probe 按锚点计，线上以实际 plain 步计。
2. **固定前缀反事实。** 每块 `D=draft_ms, R=recompute_ms, K=step_ms−D−R, V=min(decode_ms,K)`；32K 缺 `decode_ms` 时令 `V=K` 作为代理。`n>0` 时，`D_n=D[f+(1−f)n/5]`，`K_n=K−v·V(1−n/5)`；当 `n>A` 维持相同样本的 R，否则 R=0。`P=max(1 ms, h·(K−v·V−ckpt_ms))` 为 plain 成本。默认 `f=.75,v=.35,h=1`；这是从实测 n=5 锚定的模型，并未识别这些比例。比较所有动作时计控制预算 0.10 ms/锚点。
3. **位置对齐。** 首个虚拟步提交 `1+min(A,n)`；未覆盖的 `sampled−(1+min(A,n))` 个 token 默认以成本 P 的普通步补齐，再回到下一个实测锚点。控制器只看刚执行的首步所能观察的接受前缀；补齐期间不额外决策。相同输入位置下前 n 个草稿、目标采样、路由共享和缓存迁移是近似；真实 n 变后形成的新块与候选没有记录。另设 `β=.5` 测试后续机会较好的情形，每个补齐 token 扣减 `β·max(0,P−step_ms/sampled)`，它是一种成本插值，不模拟新位置的候选。范围不是上下界保证或统计置信区间。
4. **敏感性。** 网格 `v∈{0,.35,.65}`、`f∈{.50,.75,1}`、`h∈{.8,1,1.2}`、`β∈{0,.5}` 共 54 组；各组重新运行策略。脚本 JSON 另给 `β=0` 的 27 组。当前计时只覆盖单任务单样本（copy2K 有三次），并且含 audit 模式开销；相位与窗口对不上、随机采样、图重建和 I/O 非线性可让实机会落在这些网格之外。

| run | 固定 5 实测 ms/tok | EMA 模型 ms/tok；加速比 [54 组] | 成本策略模型 ms/tok；加速比 [54 组] |
|---|---:|---|---|
| zh `49wOp6` | 863.96 | 843.23；1.025× [0.940, 1.098] | 845.62；1.022× [0.977, 1.163] |
| code `sGrETv` | 662.18 | 669.88；0.988× [0.955, 1.014] | 662.20；1.000× [0.905, 1.047] |
| math `nom4XR` | 657.97 | 668.03；0.985× [0.862, 1.108] | 697.06；0.944× [0.938, 1.273] |
| longread `Rlsdnq` | 5195.55 | 5195.58；1.000× | 5195.58；1.000× |
| copy2K `dsMdSh` | 459.56 | 459.58；1.000× | 459.58；1.000× |
| copy2K `tUeQuA` | 450.93 | 450.94；1.000× | 450.94；1.000× |
| copy2K `hyogZZ` | 466.83 | 466.85；1.000× | 466.85；1.000× |
| copy32K `DMvovU` | 621.73 | 621.75；1.000× | 621.75；1.000× [0.678, 1.000] |

默认成本策略在 zh 只改 3 块为 n=4；math 选普通步 3 次、n=2 六次、n=3 七次、剩余 30 块保持 5。数学尾段可省掉几次空投机，但较早缩短几个本会高接受的块，且补齐成本较高。zh、math 的成本策略 `β=0` 范围分别为 `[0.977,1.153]`、`[0.938,1.236]`。32K 的低端说明宽度敏感度估错可在几乎全接受任务上造成明显退化，特别是第 2 块仍高成本而样本稀少。现有数值用于筛实验优先级；没有支持默认切换的跨任务证据。短任务前两块占比大，稳态节省对整条请求的作用更小。

## 4. 在线接入与实验门槛

**上线默认 `off`（保留原固定配置）；评估默认 `shadow`（算并记录动作，实际 5）。** 成本打分是主候选，EMA 作为对照；低接受窗口触发的短时停用优先实验。第一轮只支持 `-np 1`、DSpark、固定 `p_min=0`；先打开影子，再对校准覆盖充分的上下文桶开实验档。固定 5 作为比较动作，不在每块盲选。

```text
on_slot_reset(): reset history, timing bins, plain counter, active width
before_new_draft(physical_cap, remaining, slot):
    eligible = cap by n_max, verifier/context/recurrent safety and remaining
    baseline = min(eligible, 5)                  # 保留原首屏 / 余量 / n_min 语义
    if in-flight draft or non-steady / invalid counters: keep baseline
    if fewer than 2 warmup spec blocks or calibrated bucket unavailable: keep baseline
    if four consecutive plain steps and probe budget permits: probe baseline
    predict using position survival and timed phase tables; compare n / plain
    choose plain only after 2 observed zero-accept probes and measured plain cost
    change width only if predicted rate >= 1.08 * baseline and advantage stable
        across calibrated cost band for 2 decisions; tie -> baseline
    in shadow: record suggestion, execute baseline; in experiment: execute action
on_plain_or_spec_done(observation):
    update only actually executed cells; cap outliers in steady cost, record cold separately
    if decode errors, unpaired state, drift or holdout regression: pin baseline for request
```

以上生产门槛比回放更严格；两决策迟滞、校准区间门控/实测 plain、按实际 step 计探测属于待实机验证的附加保护，未写入收益表。温度、I/O 状态可在 run 级分桶审计；热路径每 slot 固定数组和标量，计算量至多 6 个动作、15 个回滚加权项，不增加 GPU 同步、logit 扫描、锁等待或额外 SSD I/O。控制器分配 **P99 ≤ 0.10 ms/步、累计 CPU 决策成本 ≤ 解码墙钟 0.5%**；每 16 块聚合诊断。非影子探索在校准完成后限于每 20 步至多一次额外探索，低接受段首轮 plain 最长四步；碰到限额或样本不足，先回到固定档而不在未验证动作间切换。初始阈值是实验档参数，按同机标定与留出结果调整。

### 源码位置（仅只读定位）

以下均相对 `/home/user/ds1214-lab/p02-spec-fast/engine/`：

- `tools/server/server-context.cpp:655` `server_slot::get_n_draft_max()`：保留 context/recurrent/remaining 安全 cap；`:689` `update_batch()` 在新草稿分支、调用 `common_speculative_draft()` 之前选择 width，`:725–734` 已接自适应；`:767–774` 普通路径。保持已存在草稿事务、UTF-8 首包以及空草稿回退。`n_min=5` 会拦截低档，动态实验需把允许的最小档调至 1，并把 `shadow`/固定比较动作另行锁到 5。同任务固定宽度测试 `n_min=n_max=n`；避免把余量尾步差异误当吞吐提升。
- `tools/server/server-context.cpp:3990` `update_slots()`，`:4988–4990` decode 计时、`:5098` 目标特征注入，`:5244–5252` plain 时间更新，`:5288–5405` 验证/回滚与 step 终点，`:5406–5412` 当前 `on_block` 使用 `step_ms−recompute_ms`，新评分应另计回滚、空草稿与输出成本。`:3283–3388` `recompute_speculative_prefix()` 保留全接受快路和既有 `LLAMA_SPEC_REPLAY_BATCH` 默认批量回滚。`:5421–5437` 审计字段，`:5464` 后消费真实 token；补充 request/step ID、action、实际 `K/A/commit`、stop 原因、是否实际 rewind、行数、缓存/图重建与结束时间。生产不启 `LLAMA_SPEC_AUDIT` 的逐词表 argmax 扫描（`:5333`），用轻计数。
- `common/speculative.cpp:2051–2054,2069–2070` DSpark 已计入 paired/adaptive。优先在现有 `common_speculative_adapt` (`:2729–2796`) 和 `common_speculative_draft()` (`:2506–2544`) 增加评分模式与观测，而非并行安装另一套控制器；plain 旁路时保留 paired ingest，验证重启草稿所需的特征位置。`common_speculative_state_dflash::draft()` (`:903–959`) 用 `count` 先构建 noise batch，再 `llama_decode` 和同步，之后才做 `p_min` 筛选；事后剪尾省 verifier 行，草稿 GPU 成本已发生。`:732–736` 检查模型是否有置信头；`LLAMA_SPEC_CONF_LOG` 只作标定观测。n-gram 读前缀命中后交给同一个 verifier，先做独立对照再谈按块混用。

### 后续实机（本次未执行）

1. 当前实验结束后用单实例、交错 A/B/B/A，记录温度、时钟、RAM/VRAM、读量与缓存状态。沿用已保存 `command.sh` / `settings.ssd` / 请求参数（含 seed 1234、目标 -ngl 9、UB/B 2048、线程 10、RAM cache 11264 MiB、prime 2816 MiB、草稿 GGUF、相同 sampling）。`run-real-tasks.sh` / `run-spec-eval.sh` 已支持 `DS1214_SPEC_TREE=p02-spec-fast`、`DS1214_SPEC_N_MIN`、`DS1214_SPEC_N_MAX`、`DS1214_SPEC_DRAFT_P_MIN`、`DS1214_SPEC_AUDIT`。引擎可用 `--spec-type none` 作额外控制；主要校准需加一条**草稿已加载但强制每步旁路**的臂，区分保留 ingest 的成本。先测 0、1、2、5 并加 3/4 交叉验证斜率；完整审计与轻计数分别 A/B。拟议新开关 `LLAMA_SPEC_COST_AWARE=off|shadow|on`，当前源码尚无此开关。
2. 固定长度测量与同 prompt/种子的真实任务分开。固定前缀实验量 `D_n / V_{n+1} / R_j / T_plain`，独立比较冷块、稳态、首次切形重建。随后在不同 prompt/种子上测中文、代码、数学、更多非首块 EOS 的 longread，与 2K/32K copy；按 prompt 重复至少 5 次并以 run 或成对重复为统计单位。额外记录 TTFT、总 wall、解码 ms/tok、逐 token 交付间隔 P95、草稿执行/空 draft、读量和重算；长处在何处要能由阶段计数解释。
3. 逐步试 `fixed5 → shadow → 小流量实验`。核对 target-only 与固定 5 的 greedy token IDs、EOS/stop/输出限制、recurrent KV 和草稿恢复；有差异先定位最早分歧。对非 greedy 验证保持目标 sampler/RNG 调用与分布语义。实测成本策略要在留出任务上显示稳定收益，copy 与代码目标回退容忍上限 2%（联合成对波动与 I/O 计数判断），控制开销达标；否则保留固定 5。32K 和 longread 另设 TTFT / P95 门槛，禁止以局部吞吐掩盖长尾。
