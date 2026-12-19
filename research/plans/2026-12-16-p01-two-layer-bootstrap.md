# P01 Two-Layer Bootstrap Implementation Plan

**Goal:** 先验证 DSV4.1 两层重排的逐位正确性，再以同一诊断短窗验证 38+39 层聚合后专家读取量。

**Architecture:** 保持原 9/8 注意力、gate 与 shared FFN 宽度。由每批原前缀导出只读 KV 视图输入、索引张量及 HC 载荷，重放零基层 38、39 的阶段；仅聚合 routed expert payload。同一原始 allocator epoch 内计划可交换；各阶段输入载荷必须独立于调度器共享 arena。

**Tech Stack:** InferSSD/ggml、C++17、Bash、Python 3，WSL2 Arch 单序列 CPU。真权重实验使用 `/home/user/ds1214-lab/d02-cuda-factorial.lock`。

## Global Constraints

- 固定来源 `p01-dual-entry` 的 CPU 版本，先创建独立树；不覆盖冻结候选、权重、系统配置。
- 单序列、连续 `9+8`、八线程；RAM/VRAM 专家池、lookahead、预取和投机关闭；首个原型拒绝历史布局变动、跨批可见槽覆盖；保留完整 Top-6。
- 首轮实验只针对尾部两层，不改变分组宽度和其他用户限定的研究分支。
- 归档独立补丁和哈希，固定编译配置及依赖。完整模型实验串行。

### Task 1 · 冻结视图与拒绝合同

**Files:** 在隔离树新增 `engine/src/ssd/prefill-tail-view.h` 和模型外 `engine/tests/ssd/test-ssd-prefill-tail-view.cpp`；接入现有 SSD 定向 CMake 测试。视图输入采集的 owner 在 `engine/src/llama-graph.cpp` 的 DSV4 raw/comp graph inputs，测试数据的来源为 `engine/src/llama-kv-cache-dsv4.cpp:1746–1816`。

- [x] 编写模型外红测。`can_replay_first_tail_view(visible_a, writes_b, capacity, saved_epoch, current_epoch)` 接受已展开的本次首批可见 physical slot、第二批写槽、槽容量、保存/重放的布局世代，返回布尔。用 `assert(can_replay_first_tail_view({0,1,2},{3,4},8,7,7));`、`assert(!can_replay_first_tail_view({0,1,2},{2,4},8,7,7));`、`assert(!can_replay_first_tail_view({0,1,2},{3,4},8,7,8));`、`assert(!can_replay_first_tail_view({0,1,8},{3,4},8,7,7));`。两个阶段必须保持独立缓冲字节的测试可令 A/B `n_raw=8/16`，压缩索引为 `8+3`/`16+3`；复用 B 的偏移解释 A 时必须拒绝。dense mask 则确证冻结 A 在发布 B 元数据后仍保持原 F16 位模式。
- [x] 运行独立 `c++ -std=c++17 -O2 -Wall -Wextra -Werror engine/tests/ssd/test-ssd-prefill-tail-view.cpp -o build-linux-cpu/test-ssd-prefill-tail-view && build-linux-cpu/test-ssd-prefill-tail-view`。原版应不能满足冻结与拒绝合同。保留红日志。
- [x] 最小拒绝实现：在相同布局世代下将两个槽集合各复制、排序，对任何负槽或 `slot>=capacity` 返回 false；用双索引归并，一旦 `visible_a[i]==writes_b[j]` 返回 false，否则推进较小端。返回 true 后，将稠密 mask／I32 索引作为不可变独立载荷使用，保存本批 `n_raw`、padded `n_comp`、逐查询 `n_visible` 与写槽，绝不由后一批当前输入导出前一批的数值。每个分支保持原来的 dtype、形状和顺序。
- [x] 重跑定向测试，再在受管理小模型收集 raw mask／索引与写槽数据，运行无覆盖和注入覆盖两例；比较给定 slot 序列与原序执行的数据，不支持的视图形状在首次写入前拒绝。归档构建命令、红绿输出和补丁。

### Task 2 · 两层拆分，合并关闭

**Files:** `engine/src/models/{models.h,deepseek41.cpp}` 保持原计算构造器，增加显式阶段端点和 HC 交接；`engine/src/llama-context.cpp:4681–4861` 审核票据、图生存期与提交；`engine/src/ssd/prefill-handoff-tensors.h` 复用 `append/restore` 的连续字节合同。

- [ ] 红测使用受管理 DSV4.1 fixture 的 `9+8` 对照。要求原路由输出位级一致，并要求实验组确实以 `A/B 到达 38 routed 边界 → A38 FFN → B38 FFN → A39 → B39` 次序执行。仅看到原 `9+8` 成功的候选必须被拒绝。第二批推进前记录第一批的原视图；两个原批分别导出并回填第 36 层构造的 Top-K tensor；先以实际隔离小模型支持的 mask 分支测试，再跑有 I32 索引的覆盖。
- [ ] 使用阶段图持有者而不是延长 `mctx` 原有 mutable 游标寿命：全部 importer 各有独立的输入字节，绑定状态仍按原批 write slots／read shape 构建，准备计划依 allocator epoch 校验。函数边界用原 `prefill_exports` 七张量及层尾 `(l_last,pre_mix)`，切处的 routed+shared/HC 保持既有方法。禁止在同一物理槽已写入后用元数据撤销假装回到原状态。同步完成 graph 后才释放或交换 payload；错误路径复用原 P01 清理并在日志区分提交前后。
- [ ] 用现有标准 CPU preset 构建，执行 `ctest --test-dir build-linux-cpu -R 'ssd.*prefill|llama-archs' --output-on-failure` 中涉及的实际注册测试及小模型驱动。五片对照复用 `/workspace/research/benchmarks/wsl-baseline/p01-real-pair.cpp` 的固定输入和五词表位置；验收同时比 4,080 个 Top-6 槽、五行 logits、prefill/decode 状态，补一次恢复同一固定追加 token。无合并时，80 项专家读取事件须以逻辑 `(layer,position)` 配对，逐项读量相同。只有本门槛通过再执行下一任务。

### Task 3 · 开启第 38/39 层读取聚合

**Files:** 同上阶段图和既有 `build_moe_ffn_from_routes`；`/workspace/research/benchmarks/wsl-baseline/verify-p01-real-pair.py` 仅作读取与输出验收接口参考，原版冻结脚本保留，新增双层对照验证器。

- [ ] 在模型外地面真值上使用冻结的 `byte-targets.json` 覆盖三种拓扑，只改变参与合并的层。期望读事件 80→79→78；层 38/39 目标请求 `513347584`/`602976256 B`，双层总 `18160476160 B`。验证器还必须拒绝顺序、完整性、源类型、状态或任一权重位差。
- [ ] 复用原尾层聚合的 routed 段，以原 FFN 精度、后端和有序 Top-6 读当前层专家并集；保留两批 attention、FFN shared 与 HC 几何。在全 CPU 短窗验证后，再以 2K/4K/8K 对照和 CUDA 固定派送分离计算变化与在线设备选择。复用 WSL 实验锁，正反序、原版与单层臂独立归档；通过后再考虑更长原型。17 行用于位级与读量验收，性能判断使用短任务的稳定重复结果。


### Bootstrap checkpoint · CPU sink direct-retain

- [x] 托管小模型两批重排控制，按逻辑位置核对 F16/I32、读取计数、Top-6 及状态（检查点 253）。
- [x] 实现无额外内存复制的双调用读取缓冲，逐层单独申请内存；双层小模型以满、部分、零命中三档通过，保持原始批几何（检查点 254）。
- [x] 五片 17 Token 未合并控制：80 个读事件按 `(layer,position,rows)` 对照，有序权重、两份全状态、共享索引与 Engram（层 1/14）均通过（检查点 255）。
- [x] 五片开启 384 MiB 保留，80 个逻辑调用、7272→7218 个实际读请求，零基层 38/39 命中 513347584/602976256 B 目标，整网少读 151191552 B（检查点 255）。
- [ ] 标准执行入口保留可逆开关，先做原始图重新分段的准入、异常清理和跨窗口安全，再开始 2K/4K/8K 读量与吞吐重复消融。
