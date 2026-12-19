已修复 P02 多层裁剪后在同一上下文直接追加的位差。最终 CPU 合成回归四组均为 **38/38 逐位一致**，定向 CTest **7/7 通过**，129 行边界在 Flash off/on 下均回退全宽。

### 根因与证据

旧实现提交 Prefill 时释放了 12 个过期 raw cell，保留了 `head=141`，却把 `used` 从 141 降到 129。`engine/src/llama-kv-cache.cpp:5142` 的 `find_slot()` 在 `head > used + 2 × n_tokens` 时从槽 0 重新搜索。因此追加绝对位置 141 时，全宽组写入槽 **141**，旧多层组写入槽 **0**。两组 raw 读宽均为 256，但 dense mask 的有效列和 I32 稀疏索引的遍历顺序随物理槽号改变。

两档 Flash 的第 0 层 Q/KV 投影均一致，首个采到位差的计算张量是 `attn_out-0`，差异随后传到末层。追加状态的字节偏移 `3444` 是序列化的首个 raw cell 位置字段：按物理槽顺序写出时，全宽组先写位置 **14**，旧多层组先写位置 **141**。追踪日志在 `/home/user/ds1214-lab/p02-multilayer-engine/p02-live-trace.NPugCH/`，开启追踪后的红测记录和上轮原始红测逐字节一致。

### 修复与文件

- `engine/src/llama-context.cpp:5647`、`engine/src/llama-kv-cache-dsv4.cpp:1284` 及同名 `.h`：提交时保留 raw cell 的分配元数据，由 DSV4 缓存单独记录 `raw_valid_begin`。清空、删除序列或恢复时重置有效范围。
- `engine/src/inferssd/state-dsv4.cpp:406`、`:440`、`:496`：较早的快照必须完整落在有效窗口内；整上下文保存跳过裁掉的 raw 前缀。合成夹具验证了位置 128 的旧快照仅在全宽组可保存，当前快照两组都可保存。
- 移除了上一版 `engine/src/llama-kv-cache.{cpp,h}` 的提前释放逻辑；两文件已与 `p02-owner-split` 基准逐字节核对。更新了隔离树的 `export-p02-multilayer-patch.sh`，以及研究目录下的 `p02-multilayer-parity.cpp`、`run-p02-multilayer-parity.sh`。多层开关仍默认关闭，现有 `INFERSSD_P02_FINAL_QUERY=1/2/3` 实现未改。

### 验证与交付

持共享锁运行 `P02_BUILD_JOBS=4 bash /workspace/research/benchmarks/wsl-baseline/run-p02-multilayer-parity.sh green`，退出码 **0**。`full vs multi`、`ssd-full vs ssd-multi`、`full vs final`、`full vs reuse` 均为 **38/38**，包含 Flash off/on 下的 Prefill、直接追加、快照恢复追加及对应状态。7 项 CTest 包含 DSV4.1 KV 扩容、稀疏 Flash、Engram、候选、尾部规划和查询视图。本轮按要求只运行了 CPU 合成夹具与定向 CTest。

- **运行目录**：`/home/user/ds1214-lab/p02-multilayer-engine/p02-multilayer-green.n07k31/`，含 `parity.log`、`ctest.log`、`boundary.stdout` 和各臂原始记录。
- **补丁**：`/workspace/research/benchmarks/wsl-baseline/p02-multilayer-prototype.patch`。以 `p02-owner-split` 为基准正向检查通过，隔离树反向检查通过。
- **SHA-256**：`a1419c626daa8eabafa8e0959194738d6abf52c4450f53f74e2207b2b7561462`。