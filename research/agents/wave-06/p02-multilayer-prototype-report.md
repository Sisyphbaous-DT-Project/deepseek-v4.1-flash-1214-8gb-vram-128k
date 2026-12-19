已在 `/home/user/ds1214-lab/p02-multilayer-engine` 实现并构建 P02 层 38–39 裁剪原型，默认关闭。**141 行 CPU 夹具的 Prefill、最终序列快照及从快照恢复后追加均逐位一致；原上下文直接追加仍有位差，整体验收未通过。** 共享实验锁复查返回 `73` 后已停止构建和推理。

### 实现范围

- `INFERSSD_P02_MULTI_LAYERS=1` 仅准入关闭图复用的全 CPU、冷启动、位置连续的单序列单微批，且只输出末位 logits，无 embedding、层级 tap、图内 sampler 或 SSD lookahead。未准入时沿用原有路径；`INFERSSD_P02_FINAL_QUERY=1/2/3` 的原路径保留。
- 层 0–37 全宽；层 38 保留完整 Attention、FFN 归一化和路由投影，只对末 129 行执行共享专家、routed 专家及 HC 输出合并。层 39 在原物理槽写入对应绝对位置的 129 行 raw KV，继承原 Top-K 同位置列，执行末两行 Attention、两行共享 FFN 和末行 routed FFN。
- 129 行覆盖两条末尾查询的 128 行滑窗并集。提交后清除被省略的 raw 前缀元数据，防止较早的快照引用缺失槽。本轮验证的是末尾快照与向前追加；134 行保留、任意回退和跨微批裁剪未验收。

### CPU 验证

六层合成模型的最后两层均为 C1 reader，使用 8 选 6 及 `1.5` 权重缩放。141 行测试在 Flash off/on 下都确实触发裁剪：倒数第二层 Attention 保持 141 行，FFN/HC 缩至 129 行；末层 Q/KV 投影、Attention、共享 FFN、routed FFN 分别为 `129 / 129 / 2 / 2 / 1`。保留行的 HC、raw 投影、完整有序 Top-6 与缩放权重均逐位一致。

| 对照 | 逐位一致记录 | 首差 |
|---|---:|---|
| 驻留专家：全宽 vs 仅末层模式 3 | 38/38 | 无 |
| 驻留专家：全宽 vs 开启图复用后的多层回退 | 38/38 | 无 |
| 驻留专家：全宽 vs 多层 | 34/38 | 直接追加：Flash off 第 8 个 logit 起有 7/128 个位差；Flash on 第 5 个起有 16/128 个位差。均为零基下标，最大绝对差 `2.32830643654e-10`。两档追加状态首差均在字节偏移 `3444`。 |
| Q8_0 SSD：全宽 vs 多层 | 36/38 | 两档直接追加 logits 一致；追加状态首差均在字节偏移 `3444`。 |

129 行边界用例按预期回退全宽。标准 CPU Release 构建成功。首次 CTest 选择过宽，14 项中 11 项通过，3 项因相应可执行文件未构建而未运行；启动器已收窄选择并补列目标，只做了 shell 语法检查，待锁释放后复跑。

红测与修正过程已保留：旧库按预期未触发多层裁剪；首轮构建缺少 DSV4 缓存类型声明，已补齐；随后末层 Q 视图误用了原微批偏移，触发 GGML 越界断言，改为 `query_start - raw_start` 后通过宽度检查。**直接追加的首个分歧算子尚未定位。**

### 交付物

- **增量补丁**：`/workspace/research/benchmarks/wsl-baseline/p02-multilayer-prototype.patch`。以 `p02-owner-split` 为基准，正向 `git apply --check` 和隔离树反向检查均通过。SHA-256：`d29641ae661cfb18d68076cdd6254d20e87c6b4b0680307c1ecaeb66c2b1fc40`。
- **隔离树源码**：`engine/src/models/deepseek41.cpp:1175`（行域与槽）、`:1399`（准入）、`:1529` 和 `:1586`（层间裁剪）；以及 `engine/src/models/models.h`、`engine/src/llama-graph.{h,cpp}`、`engine/src/llama-context.cpp:5647`、`engine/src/llama-kv-cache-dsv4.{h,cpp}`、`engine/src/llama-kv-cache.{h,cpp}`。导出脚本为隔离树根目录的 `export-p02-multilayer-patch.sh`。
- **新增研究夹具**：`/workspace/research/benchmarks/wsl-baseline/` 下的 `p02-multilayer-parity.cpp`、`run-p02-multilayer-parity.sh`、`verify-p02-multilayer-parity.py`。原验收脚本未改。
- **产物及日志**：隔离树的 `build-linux-cpu/bin/libllama.so.0.0.0`；最终实验 `p02-multilayer-green.Tqk0Le/` 中的 `build.log`、`parity.log`、`ctest.log`、各臂张量与状态记录；旧库红测在 `p02-multilayer-red.mXzXVY/`。两棵参考树和真实权重未修改。

**下一步**：锁释放后，在 WSL 运行 `bash /workspace/research/benchmarks/wsl-baseline/run-p02-multilayer-parity.sh green`。优先比较直接追加图的 raw 物理槽、读域宽度、mask/索引次序与首个 Attention 输出，并解析状态偏移 `3444` 对应的字段。合成夹具过门槛后再排五片 CPU 实测；现有 17 行五片驱动适合回归旧模式，验证本开关需另用超过 129 行的单微批。本轮未运行五片或 GPU 推理。