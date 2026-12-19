**P01 单层 CUDA 双微批夹具通过实机验证。** 在 RTX 4070 Laptop GPU 上，四个配置都与两次独立 CUDA 调用的 F32 输出逐位一致。每个共享专家实测从 **两次读取、两次 H2D 降为各一次**；整对微批的权重读取和 H2D 均从 **14 次降到 10 次**。墙钟收益取决于配置，目标档 `2×512` 混合格式没有稳定变快。

### 实测结果

每个运行顺序取 4 轮，表中为暖态 ABBA 均值。耗时、显存均为**逐批 → 共享上传**。峰值显存统计 grouped engine 自有工作区和两个设备权重槽。

| 微批 / 格式 | Routes | CUDA 计算链 ms | 权重 DMA ms | 调用墙钟 ms | 峰值显存 MiB |
|---|---:|---:|---:|---:|---:|
| `2×256` / 全 IQ1_S | 3,072 | 2.506 → 2.614 | 0.474 → 0.311 | 4.349 → 3.991（−8.2%） | 9.57 → 11.58 |
| `2×512` / 全 IQ1_S | 6,144 | 3.275 → 3.316 | 0.478 → 0.344 | 5.806 → 5.434（−6.4%） | 11.58 → 15.60 |
| `2×256` / IQ1_S + IQ2_XXS | 3,072 | 2.522 → 2.302 | 0.506 → 0.375 | 4.305 → 3.695（−14.2%） | 9.93 → 11.94 |
| `2×512` / IQ1_S + IQ2_XXS | 6,144 | 3.071 → 3.439 | 0.509 → 0.346 | 5.492 → 5.501（+0.2%） | 11.94 → 15.96 |

四个配置都保留了 **14 条计算链**、完整 Top‑6 及原微批分块（分别 14、26 块）；热点专家消费 512 或 1,024 列。权重读量和 H2D 字节同降：全 IQ1_S `4,300,800 → 3,072,000 B`，混合格式 `4,759,552 → 3,399,680 B`。输入和路由 H2D 字节不变。全 IQ1_S `2×512`、混合 `2×256` 在正反顺序都更快；另外两档随顺序翻转。混合 `2×512` 的 host credit 等待从 `0.975 → 1.517 ms`，日志也记录了链间及 finish 等待。

### 验收与实现边界

- **精确顺序通过。** 红例交换两个共享专家的发射顺序，独立调用出现 **47,307–95,210 个 F32 元素位差**。共享模式在任何读取或 GPU 发射前拒绝合组，输出保持原值。
- **释放与故障通过。** 设备槽复用等待最后一个分片的完成事件；按 CUDA 时间戳核对覆写发生在最后读者之后。锁页 ring 按 DMA 完成事件归还 credit，实测可以早于计算完成。预留 OOM、已有上传后的 staging 短读、两条计算链发射后的中止，四档均通过清理断言，输出未发布，随后同一执行器重试逐位一致。
- **与设计报告的偏差。** 使用已有 `vram_group_compute_api` v5 和 `group_engine::compute()`，保留 `chunk=256`。v12 的单组连续分块和按读取就绪发射无法直接表达两片各自的尾块和参考顺序，所以将分片映射、顺序校验和双槽租约放在夹具内。读请求来自合成文件的缓冲 `pread`；生产 v12 worker 和 SSD ring 的双批集成仍待验证。服务图、KV、放置策略、原版树、P02 和真实权重均未改动。

### 构建、回归和交付

- 隔离树：`/home/user/ds1214-lab/p01-cuda-dual-upload`。源码改动只有 `engine/tests/ssd/test-ssd-vram-dual-upload.cpp` 和 `engine/tests/CMakeLists.txt`。
- CMake Release / Ninja / CUDA 12.9.1 / `89-real`：首轮链接命中 Debian sysroot `libm` 绝对路径，退出 `1`；隔离配置加入 `-DCMAKE_SHARED_LINKER_FLAGS=-L/usr/lib -DCMAKE_EXE_LINKER_FLAGS=-L/usr/lib` 后，`nice -n 10 cmake --build build-p01-cuda -j 4 --target test-ssd-vram-group test-ssd-vram-dual-upload` 退出 `0`。
- 所有 GPU 运行都持 `d02-cuda-factorial.lock`。新夹具 `SSD_VRAM_DUAL_UPLOAD_PASS`，退出 `0`。旧夹具首跑因 Qwen 用例选中 `0` 个 GPU 冷专家，触发 `no transient moved at a cheap GPU`，退出 `1`；固定库对照和新构建库单独复跑均通过 **190 项**、退出 `0`。旧断言未调整。
- 交付目录 `/workspace/research/benchmarks/wsl-baseline/`：`p01-cuda-dual-upload.patch`、`test-ssd-vram-dual-upload.cpp`、`p01-cuda-dual-upload.log`。补丁通过 `git apply --check --whitespace=error-all`，源码副本通过 `cmp`。

**建议推进末层精确候选**：先保持 `B=U=512`，只让已经就绪的两片共享权重上传。在生产 worker 补齐分片边界、顺序准入与事件计数，再对照有序路由、完整 logits、状态和固定追加，并用正反序 TTFT 决定是否扩到末两层。扩大计算块的 `B=1024` 单独验证。