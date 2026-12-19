**双微批共享上传已接入生产 CUDA prefill worker。** 隔离树中的新入口默认关闭，由调用者显式调用；v12 单批 ABI 和默认发射策略保持原样。四种配置均与独立 v12 调用的 F32 输出逐位一致。每对微批的专家读取和上传从 **14 次降到 10 次**，生产 worker 的三角色 H2D 调用从 **42 次降到 30 次**。

### 接入与验证

- vram-prefill-pair.h:28 声明 `run_prefill_pair()`，vram-tier.cpp:3322 实现。两片分别提交 token-major 路由、参考 GPU 发射顺序和输出。入口先验证调用者给出的并集顺序在两片上的投影，再预留并走现有 `prepare → launch → worker → finish`。顺序冲突在读取和上传前拒绝。
- vram-tier.cpp:1640 直接从两片压紧输入，vram-tier.cpp:1700 按已验证顺序发射，沿用原 worker 的 `wait/return/probe`、RAM lease、DMA 和设备双槽；vram-tier.cpp:2964 分别回填。原单批仍允许就绪专家超前；双批要求调用者按并集顺序供给 SSD credit，或按需读取。
- vram-compute-api.h 和 group-compute-adapter.cu:503 增加内部切分入口。每个专家在微批边界重新切 `chunk=256`，沿用逐块量化及同格式 gate/up 的量化操作数复用；完成事件记在两片最后一块之后。设备槽等最后读者，host credit 等 DMA。
- test-ssd-vram-dual-upload.cpp 和 vram-dual-worker-fixture.inc:179 增加 `--worker`，沿用 engine/tests/CMakeLists.txt 已注册的目标。顺序红例产生 **20,472–42,062 个 F32 元素位差**，合组被拒且零读取。预留 OOM、staging 短读、发射后中止均保留原输出并归还 credit；四种拒绝或故障随后逐批重放均逐位一致。RAM lease 混用也通过。

### 实测

RTX 4070 Laptop，暖态 ABBA，每个方向 4 轮。表中均为**逐批 → 双批**。核时间是 CUDA 专家链事件总和；峰值统计 grouped 工作区和设备权重双槽。

| 配置 | Routes | 计算链 ms | DMA ms | Staging / 链间等待 ms | 墙钟 ms | 峰值 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 全 IQ1_S `2×256` | 3,072 | 1.831 → 1.907 | 0.656 → 0.502 | 0.535 / 0.728 → 0.392 / 0.249 | 4.464 → 3.621（−18.9%） | 9.59 → 11.62 |
| 全 IQ1_S `2×512` | 6,144 | 3.585 → 3.467 | 0.767 → 0.454 | 0.622 / 0.344 → 0.457 / 0.260 | 6.420 → 5.872（−8.5%） | 11.62 → 15.68 |
| 混合 `2×256` | 3,072 | 3.001 → 3.565 | 0.644 → 0.412 | 0.613 / 0.509 → 0.442 / 0.161 | 5.526 → 5.188（−6.1%） | 9.95 → 11.98 |
| 混合 `2×512` | 6,144 | 3.871 → 3.598 | 0.745 → 0.470 | 0.668 / 0.237 → 0.464 / 0.120 | 6.801 → 5.819（−14.4%） | 11.98 → 16.04 |

热点专家覆盖 512 或 1,024 列。实际 `pread` 和权重 H2D 字节同降：全 IQ1_S `4,300,800 → 3,072,000 B`，混合 IQ1_S/IQ2_XXS `4,759,552 → 3,399,680 B`。四档本轮正反顺序均更快。读取由夹具的合成文件 `pread` 提供；回调之后的上传、计算、释放及错误回传都走生产 worker。

### 交付与下一步

- `nice -n 10 cmake --build build-p01-cuda -j 4 --target test-ssd-vram-dual-upload test-ssd-vram-group`：退出 `0`。
- 持共享锁运行 `bin/test-ssd-vram-dual-upload --worker`：退出 `0`；`bin/test-ssd-vram-group`：**190 项通过**，退出 `0`。
- 交付：累计补丁（本地记录 `/workspace/research/benchmarks/wsl-baseline/p01-cuda-dual-upload.patch`）、测试源码（本地记录 `/workspace/research/benchmarks/wsl-baseline/test-ssd-vram-dual-upload.cpp`）、worker 夹具（本地记录 `/workspace/research/benchmarks/wsl-baseline/vram-dual-worker-fixture.inc`）、构建和实测日志（本地记录 `/workspace/research/benchmarks/wsl-baseline/p01-cuda-dual-upload.log`）。补丁对固定快照通过 `git apply --check --whitespace=error-all`，两份源码副本通过 `cmp`。

**建议下一步接真实模型单末层，暂缓末两层。** 先接通服务图的双片就绪点和生产 SSD ring，使预取按已校验的顺序供给 credit，并验证顺序拒绝或中止时可端到端逐批回退。保持 `B=U=512`，用真实有序路由、完整 logits、状态和固定追加做逐位对照，再用正反序 TTFT 决定是否扩到末两层。