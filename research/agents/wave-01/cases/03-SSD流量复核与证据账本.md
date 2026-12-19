# 第三批：SSD 流量交叉核算与证据账本

以下是公开日志和静态演算。GB、MB 为十进制，GiB、MiB 为二进制。核对同一窗口的 `B/s = bytes/token × token/s`；要用物理盘吞吐否决一个速度，先确认是模型盘、同一阶段、同一时间窗口以及物理读计数。

## A. 1017 MXFP4 header 的专家字节基准

- [固定 catalog L40–71](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/framework/src/inferssd/app/catalog.py#L40-L71)：mrfakename 1017 Q8_0，40 路由层、384 专家/层、top‑6；gate/up/down 单 role 各 6,266,880 B，单专家合 18,800,640 B payload、18,812,928 B 对齐读。 [ggml MXFP4 定义 L215–220](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/engine/ggml/src/ggml-common.h#L215-L220) 是 32 权重每 17 B（含尺度），所以 `5120×2304÷32×17=6,266,880`，全部专家 payload `40×384×18,800,640=288,777,830,400 B`，与 catalog 一致。`219,170,559,968 + 288,777,830,400 = 507,948,390,368 B`，与 #718 的实际分片总量 507,954,227,008 B 仅差 5,836,640 B（0.00115%，主要是张量外文件字节量级；未分解 header/间隙具体占比），473 GiB 与约 508 GB 是相同容量单位换算。
- 全 miss 的 40 层 decode **路由专家**上界模型是 `240×18,812,928=4,515,102,720 B/token`；实际需乘双层 miss，再加单独的 dense spill、Engram、预读、其他 I/O 等。有效的是路由字节而非每 token 读整个 508 GB；Engram 是按行访问。
- 对 **1017 Q8_0 catalog** 的可重算情景：估算器 dense-read 由 `219,170,559,968−210,226,042,400=8,944,517,568 B≈8.330 GiB`，已超过标称 8 GiB 显存 354,582,976 B，因此这一目录行在该静态模型会走 host 侧。若假定整整 32 GiB 主存可用、仅扣 512 MiB、工作区省略，按 [routing.py L41–56](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/framework/src/inferssd/strategy/routing.py#L41-L56) 且 18,812,928 B/slot，剩余 24,878,349,888 B 可放 1322 槽（均值 33.05/层）。rank 先验 miss 约 37.35%，约 1.687 GB/token 专家读。**在这组假设下** 2.55 tok/s 就需约 4.30 GB/s 专家读；若同模式可用 SSD 服务率只有 3.3 GB/s，I/O 单项限制约 1.96 tok/s；这组计算既不是实际 4070 Laptop profile，也不是 1214/低比特 GGUF 的预测。实际机器工作区、cache 留存和路由需要另量。

## B. RTX 5090 真实成功与失败（1017 IQ2_XS）

资料：[decode-estimate-rtx5090.json L6–15、L47–79](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/docs/benchmarks/decode-estimate-rtx5090.json#L47-L79)、[4K 成功记录 L131–184](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/docs/benchmarks/decode-estimate-rtx5090.json#L131-L184)。这里是 AMD EPYC 7B13 + RTX 5090、32 GiB host 进程限制、ISTA-DASLab 1017 IQ2_XS，和 README Intel/5090 的 Q8_0 表不是同机同模型。

| 非同口径的数据项 | 4K 记录值 | 复算 |
|---|---:|---|
| SSE T128 / T256 | 140.979291 s / 153.043163 s | `128/12.063872=10.610192 tok/s` |
| 两层未命中、VRAM 命中 | 0.061361、0.735514 | 30,720 routes / 128=240；逐 token 平均约 14.73 miss |
| 前台 expert 读量 | 134.342 MiB/token | 0.140868 GB/token；全窗约 18.031 GB，摊到 decode wall 为 1.4946 GB/s；每 miss 约 9.57 MB，符合低比特专家较小的数量级，不能代入 MXFP4 常数 |
| `io_wait_ms_per_token` | 20.075 ms | 按这段等待归一化约 7.02 GB/s；它反映 wait/overlap，不是磁盘工作时间或设备实测吞吐 |
| 静态 v2 `storage_ms`, miss | 65.866 ms, 0.208546 | `v2_static=11.158848`（+5.17%）掩盖分项大误差；日志 miss 约为假设的 29.4% |

报告同列两次 4K **CUDA 图分配失败**（请求 364.76 MiB 和 145.07 MiB），一条 auto/4096×512、一条 16 GiB elastic/512×128，reserve 均零；4K 成功行是另一个 reserve 2048 MiB 的组合。因此 GPU 型号、内存和一个 decode 值不能证明 prefill 图可启动。

**机械盘旁证。** [同一收据 L536–586](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/docs/benchmarks/decode-estimate-rtx5090.json#L536-L586) 给 shared SATA HDD 的后来 profile 143.686 MB/s，同 19 输入/24 输出四次。warmup `182.318 MB/token×0.78136≈142.46 MB/s`；第三次测量 `15.249 MB/token×6.86462≈104.68 MB/s`。与 profile 数量级自洽；是引擎逻辑读估，不是独立磁盘物理计量。逻辑量跌约 12 倍而速度升约 8.79 倍，静态先验仍为 0.253 tok/s，说明不能只由磁盘型号或一次顺序读决定热缓存表现。

## C. #718 4K 超时的系统盘流量

[#718 原记录 Workload and measurements](https://github.com/wici-ai/inferssd/issues/718) 只有 **4K 这档** 的系统级平均盘读约 1.54 GB/s，属于 5400 s 截止、0 输出的不完整区间。即使暂且把该速率当作覆盖完整 5400 s，积分约 **8.316 TB**，约 16.4 倍 508 GB 文件大小。合并 prefill 一次 pass 中每 layer 的唯一专家仅取一次；按 20 encoder 层 × 384 × 18,812,928 B，单次覆盖全部也约 144.48 GB（在 40 层全部参与的换算口径下约 288.97 GB）。`ubatch=1` 取消跨 token 成组共享，发生同一专家反复读是机制上合理的；仅按 20 层 top‑6 且 4104 token 都完成的全 miss 账面上限约 **9.265 TB**。未完成进度无从确认，系统盘读计数还有其他进程、Engram、底层预读等来源，不能由 8.316 TB 反推 prompt 进度、有效路由命中或物理专家读量。不要把该 4K 盘读速率除以 512 档 prefill 或 decode tok/s。20/40 层模式的资料：[vLLM Recipes Overview](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash#overview)、[InferSSD 分组 I/O 与原生事件 L22–36](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/docs/architecture/native-observations.md#L22-L36)。

## 后续只读验收所需字段

已有记录若能提供，优先取：模型/后端标识和权重格式分布、实际 RAM/VRAM/图与 KV 工作区、模型盘 ID、同一时钟的完整 request/每 token 事件，以及前台/预读/失败/重复读取的字节与该设备物理读计数。`ssd.place.layer` 记录所选 expert、VRAM/host 命中、wall 与 wait；`ssd.prefill.graph` 是实际 `selected_ubatch`；`ssd.prefill.layer` 记录 `n_tokens` 与 `read_bytes`。若启用推测式解码，route event 对 verify 多行取并集，不能按每事件是一个 accepted token 解读。优先用这些字段做交叉核算，其次才是 OS 系统级平均值或宣传页面。
