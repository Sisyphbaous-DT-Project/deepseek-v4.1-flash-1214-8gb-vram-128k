# P02 请求级 20–39 层行域裁剪：研发与实测报告

## 1. 目标与原理

P02 是 DeepSeek-V4.1（YOCO 式共享 KV + 滑窗）的精确后缀计算裁剪。已知请求终点 L 时，层 l≥20 只需计算位置区间 `[L-width[l], L-1]` 内的行：`complete[39]=2`、`raw[l]=complete[l]+127`、`complete[l-1]=raw[l]`（`n_swa=128`）；层 20 需对全部新输入行计算共享状态发布（主 KV、index K、压缩器），但从层 21 起只有落入尾窗的行参与计算，早于该窗口的微批层可跳过（Qw=0 时 raw-only 或直接结束）。层 39 恒 `split_shared`：共享/attention/HC 2 行 + routed FFN 1 行。索引链（源层 20/24/28/32/36）与候选块按行数后缀对齐。

开关：`INFERSSD_P02_REQUEST_LAYERS=20..39`（默认关闭，与在线 `MULTI_LAYERS` / `FINAL_QUERY` 互斥）；GPU 混合路径另需 `INFERSSD_P02_REQUEST_GPU=1` 与 `LLAMA_GRAPH_REUSE_DISABLE=1`。

## 2. CPU 验证（检查点 311，三档三臂逐位）

- 补丁 `p02-request-tail.patch`（相对固定原版，13 文件 +898/−112，SHA `b963b4af87aecb36a8e6137898a7f42959c4626cc2f28462852fddc582f7064f`）、增量 `p02-request-tail-incremental.patch`（相对检查点 310，4 文件 +209/−18，SHA `059d0d4458f1c6d849bd02dd2126c40ab38686dbc5c98748dba0e2b566449b73`）。已验证 CPU 库快照 `p02-request-tail-lib-cpu311/`。
- 三档（512/600/1024）三臂（fixed-base / request-off / request-on）8 文件逐位一致，事件 42/78/63 条与公式完全一致：
  - 512：读量 51,215,253,504→48,608,387,072 B（−5.090%），Prefill ms 74,915.1/71,276.9/67,950.4（on 对 off −4.67%）。
  - 600：79,060,738,048→75,046,998,016 B（−5.077%），ms 96,251.1/88,060.4/81,566.6（−7.37%）。
  - 1024：92,721,778,688→82,950,717,440 B（−10.538%），ms 148,854.0/148,636.0/132,083.0（−11.14%）；层 32 起裁剪，块 1 的层 36–39 整层跳过。
- 局限：CPU 路径、仅末位输出或全无输出、无中间批快照、稀疏索引与 32K+ 候选路径未实测、`Qw39=1` 边界预期非逐位。

## 3. CUDA 混合服务与 2K 检索（检查点 312）

- 树 `p02-request-hybrid` = `p02-request-tail` + `INFERSSD_P02_REQUEST_GPU=1` 放行 + 服务端修复：设置 `INFERSSD_P02_REQUEST_LAYERS` 时 `server_request_tail_host_sampling()` 关闭 backend greedy argmax 与 backend sampling、改走主机采样（否则 `params.samplers` 非空使请求裁剪静默回退全宽）。默认未设时行为不变。
- 补丁 `p02-request-hybrid.patch`（15 文件 +910/−113，SHA `254500c339f7c8c762310b4d3e80dc8d7a7df5cc57a79c5ef7ded3483f4f72ca`）、增量 `p02-request-hybrid-incremental.patch`（2 文件 +12/−2，SHA `cf4d4120a39f10ac721b5d48ffe3274b7bcf784b11754e2875f1f22822295b52`）；产物 SHA `p02-request-hybrid-cuda.sha256`；构建脚本 `build-p02-request-hybrid-cuda.sh`（仓库根 `linux-cuda` 预设；收敛 `CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES`）。
- `retrieval2048`（flash-float、ngl 8、VRAM 2048/384 槽、U=512、depth=0、无 warmup）四臂：
  - A 固定原版：183.414 GB / 67.640 s / 30.278 tok/s，47 tokens，内容 4/4。
  - B 混合树默认：184.540 GB / 68.004 s / 30.116 tok/s，48 tokens，内容 4/4。
  - D 混合树默认 + 关图复用：183.741 GB / 68.271 s / 29.998 tok/s，48 tokens，内容 4/4。
  - C 请求裁剪 + 关图复用：**142.356 GB / 53.268 s / 38.447 tok/s**，47 tokens，内容 4/4；周期 [27,31,35,40] 与公式完全一致。
  - C vs D：读量 −22.52%、时间 −21.98%、tok/s +28.17%；C vs A：−22.39% / −21.25% / +26.98%。A 与 C token 序列完全相同，B 与 D 完全相同，C 与 B/D 仅差末尾可选句点 1 token。

## 4. 8K 检索四臂（检查点 313，完成）

- A 固定原版：619.371 GB / 234,350.1 ms / 34.96 tok/s，48 tokens，内容 4/4。
- B 混合默认：620.005 GB / 234,554.1 ms / 34.93 tok/s，48 tokens，内容 4/4。
- D 混合默认+关图复用：618.772 GB / 233,899.7 ms / 35.02 tok/s，48 tokens，内容 4/4。
- C 请求裁剪：**327.800 GB / 128,607.0 ms / 63.70 tok/s**，48 tokens，内容 4/4；周期 11×20+23/27/31/35/40 与公式一致。
- C vs D：读量 −47.02%、Prefill 时间 −45.02%、tok/s +81.87%；C vs A：−47.08% / −45.12% / +82.22%；四臂文本与 token 序列逐位完全一致。层 20–39 读量降 68.0%–99.7%，层 0–19 在 ±3.6% 噪声内。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-8192-20261216T201912Z-HthIsx/`（`pair-DC.json`）。

## 5. 32K 检索 C vs D（检查点 314，输出格式待候选路径核验）

- D：2,431.578 GB / 965,783.7 ms / 33.93 tok/s，48 tokens，content_correct 4（文本含正确 QX 键值对，但结尾多一句指令）。
- C：**1,116.016 GB / 453,412.6 ms / 72.27 tok/s**，32 tokens（EOS），values_present 4/4 且顺序正确，但 `content_correct 0`（文本 `" 662141, 322526, 207855, 295046\nFinal answer: 662141|322526|207855|295046"`）。
- C vs D：Prefill 读量 −54.10%、时间 −53.05%、tok/s +113.0%；C 的 64 个 Prefill 周期层数 `[20×59, 23, 27, 31, 35, 40]` 与公式逐项一致，D 为 64×40。
- 32K 是 `n_comp > 16384` 候选块路径（层 20 源、2048 块×8；层 20–39 为 ratio=1）首次生效的长度档，此前仅在 8K（候选未启用）上验证逐 token 一致。既有固定原版 32K 两次运行也出现过两种输出格式（`… Output:` 与裸值+QX 行），但 C 的格式偏离与提前 EOS 仍需排除候选行偏移缺陷：用 `p02-request-candtest`（`DSV41_CANDIDATE_TOPK_BLOCKS=32`，阈值 256）的 CPU 副本做 request-off / request-on 逐位对照（1024 与 2418 边界）。

## 6. 候选块路径 CPU 降阈值验证（检查点 315）

- 测试树 `p02-request-candtest` = `p02-request-tail` + `DSV41_CANDIDATE_TOPK_BLOCKS` 2048→32（阈值 `n_comp>256`）+ 仅测试树 stderr 探针（`[candtest] build/pick/reader`）。
- 512（`p02-candtest-512-20261216T211335Z-OZh9Zo`）：request-off/on 8 文件逐位一致、`task_gate=true`、events 42/42。探针：块 1 层 20 `n_comp=512 n_top_k=512 nt=512`，pick 32×512 候选块，层 24/28/32/36 `cand_row=0`；request-on 层 36 行域 383 行、`cand_row=129`（`candidate_rows-nt+i0`）→ **partial 行偏移在候选路径上真实执行且逐位一致**。块 2 n_comp=1024；Decode nt=1、各读者 rows=1 cand_row=0。
- 1024（`p02-candtest-1024-20261216T210519Z-Ohsw6t`，无探针构建）：两臂 8 文件逐位一致（events 84/63；Prefill ms 148,962.8→132,096.7）。
- 低阈值 caveat：32 块=256 候选 < n_top_k=512（生产 2048×8=16384≥512），验证布线/行偏移而非生产块选择等价性。
- 32K 输出漂移归因：固定原版两次 32K 运行自身即两种输出（`…154540Z-5CMdjZ` 与 `…152316Z-FUx7um`），D 的首 token 序列与前者一致、C 与后者一致；叠加候选 CPU 逐位通过，判定不是 P02 引入的新失败模式。原生 32K+ 跨运行不确定性根因待查。
- 2418 边界逐位通过（`p02-candtest-2418-20261216T212156Z-Z79uor`，events 210/119，Prefill ms 359,043.7→271,531.4）：层 20 源 `nt=509`（起点 3）、pick 509 行；层 24/28/32/36 极窄消费者 `nt=1/5/9/13` 且 `cand_row=508/507/503/499`；块 5 370 行尾批与 Decode nt=1 全一致。首轮因 probe `cp.n_ctx=2048` 溢出失败（非算法问题），改 `max(2048,total+1)`；外层后台 shell 触及 600 s 工具超时但 probe 自行跑完，exit 标记按输出完整性补记、哈希逐文件验证通过。
- 下一步：64K C vs D 实机运行中（`P02_BASE_PORT=18430 P02_ARM_TIMEOUT=3600`，C `C-hybrid-on` 先、D `D-hybrid-off-noreuse` 后）。

## 7. 64K 检索 C vs D（检查点 316，完成）

- D（同二进制关裁剪关图复用，`cuda-retrieval65536-20261216T214837Z-oV2K1m`）：4,754.507 GB / 1,888,885.5 ms / 34.696 tok/s，33 token（EOS），content_correct 4，Decode 1.0122 tok/s / 35.076 GB；周期 128×40。
- C（请求裁剪 20–39，`cuda-retrieval65536-20261216T213258Z-XQisCk`）：**2,153.990 GB / 897,765.8 ms / 72.999 tok/s**，33 token（EOS），content_correct 4，Decode 0.9945 tok/s / 34.869 GB；周期 123×20 + 23/27/31/35/40 与公式逐项一致。
- C vs D：读量 −54.70%、Prefill 时间 −52.47%、tok/s +110.40%（2.10×）；C 与 D 的 33 token 序列与文本逐位完全一致（`" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`），且与固定原版 64K 基线 `…20261216T174503Z-2mz3NW`（1,943.3 s / 33.724 tok/s）文本一致；C vs 固定原版 −53.80% / +116.46%。
- 读量结构：Prefill 层 0–19 占 97.2%（2,093.788 GB），层 20–39 仅 60.202 GB；64K 下 Prefill 已由层 0–19 逐 token 线性主导（C 64K 72.999 vs 32K 72.27 tok/s）。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-65536-20261216T213258Z-qaMe9N/pair-DC.json`。下一步：128K C 臂已启动（`P02_BASE_PORT=18450 P02_ARM_TIMEOUT=7200`，任务 `本地作业`）。

## 8. 128K 检索 C-hybrid-on（检查点 317，首次完整跑通）

- run `cuda-retrieval131072-20261216T222118Z-x1Rew3`：`tokens_evaluated=131072`，prefill_ms=1,776,454.92 → **73.783 tok/s**；48 token（limit）Decode 0.8271 tok/s；`content_correct=4/4`（values 全对），文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046\n662141|322526|207855|322"`。
- 256 周期：251×20 + 23/27/31/35/40 与公式一致；Prefill 读量 4,216.882 GB（层 0–19 98.6%），Decode 47.508 GB；全程约 30.3 min。
- 原生固定 128K 从未在时限内完成（最长 88,605 token、~0.337 tok/s、>207 min）；C 在 128K 保持 64K 同级的 73–74 tok/s Prefill 与 4/4 内容正确。局限：128K 无同二进制 D 对照。
- 证据：`benchmarks/wsl-baseline/p02-hybrid-131072-20261216T222118Z-jUcLCn/summary-C.json`。下一步：U=B=1024 宽微批（P01 预致）实验。

## 9. P02 × 宽微批 U=B=1024（检查点 318：8K/32K/64K 完成，128K 运行中）

- 不改引擎源码，把物理微批从 512 提到 1024（`-b 1024 -ub 1024`），在同一层内对 1024 token 的路由专家并集只读一次；`smoke-cpu.sh` 检索守卫允许 `1024:1024`，脚本 `run-p02-hybrid-ubatch.sh`，验证 `summarize-p02-hybrid-single.py RUN SIZE 1024`。
- 8K（`cuda-retrieval8192-20261216T225308Z-IZXV0J`）：327.800→202.030 GB（−38.37%）、128.607→81.871 s、63.70→100.06 tok/s（+57.08%）；48 token 文本/序列与 C-512 逐位一致。
- 32K（`cuda-retrieval32768-20261216T225554Z-panACp`）：1,116.016→661.912 GB（−40.69%）、453.413→277.672 s、72.27→118.01 tok/s（+63.29%）；content 4/4。
- 64K（`cuda-retrieval65536-20261216T230144Z-PBSjOX`）：2,153.990→1,256.216 GB（−41.68%）、897.766→538.894 s、72.999→121.61 tok/s（+66.59%）；33 token 文本/序列与 C-512 逐位一致，content 4/4；GPU 峰值 5863 MiB。
- 周期公式（ub=1024）全部通过：8K `[20×5,23,31,40]`、32K `[20×29,23,31,40]`、64K `[20×61,23,31,40]`。
- 机制：读量降约 4 成、时间降约 4 成同步；仍处读盘主导。U=2048 需先算显存预算。

## 10. 128K C-1024（检查点 319）

- run `cuda-retrieval131072-20261216T231146Z-2uCRQd`（根 `p02-ub1024-131072-20261216T231145Z-Flmt5D`）：`tokens_evaluated=131072`，prefill_ms=1,101,807.5 → **118.961 tok/s**；33 token EOS（0.8244 tok/s），content 4/4，文本 `" QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046."`。
- 128 周期 `[20×125,23,31,40]` 合公式；Prefill 读量 2,462.607 GB（层 0–19 98.4%），Decode 34.404 GB；GPU 峰值 6017 MiB。
- 对比 128K C-512（1,776.45 s / 73.783 tok/s / 4,216.882 GB）：读量 −41.60%、时间 −37.98%、tok/s +61.23%。
- 汇总：64K 原版 1,943.3 s → C-512 897.8 s → C-1024 538.9 s（3.61×）；128K 首次完整（C-512 1,776.5 s → C-1024 1,101.8 s，全程 ~19.1 min）。

## 11. P02 × 宽微批 U=B=2048（检查点 320，8K–128K 完成）

- 显存峰值 5.74–6.03 GiB（桌面基线约 1.3 GiB），未 OOM；Prefill 周期公式 ub=2048 全部通过。
- 8K（`cuda-retrieval8192-20261216T233227Z-82EB6D`）：124.032 GB（较 C-512 −62.16%），54.190 s / **151.17 tok/s**；48 token 与 C-512 逐位一致，content 4/4。
- 32K（`cuda-retrieval32768-20261216T233430Z-48eyc1`）：375.821 GB（−66.33%），174.091 s / **188.22 tok/s**；content 4/4。
- 64K（`cuda-retrieval65536-20261216T233835Z-BtGyIC`）：704.892 GB（较 C-512 −67.27%、较 D −85.18%），338.875 s / **193.39 tok/s**（原版固定 5.73×）；content 4/4；28 token 文本为基线格式变体（与 U=512/1024 的 33 token 不逐位一致，四值全对）。
- 128K（`cuda-retrieval131072-20261216T234510Z-7erz8T`）：1,367.477 GB（较 C-512 −67.57%），691.414 s / **189.57 tok/s**；33 token 与 C-1024 逐位一致，content 4/4；全程 Prefill 11.5 min + 解码 42 s。
- 机制：U=2048 每层并集覆盖 2048 token，层 0–19 冷读进一步压缩；Decode（batch=1）保持 0.78–1.16 tok/s，未间接受益，64K 处略降约 0–5%。
- 下一步：评估 U=4096 的显存/图缓冲上限；整理可复现部署说明与 3–5 tok/s 解码未达的测量分析。

## 12. P02 × 宽微批 U=B=4096（检查点 321，8K–128K 完成）

- 显存峰值 8K 5765 / 32K 5920 / 64K 5958 / 128K 6986 MiB（128K 接近上限）。
- 8K（`cuda-retrieval8192-20261216T235849Z-NSLll7`）：82.364 GB（较 C-512 −74.87%），46.477 s / **176.26 tok/s**；48 token 与 C-512 逐位一致，content 4/4。
- 32K（`cuda-retrieval32768-20261217T000045Z-3K7Vb6`）：218.001 GB（−80.47%），145.616 s / **225.03 tok/s**（D 6.63×）；content 4/4。
- 64K（`cuda-retrieval65536-20261217T000417Z-zVyOWu`）：389.783 GB（−81.90%），306.547 s / **213.79 tok/s**（原版 6.34×）；33 token 与 C-512 逐位一致，content 4/4。
- 128K（`cuda-retrieval131072-20261217T001014Z-SGOflt`）：740.636 GB（−82.44%），635.748 s / **206.17 tok/s**（C-512 2.79×）；44 token EOS，content 4/4。
- 四档 Prefill 收益递减（+8.8%～+19.6% vs U=2048）；推荐默认 U=2048（安全显存），U=4096 为极限档。所有档位 content 4/4。
- 下一步：可复现部署文档 + 解码 3–5 tok/s 未达的测量分析（检查点 322）。

## 13. 2×2 消融：D-2048（P02 关）8K/32K（检查点 323）

- 8K D-2048（run `cuda-retrieval8192-20261217T002359Z-2SLuL2`）：217.778 GB（较 D-512 −64.81%），92.469 s / **88.592 tok/s**（2.53×）；48 token，content 4/4，文本与 C-512 相同；GPU 峰值未升。
- 32K D-2048（run `cuda-retrieval32768-20261217T002635Z-oRBIoD`）：809.960 GB（−66.69%），370.996 s / **88.324 tok/s**（2.60×）；48 token EOS，content 4/4，`" QX-17=… Output: …"`；GPU 峰值 5775 MiB；层 0–19 345.931 GB、层 20–39 464.029 GB。
- 2×2 合成：8K 151.17/35.02=4.32×≈2.53×1.71；32K 188.22/33.93=5.55×=2.60×2.13（精确乘性）。宽微批压低层 0–19 聚合读量、P02 裁掉层 20–39，互补且衰减很小。
- 未测：D-2048 的 64K/128K（时间成本高，按 8K/32K 乘性外推 ~2.5–2.6×）。
