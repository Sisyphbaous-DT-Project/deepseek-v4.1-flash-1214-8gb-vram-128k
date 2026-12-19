# DS1214 研究手记

**怎么让一块 SSD 喂饱 40 层专家？** 最初按每个 token 的读量估算，很难解释长文预填的潜力。把问题换成“这一层的几个微批总共需要多少个不同的专家”，就能把重复读取的代价算出来。接下来还有另一道题。等更多微批一起计算能省多少 I/O，会多占多少显存，又会把首字推迟多久？

这里收录了 28 篇主文档和 72 份分组研究笔记、设计稿与复核记录。保留了早期估计、失败的尝试和后来的修正。笔记中的“当前”“下一步”和命令对应各自的实验版本。**运行当前版本请用[构建说明](../BUILD.md)，核对最终算法和实测值请用[实现与实机验证](../实现与实机验证.md)。**

## 三条阅读路线

| 想研究的问题 | 从这里读 | 动手复算 |
|---|---|---|
| 合并多少个微批才划算？ | [计算依赖](26-流式推理的约束与新算法.md) → [实机日志](36-Prefill源码研发与实测门槛.md) → [非对称分组](38-非对称专家复用与自适应分组.md) | [合成网络执行顺序](prototypes/stripe.py) · [分段搜索](theory/search.py) |
| 哪些专家值得留下？ | [缓存分配](27-从跨块复用到按等待分配缓存.md) → [留出检验](30-回访证据的留出检验.md) | [复用模型](theory/reuse.py) · [历史轨迹对照](theory/trace_bridge.py) |
| 多猜一个 token 值不值？ | [普通解码的公平基线](32-单盘投机解码的守恒与决策.md) → [成本设计](benchmarks/wsl-baseline/cost-aware-spec-design.md) → [差量回滚](benchmarks/wsl-baseline/diff-rollback-design.md) | [两状态调度](speculation/adapt.py) · [验证分段](speculation/frontier.py) · [引擎决策核对](../bench/verify-cost-dp.py) |

## 不加载模型的离线复算

在仓库的 `research/` 目录执行。以下流程使用 Python 3.12 和 Node.js，Python 侧只用标准库。复算会重写本目录下的表格与页面，并在 `checkpoints/` 写入本轮校验记录。建议在新检出的工作副本执行，保留断言，不要使用 `python -O`。

```bash
python -B -X utf8 simulations/check.py
python -B -X utf8 theory/verify_round.py --full
python -B -X utf8 theory/final_check.py
python -B -X utf8 speculation/verify.py
```

第二步重建 5,279 行表格并核对计算结果。第三步读取第二步的清单，再检查 144 行留出实验。第四步重算 26,180 行投机解码结果，包括 310 组首次拒绝检查和 256 种受限策略。需要先快速检查现有表格时，可单独运行 `python -B -X utf8 theory/verify_round.py`。模拟输出依赖给定的带宽、命中率和时延假设。显卡实测见[公开实验记录](../evidence/)和[同题复跑](../comparison/)。

下载仓库后可直接在浏览器打开[性能预测](研究对照.html)、[理论策略](理论策略对照.html)和[投机解码](投机解码对照.html)。重新生成第一张页面需要 Python 的 `Markdown` 包。网络采集脚本另需 `requests`。

## 资料范围和历史依赖

- 保留原章节号和实验编号，方便交叉查阅。历史绝对路径已换成示例路径。标为“本地记录”的文件名用于定位当时的实验，日志、运行快照、机器配置和模型权重不在仓库内。部分章节的命令依赖早期分支，阅读时以章节日期为准。
- [数据目录](data/)保留权重布局摘要、张量偏移和抽样统计。[脚本](scripts/)中的下载工具会访问外部模型仓库。不要在已修改的工作区直接运行生成器，尤其是会覆盖第 19 章的 `report_tables.py`。
- [前缀暂存样本](references/qwen4/results/cross-chunk-kv-residency/artifact/)来自同一作者的 [Qwen4 固定版本](https://github.com/Sisyphbaous-DT-Project/qwen4-35b-a3b-8gb-vram-512k-146toks/tree/188a91033d5aaee3b13879f412c2ca41c4e1a707)。这组样本用于核对搬运量，未将它的速度外推为 DeepSeek 的实测速度。
- [历史全量交叉检查](scripts/verify.py)还要在 `references/qwen4/results/` 放入上述版本的完整结果目录，在 [架构核查目录](agents/wave-01/arch/) 准备两个模型版本的官方文件及旧版 InferSSD 摘录。输入清单见[复算摘要](agents/wave-03/qwen-logs/recomputed.json)、[官方材料采集脚本](agents/wave-01/arch/采集官方证据.py)和[摘录脚本](agents/wave-01/arch/固化源码证据.py)。这些外部资料仅用于历史核查，上面的四条命令不依赖它们。

## 主文档

### 从哪里开始

- [DeepSeek-V4.1-Flash-1214 笔记本研究日志](00-研究总览与进度.md)
- [01 · 研究任务、检查点与验证结果](01-最终Goal任务总账.md)
- [DeepSeek-V4.1-Flash-1214 在 8 GiB 游戏本上的本地推理](99-最终研究报告.md)

### 读盘、量化与容量估算

- [02 · 这台电脑的实测边界](02-硬件与访问实验.md)
- [03 · 从真实 GGUF 反推流量](03-架构与权重实证.md)
- [09 · 统一模拟器使用和边界](09-模型公式与复算方法.md)
- [16 · 何时牺牲精度值得，何时投机会更慢](16-量化与投机的取舍.md)
- [17 · 怎样借用 Qwen4 的成功经验，把 64K–128K 放进工程预算](17-源码优化与长上下文原型.md)
- [19 · 性能表与多目标搜索](19-预测表与配置搜索.md)
- [22 · 下一轮的可执行部署路线](22-实际部署路线图.md)
- [24 · 把 DeepInfer 的计算裁剪移植到单盘笔记本](24-DeepInfer技术移植.md)
- [25 · 多技术组合与最终选型](25-联合搜索与最终选型.md)

### 分组、缓存与错误假设

- [26 · 哪些计算可以移动，哪些依赖必须保留](26-流式推理的约束与新算法.md)
- [27 · 从连续前缀暂存到按等待分配缓存](27-从跨块复用到按等待分配缓存.md)
- [28 · 只拆最后一个冷专家，能否达到全部拆分的效果？](28-解码末专家与命中边界.md)
- [29 · 1214 单盘推理：联合研究与复算指南](29-联合研究与复算指南.md)
- [30 · 层之间同时变热时，怎样避免把偶然重合当成时间局部性](30-回访证据的留出检验.md)

### 投机解码与草稿选择

- [31 · 1214 投机解码候选和证据边界](31-MicaQuant与草稿路线核实.md)
- [32 · 让普通解码和投机解码享有相同的缓存机会](32-单盘投机解码的守恒与决策.md)
- [33 · 把 1214 单流生成推向 3–5 tok/s](33-投机解码研究报告.md)

### 实机开发与验证

- [34 · WSL 实机基线与实验记录](34-WSL实机基线与实验记录.md)
- [35 · 算法实机验证清单](35-算法实机验证清单.md)
- [36 · Prefill 源码研发与实测门槛](36-Prefill源码研发与实测门槛.md)
- [37 · Linux 原生内存预算与三级专家缓存](37-Linux内存预算与三级缓存.md)
- [38 · 非对称专家复用与自适应分组：立项论证](38-非对称专家复用与自适应分组.md)
- [39 · 高阶消融与引擎自适应选档](39-高阶消融与引擎自适应选档.md)
- [40 · P02 请求级裁剪 × P01 宽微批：可复现部署与解码 3–5 tok/s 未达分析](40-P02宽微批部署与解码瓶颈报告.md)
- [41 · 社区源码调研与可移植技术（检查点 328，2026-12-17）](41-社区源码调研与可移植技术.md)

## 设计稿与分组手记

### 预填、草稿和回滚设计

- [成本感知动态投机解码：控制器与离线回放](benchmarks/wsl-baseline/cost-aware-spec-design.md)
- [DSV4.1 投机解码：partial 块差量回滚设计](benchmarks/wsl-baseline/diff-rollback-design.md)
- [P01 Two-Layer Bootstrap Implementation Plan](plans/2026-12-16-p01-two-layer-bootstrap.md)

### 社区源码阅读

- [**交接：**已完成公开仓库和本地 InferSSD 的只读源码核对，未运行 GPU／模型实验。当前研究组没有文件写入权限，报告正文附在摘要之后，请主代理保存到 `/workspace/research/agents/community-flash-8gb.md`。](agents/community-flash-8gb.md)
- [已核对 #1626 的正文、三条评论、事件时间线、对应版本源码、草稿清单、关联 PR 和本机归档。**主代理需将下方详细报告写入 `/workspace/research/agents/community-maya-1626.md`**；本只读研究组未创建文件、未修改 `/home/user/ds1214-lab`，也未运行 GPU 或模型实验。](agents/community-maya-1626.md)
- [已完成源码考古与本地落点核对。研究组权限为只读，未写入 `/workspace/research/agents/community-siege-ladder.md`；下方「详细报告」可由主代理直接落盘。本次未运行 GPU 或模型推理，未修改本地源码。](agents/community-siege-ladder.md)
- [主代理请将下方“报告正文”写入 `/workspace/research/agents/community-strata-5922.md`（Windows 对应 `/workspace/research/agents/community-strata-5922.md`）。本研究组只读，未落盘；未运行 GPU、模型实验或构建，未改动实验树。正文之后附了可直接使用的摘要和三项复测建议。](agents/community-strata-5922.md)

### 架构、量化与硬件

- [DeepSeek-V4.1-Flash 1214 / 1017：架构与缓存审计](agents/wave-01/arch/01-架构与缓存报告.md)
- [附录：DeepSeek-V4.1-Flash-1214 路由缓存与无损投机](agents/wave-01/cache/缓存与无损投机附录.md)
- [第一批：InferSSD 公开硬件案例、失败记录与可比性](agents/wave-01/cases/01-公开硬件案例与证据.md)
- [第二批：InferSSD 估算器与启动策略源码审查](agents/wave-01/cases/02-估算策略源码审查.md)
- [第三批：SSD 流量交叉核算与证据账本](agents/wave-01/cases/03-SSD流量复核与证据账本.md)
- [InferSSD Windows 可部署性与版本审查](agents/wave-01/deploy/InferSSD-Windows-部署审查.md)
- [DeepSeek-V4.1-Flash-1214：非 InferSSD 引擎兼容性调查](agents/wave-01/engines/非InferSSD引擎兼容性报告.md)
- [Windows 笔记本 GPU 拷贝短微基准](agents/wave-01/gpu/解读.md)
- [DeepSeek-V4.1-Flash-1214 权重发行与极低位量化](agents/wave-01/weights/1214权重与极低位量化调研.md)

### 算子、估算与反例

- [InferSSD 原生 x86 点积：大于 L3 的 GEMV 微基准](agents/wave-02/cpu/native/report.zh-CN.md)
- [Ryzen 7 7745HX：WSL Arch CPU 微基准](agents/wave-02/cpu/report.zh-CN.md)
- [InferSSD Windows 部署反方审查：DeepSeek-V4.1-Flash-1214](agents/wave-02/critical/InferSSD-Windows-部署反方审查.md)
- [RTX 4070 Laptop：独立 FP16 矩阵计算短测](agents/wave-02/gemm/解读.md)
- [DeepSeek 1214 仿真 · 独立数学审计](agents/wave-02/mathcheck/report.zh-CN.md)
- [SSD 上的 MoE 推理：DeepSeek-V4.1-Flash-1214 迁移综述](agents/wave-02/papers/01-SSD-MoE中文综述.md)
- [原文参考与证据边界](agents/wave-02/papers/02-原文参考与证据边界.md)
- [IQ1_S 与 IQ2_XXS 专家下投影：小样配对检查](agents/wave-02/quantcheck/report.zh-CN.md)

### KV、重叠执行与历史复算

- [RTX 4070 Laptop：IQ1_S 压缩权重直接点积](agents/wave-03/iq-gpu/解读.md)
- [KV 原型：两段直达与选中行 gather](agents/wave-03/kv-proto/report.zh-CN.md)
- [Windows NVMe 与 CUDA 代理负载重叠短测](agents/wave-03/overlap/解读.md)
- [附录：Qwen4 146/51 日志复算与 DeepSeek 1214 迁移边界](agents/wave-03/qwen-logs/附录-Qwen日志复算.md)
- [Qwen4 / Strata 补丁迁移评估：InferSSD 发布版](agents/wave-03/qwen-patch/Qwen4补丁迁移评估.md)

### 草稿、算子与联合模型

- [DSpark 原始链接及核对位置](agents/wave-04/dspark/原始链接.md)
- [附录：DSpark 动态验证的公开实现与 SSD 并集调度](agents/wave-04/dspark/附录-DSpark动态验证与SSD并集.md)
- [第二轮反证：2560/140 尾部、8192 分组与 64K/128K 联合预算](agents/wave-04/joint-check/report.zh-CN.md)
- [DeepInfer 固定提交：部署、核心算子与 RTX 4070 Laptop 移植审查](agents/wave-04/operators/DeepInfer-算子与移植审查.md)
- [DeepSeek-V4.1-Flash-1214：衍生权重刷新与独立排序](agents/wave-04/refresh/1214刷新与独立排序.md)
- [DeepSeek-V4.1：YOCO Prefill Compaction 与 SWA Bounded Replay 源码审计](agents/wave-04/yoco/YOCO与SWA审计.md)
- [原始链接与证据锚](agents/wave-04/yoco/原始链接.md)

### 复用条件、质量与成本

- [Wave 05｜单流 Decode：抗漂移驻留、关键路径权重与预取上限](agents/wave-05/cache/report.md)
- [1214 后半层精确反向依赖闭包](agents/wave-05/closure/report.md)
- [1214 单盘 MoE 长预填充：公开先例与原创性对照](agents/wave-05/prior/report.md)
- [Wave 05 · 质量约束：在无任务标签时怎样分配精度](agents/wave-05/quality/report.md)
- [单流 SSD 精确投机解码：何时扩深、何时停、先验证什么](agents/wave-05/spec/report.md)

### 多层调度与设计审查

- [InferSSD：CPU 层 Flash Attention 放置与拷贝分析](agents/wave-06/cpu-fa-placement-analysis.md)
- [26 · 哪些计算可以移动，哪些依赖必须保留](agents/wave-06/critique/chapter26_snapshot.md)
- [26 · 哪些计算可以移动，哪些依赖必须保留](agents/wave-06/critique/chapter26_snapshot_v2.md)
- [Wave 06｜流式推理排程独立反方审查](agents/wave-06/critique/report.md)
- [第四节与 `plan`：独立反方复核](agents/wave-06/dpcheck/report.md)
- [Wave 06｜1214 前半层索引：何时能精确拒绝打分](agents/wave-06/index/report.md)
- [**P01 单层 CUDA 双微批夹具通过实机验证。** 在 RTX 4070 Laptop GPU 上，四个配置都与两次独立 CUDA 调用的 F32 输出逐位一致。每个共享专家实测从 **两次读取、两次 H2D 降为各一次**；整对微批的权重读取和 H2D 均从 **14 次降到 10 次**。墙钟收益取决于配置，目标档 `2×512` 混合格式没有稳定变快。](agents/wave-06/p01-cuda-dual-upload-report.md)
- [**双微批共享上传已接入生产 CUDA prefill worker。** 隔离树中的新入口默认关闭，由调用者显式调用；v12 单批 ABI 和默认发射策略保持原样。四种配置均与独立 v12 调用的 F32 输出逐位一致。每对微批的专家读取和上传从 **14 次降到 10 次**，生产 worker 的三角色 H2D 调用从 **42 次降到 30 次**。](agents/wave-06/p01-cuda-dual-upload-worker-report.md)
- [P01 跨微批专家复用：下一步工程路线](agents/wave-06/p01-wide-aggregation-gpu-plan.md)
- [已修复 P02 多层裁剪后在同一上下文直接追加的位差。最终 CPU 合成回归四组均为 **38/38 逐位一致**，定向 CTest **7/7 通过**，129 行边界在 Flash off/on 下均回退全宽。](agents/wave-06/p02-multilayer-fix-report.md)
- [P02 多层尾部裁剪：多微批在线后缀窗口设计（分组实验 任务说明）](agents/wave-06/p02-multilayer-multiubatch-design.md)
- [P02 多微批在线后缀裁剪（层 38–39）实现与验收报告 · 检查点 310](agents/wave-06/p02-multilayer-multiubatch-report.md)
- [已在 `/home/user/ds1214-lab/p02-multilayer-engine` 实现并构建 P02 层 38–39 裁剪原型，默认关闭。**141 行 CPU 夹具的 Prefill、最终序列快照及从快照恢复后追加均逐位一致；原上下文直接追加仍有位差，整体验收未通过。** 共享实验锁复查返回 `73` 后已停止构建和推理。](agents/wave-06/p02-multilayer-prototype-report.md)
- [InferSSD P02：YOCO 后半模型尾部裁剪源码审查](agents/wave-06/p02-multilayer-release-analysis.md)
- [P02 请求级 20–39 裁剪设计草案（主代理，2026-12-17）](agents/wave-06/p02-request-level-20-39-plan.md)
- [P02 请求级 20–39 行域裁剪：实现说明（检查点 311，512/600/1024 三档通过）](agents/wave-06/p02-request-tail-design.md)
- [P02 请求级 20–39 层行域裁剪：研发与实测报告](agents/wave-06/p02-request-tail-report.md)
- [P02 × 宽微批（U=B=1024）P01 预致实验计划](agents/wave-06/p02-ubatch-plan.md)

### 历史策略与复算

- [调度理论独立审查](agents/wave-07/check/report.md)
- [Wave 07｜Strata 自适应专家缓存与动态内存：源码状态机及同轨迹对照](agents/wave-07/legacy-cache/report.md)
- [核级异构分工与低比特融合：旧 Strata 策略的可迁移边界](agents/wave-07/legacy-core/report.md)
- [DFlash2 × Prompt/Suffix Lookup：旧版状态机、失败取证与 SSD 联合调度](agents/wave-07/legacy-draft/report.md)

### 替代路线与社区实现

- [Wave 08 专题：怎样把 MoE 推测验证的开销压到 SSD 真实路径附近](agents/wave-08/alternatives/report.md)
- [证据快表](agents/wave-08/catalog/evidence.md)
- [DeepSeek-V4.1-Flash-1214 / 1017：drafter 与 DSpark 量化查新](agents/wave-08/catalog/report.md)
- [检索清单与边界](agents/wave-08/catalog/search.md)
- [DSpark：逐轮语义、状态与草稿成本（1214 归档）](agents/wave-08/dspark/report.md)
- [Project Maya：DeepSeek 1214 / DSpark MRE 定提交源码审计](agents/wave-08/maya/report.md)
- [Maya 固定提交：关键源码索引](agents/wave-08/maya/source-evidence.md)

### 停止策略与数学核查

- [候选触发关窗，但保留本位耦合：纯数学反审查](agents/wave-09/stopping/report.md)
- [`speculation/model.py`：独立反方复算](agents/wave-09/verify/report.md)
