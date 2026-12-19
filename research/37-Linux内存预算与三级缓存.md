# 37 · Linux 原生内存预算与三级专家缓存

本专线与 [P01/P02](36-Prefill源码研发与实测门槛.md) 并行。优先把明确的 Linux 显式内存预算接进已有仲裁与专家缓存准入，再做 RAM/VRAM/NVMe 联合实测。源码固定 InferSSD `7da63328aa6d46462cc29ca2a6101402dca167dc`；原生基线用现有解压树，D02 改动使用独立源码副本。

## 环境与验收顺序

复核：WSL2 Arch 的 PID 1 为 `init(archlinux)`，用户 systemd `offline`，`/proc/self/cgroup` 为 `0::/`；v2 根列出 `memory` controller，当前普通用户不可写，`memory.max`、`memory.current` 和 `cgroup.type` 未出现。来宾总内存 26,673,224 KiB（25.44 GiB）、当次可用 25,823,344 KiB（24.63 GiB）、SwapFree 7 GiB。已有 `auto_budget=0 binding=unreadable` 和深度 16 全部预取 `no_slot` 见 [第 34 章](34-WSL实机基线与实验记录.md)。`0::/` 是视图证据，真实根、挂载根和可能隐藏祖先的可见性是实现前要解开的门槛。

1. 复用 `ledger` / `arbiter` / `room`，保留有限 cgroup 的原有约束及账本分配票据。显式 Linux 预算默认禁用；仅在软件预算、可观测内存约束和可信进程记账均有效时扩容。
2. 模型无关测试先覆盖有界/无界/未知、祖先层级、读取截断、越界算术、有在途承诺与缓存回收后再申请。首次完整模型对照用保守 1–2 GiB 缓存档和既有 3 GiB 来宾护栏，并观察 Windows 物理余量。记录 `VmRSS`、匿名/文件页、锁页、预留票据与引擎 cache allocation 的区别。
3. 同工作负载跑 A=无专家缓存、B=384 VRAM、C=RAM、D=RAM+384 VRAM。固定基本 CUDA 放置、微批、权重、种子和线程；首次短控后做相对长的实机轨迹。先关闭预取以辨认缓存效应，再重跑深度 16。输出、Top-6、逐层 bytes、每步等待/算时和两级命中一起核对。
4. D01×D02 策略单独切换，比较热度／近期／代价加权、排他／热点复制与容量抢占。物理带宽、任务停顿和质量均作为决策数据。P01 阶段暂存与 Decode 长期池在资源票据释放后复用，再评估 P02/P04/P06/P07 和投机资源。

两项隔离调查已启动：`分组实验`（Linux 层级与进程预算安全门）、`分组实验`（三级缓存原生机制和消融）；结论和实现切点将在下一节续写。

## D02-A · 安全门与实现切点

复核的 cgroup2 挂载为 `120 111 0:23 / /sys/fs/cgroup … - cgroup2 cgroup2 rw,nsdelegate`；`/proc/self/ns/cgroup` 的真实 nsfs inode 是 4026531835。运行内核 `6.6.114.1-microsoft-standard-WSL2`；匹配标签的微软源码 [`proc_ns.h`](https://github.com/microsoft/WSL2-Linux-Kernel/blob/linux-msft-wsl-6.6.114.1/include/linux/proc_ns.h) 定义 `PROC_CGROUP_INIT_INO=0xEFFFFFFB`（4026531835），[`kernel/cgroup/cgroup.c`](https://github.com/microsoft/WSL2-Linux-Kernel/blob/linux-msft-wsl-6.6.114.1/kernel/cgroup/cgroup.c) 将该值赋给初始 cgroup namespace。读取 PID 1 的命名空间链接返回 EACCES，证据来自自进程的初始 namespace 身份、挂载根和成员路径的交叉核对。不能把任意 `0::/` 当作系统根。

**最小实现路线。** 在 `registry.def:14–15` 开启 `host.budget_mib` 的 Linux 显式可选项；确保 Python `strategy/derive.py:933–940` 不因新增支持就自动发出该项。`cpu-sink.cpp:354–367` 已转换并传入客户端，`host/arbiter.cpp:128–164` 已遍历最紧的正预算，Linux 路径目前丢弃。把此值传到 Linux `ledger`，在 `host/ledger.h:217–271` 采集约束处合并；在已有原子锁和 ticket 路径授权。`host/expert-cache.h:558–566,1088–1102` 继续消费经核验的 envelope。采用三态：有限、证实无界、未知。有限祖先全部可见时保留原有限约束；正预算加 RSS 条件；默认 0 留用原路径。证据需要 `statfs` 的 proc/nsfs/cgroup2、初始 cgroup namespace、v2 成员路径与 `/proc/self/mountinfo` 根视图的一致性，拒绝模糊或格式非法的输入。仅实际根允许缺少根组专用控制文件；非根有限祖先必须可正确读取 `max/current/stat`。用模型无关注入测试先校验这些规则，将 cgroup namespace / 挂载技术验证做独立小补丁，随后再接入预算采样与准入。

**口径。** 先支持 CPU／独显。进程项 `B-RSS-进程余量`，系统项 `MemAvailable-系统余量-现有 Prefill 页 hold`，每个有限 cgroup 保持当前带其合法页回收修正的算法，取各有效项最小值，并统一扣本次请求和已发未结的 ticket。`/proc/self/statm` 第 2 字段为驻留页，乘验证的页大小 4096；`VmRSS/smaps_rollup` 用于相互核对，保留匿名／文件／锁页分项。RSS 已含现有已驻留缓存，不再减相同字节或累计提交量；在 first-touch 到 commit 同时出现在 RSS 和未结票据的短窗口保留保守重扣，提交后自然消失。OS 采样失败令正预算下的可选增长收紧，需核实 `room.h` 对 unreadable 视为不绑定的旧语义，并让自动设容与票据判定一致。可选与硬期限支出分别验证；软件预算作进程内部准入，内核环境保留原有压力和换页监测。

**测试边界。** 复用带注入读取器的 `ssd_host_arbiter`，先覆盖无预算兼容、已知根/有限祖先/未知根、各项可独立绑定、单字节拒绝、读取截断和溢出，以及两个客户端同时申请时总预算一致。自主回收不按释放请求直接授信；回收后重新采样。WSL 实机先核对 root proof 与 OS floor 各项日志，然后 1 GiB 冷档，避免让 16K 原生基线与内存实验同时运行。

## D02-B · 缓存独立容量和三级策略

已确认 `ssd_cpu_sink_cache_configure` 有硬载荷字节预算、层优先级和每层槽上限；`0` 可关该缓存，`UINT64_MAX` 为自动预算。应用层目前只传自动值，`--cache-ram 0` 控制的是服务端提示缓存。源锚：`engine/src/ssd/cpu-runtime.h:108–121,170–202`；`engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:5525–5569,5644–5677`；`engine/ggml/src/ggml-ssd/host/expert-cache.h:409–450,1074–1226`。独立公开 `host.cache_max_mib` 可在预算已经生效后复用该接口，需保持自动、显式 0 和正整数三个口径相互区分。

原生路径已实现 CUDA 先命中、RAM 再命中；非驻留按专家热度、近期占用、VRAM 重复备份与租约状态准入或淘汰，剩余请求走 NVMe 环。当前 RAM `count_decay2` 半衰期 16 步，CUDA 64 步及实测代价参考；调度已支持阶段退让和有限回收。D01 首个候选只改变合格受害者同值/近同值之间的选择：上一真实位置的入队专家共享相同逻辑时间，统一在该层成功 drain 后记账；按相对下一层存储服务的实际暴露等待差计价值，扣迁移与回收成本，再除以字节。对冷数据的收益用层级关键路径校准，GPU 命中率和缓存字节用于解释，不代替请求时间。参照 `host/expert-cache.h:1248–1410,2123–2147`、`gpu/vram-slot-table.h:363–481`、`ggml-cuda/ssd/vram-tier.cpp:3235–3269`。

已有 8K 轨迹的选择序 LRU，四槽/层约 1.12 GiB，固定记录中的 GPU 命中，续写/检索冷启动各少读 9.37%/13.19%；六槽约 1.68 GiB，13.08%/17.94%。六槽中途模拟丢弃老半池仍约 12.87%/17.91%，该模拟用于选择压力测试规模。首个实机 2×2 正交实验是 RAM 0/固定小池与 VRAM 0/384，匹配主机预算、逻辑批和微批、张量放置、真实输入与输出约束，记录 VRAM 基础预算、最终槽数和峰显存。建议用四槽/层等效 payload 起步，决策看实际记录。D01 第二组正交实验固定 384 VRAM，并以“原生/候选准入 × 无 RAM/小 RAM”分别对照。每组先短样本定位分歧，再放大到真实长文、续写、检索、代码，包含冷启动、恢复追加和压力后重新热身。

运行时保留 `ssd.place.layer` 的 `vram_hit/cache_hit`、实际 `read_bytes`、请求、等待和算时，另计异步预取／lookahead 读量、热点上传和回收，不把候选计为命中。`[ssd_cpu_sink_cache]` 用容量、已映射、已触页、有效、已回收和 refault 的差分辨别实际内存。`[ssd_vram_tier]` 与 `[ssd_vram_demote]` 分开核验设备驻留、上传和降级。教师强制按相同 token 检查全 logits、路由和状态后再比较生成；改变 CPU/GPU 归并时追踪首处分叉。计分报告 TTFT、后半 Decode、P50/P95、每最终输出读量和实际缓存占用；按固定任务比、固定输出比；以四臂 `D11−D10−D01+D00` 的时间交互量以及组合对更强单项的边际收益两条口径报告。压力只用有界夹具或已有实机安全余量。

### 真实进程的交叉检查

16K 原版服务运行期间的只读采样同样显示 `cgroup:[4026531835]`、成员 `0::/`，cgroup2 根挂载 `/` 到 `/sys/fs/cgroup`。该帧 `VmRSS=6,383,968 KiB`、`RssAnon=991,504 KiB`、`RssFile=5,247,056 KiB`、`RssShmem=145,408 KiB`，`VmSwap=0`、`VmLck=0`。以此样本校准正预算的保守起点；配合页级缺页、引擎分配票据和设备侧监测解释余量变化。

### D02-A0 · cgroup v2 层级可见性验证器

隔离树 `/home/user/ds1214-lab/d02-linux-budget` 由固定归档解出。补丁（本地记录 `benchmarks/wsl-baseline/d02-cgroup-view.patch`） SHA-256 `a827e5151e936840c9a012313b2c21271de943dfab7d5218d9c53b85a25933fc`，对固定原树 `git apply --check` 通过。`cgroup-view-linux.h` 在文件系统身份经过校验的前提下，结合初始 namespace inode、单一 v2 进程成员行、cgroup 真根挂载、设备号及挂载遮蔽检查，返回可解析的完整 v2 路径；对非初始命名空间、混合成员关系、路径异常、子树或重复／嵌套挂载拒绝。它解决的是拓扑证明，成员路径下各级资源限额仍由后续 ledger 读取。

构建与本机测试日志（本地记录 `benchmarks/wsl-baseline/d02-cgroup-view-20261215T162531Z.log`）：独立 C++17 ASan/UBSan、本机只读探针、CTest `ssd_host_arbiter` 与 `ssd_linux_cgroup_view` 均通过。本机由 `statfs` 和 `stat` 验证 proc/nsfs/cgroup2，探针实际输出 `LIVE_ROOT namespace=4026531835 device=0:23 scope=/`。下一段把生产只读探针、有限祖先遍历、RSS 预算与现有入账逻辑整合，先过同一 `ssd_host_arbiter` 的注入单测再开实机。


### D02-A1 · Linux 显式 RSS 余量接入仲裁器

在隔离 `d02-linux-budget` 中将 `client_config.budget_bytes` 的最小正值接入 Linux ledger，复用既有 mutex 和进程级分配票据。正预算只支持 CPU／独显。读取实际页大小和 `/proc/self/statm` 驻留页，把 `B−RSS−pending−request−reserve` 作为可选增长约束，再与各有限祖先限额、系统可用内存折叠；硬准入用同一批观测但不扣软预留。已有预算 `0` 走原路径。正预算时，实际视图必须经 A0 校验；有限祖先无法读取、RSS 无法识别时不发新增票据。只有系统样本缺失时，保留已核验的硬限，但关闭可选缓存增长。发布的 Prefill 文件页预留仍从 cgroup/system 计，RSS envelope 不重复扣同一预留。读取超过 1 MiB 的输入拒绝，避免把截断挂载表当完整证据。

可审补丁（本地记录 `benchmarks/wsl-baseline/d02-linux-explicit-ledger.patch`） SHA-256 `10993714f21ecc6a29f4a8ec25f58b5b9e9bcf54ceb454102e33a3a619871079`，与 `d02-cgroup-view.patch` 在固定归档原树一起通过 `git apply --check`。RED（本地记录 `benchmarks/wsl-baseline/d02-linux-explicit-red-20261215T163236Z.log`） 在原逻辑下为 `explicit budget did not enable the verified root`；最终验证（本地记录 `benchmarks/wsl-baseline/d02-linux-explicit-verified-20261215T163409Z.log`） 为 CTest 2/2、真实 WSL 根探针及 `test-ssd-host-arbiter --linux-explicit-budget` 通过。专项以真实挂载身份加注入资源文件覆盖根、切换到有有限父组的子组、预算最小值、跨客户在途票据、单字节越界、坏 limit/RSS/拓扑和系统观测失效；未创建真实子 cgroup 或施加内存压力。初次夹具误重配已经启用的 client，改为独立零预算 client 后才观察到预期 RED。

后续公开配置前，补查 descriptor 在进程动态迁移、同名组重建和挂载变化下的观测一致性，并量出每次严格重读挂载证据的开销。Linux 设置仍需接入 registry 并验证 Python 规划器不自动发出；限定 cache payload 后再做真实短请求、压力回退及四臂对照。当前没有真实模型的 Linux RAM 缓存成绩。


### D02-A2 · 读取时效与重复采样开销

两个 RED 和原采样基线（本地记录 `benchmarks/wsl-baseline/d02-sampling-red-20261215T163515Z.log`）确认：以原位重命名替换文件后缓存描述符还会返回旧内容；注入在祖先遍历时迁移的进程，该轮仍可发布旧成员路径的限额。正预算路径现在重新打开当次文件，并在发布软／硬额度前复读当前成员路径；不一致时放弃本轮观察。默认零预算路径仍用原描述符读取。第二次读取用于检测一次采样横跨明显变动；用户态采样不是内核事务，无法排除任意变动与恢复的竞态，实际有限上限仍由内核独立执行。

最终验证日志（本地记录 `benchmarks/wsl-baseline/d02-sampling-verified-20261215T163549Z.log`）：两项 CTest、真实 WSL 根、文件更换、模拟成员迁移和正预算夹具均通过。原位替换测试仅在进程自身的临时普通文件进行；成员迁移通过注入验证。每档丢弃 64 次预热后，256 次真实直接 `ledger.measure(1, full_boost)` 的中位数／P95（µs）：默认读 **9.9/11.0**、严格读 **74.0/80.8**；默认全 boost **47.9/52.7**、严格全 boost **135.0/149.6**。在每 token 增加 80 次全 boost 采样的场景下，中位额外开销约 7.0 ms；实际有效调用次数与端到端代价等真机 RAM 缓存开启后校准。此处无需为了尚未显现的吞吐瓶颈减少检查频率。

累计补丁（本地记录 `benchmarks/wsl-baseline/d02-linux-current-ledger.patch`） SHA-256 `afe84771cc23243b5b516c40d679b90d5a622448a4c49426ab9ca296990900af`，和 A0 一起在固定归档通过 `git apply --check`；该累计补丁替代 A1 文件，不与 A1 叠加。下一阶段接入 Linux 显式设置和独立 RAM 载荷上限，然后给真实 DeepSeek 运行做冷档与小池对照。


### D02-A3 · Linux 显式设置与载荷上限

`host.budget_mib` 现在在 Linux 设置文件和 CLI 可读，正数表示 A2 中的显式进程 RSS 约束，零值维持 cgroup-only 路径。Python 规划不把 Linux runtime memory budget 自动转为这个键。Linux 专属 `host.cache_max_bytes = auto | 0 | n` 复用原 RAM expert-cache 容量 ABI：默认 `auto` 自适应，`0` 禁用，正整数字节给独立的载荷上限。使用字节以保持现有有符号语义之外的 `auto` 双端类型与 64 位精确传递；`UINT64_MAX` 保留为内部自动档。此配置独立于 HTTP prompt cache 和 GPU 容量。

源码补丁（本地记录 `benchmarks/wsl-baseline/d02-linux-budget-settings.patch`） SHA-256 `e298d852a5d7df554315c6230ba888ada97c73f9629ad9b08fc42278351a0dde`，与 A0、A2 通过固定归档上的 `git apply --check`。RED（本地记录 `benchmarks/wsl-baseline/d02-config-red-20261215T163723Z.log`） 为旧 Linux registry 拒绝正预算和载荷设置。当前原生（本地记录 `benchmarks/wsl-baseline/d02-config-native-20261215T163927Z.log`） 3/3 含拓扑、仲裁、settings/telemetry，两组 WSL 专项通过；Python 与双端契约（本地记录 `benchmarks/wsl-baseline/d02-config-contract-20261215T163839Z.log`） 128/128，含 Linux 规划器有运行时预算时仍不自动发键、两端一致的 schema 和默认/显式零/有限值。既有 smoke 启动器增加受控 `d02-linux-budget` CPU 变体：仅预先核对 12 GiB 来宾可用、12,288 MiB 进程预算，载荷仅 0 或 1280 MiB，确保没有其他 `inferssd-server`，以原有护栏监视模型运行。首组将用相同 17→64 请求、固定原线程、原放置与 `prefetch.depth=0` 对比。

策略合并和启动契约（本地记录 `benchmarks/wsl-baseline/d02-config-launch-20261215T163937Z.log`） 161/161；CPU 服务端构建（本地记录 `benchmarks/wsl-baseline/d02-config-build-20261215T163839Z.log`） 完成，真服务端 schema（本地记录 `benchmarks/wsl-baseline/d02-server-contract-20261215T164148Z.log`） 与打包 Python 资源一致。CPU 服务端 SHA `49aa899a785befe23dc6d8ab28836fa0788934d81a5cc271b2c9adc45cc797aa`；配套 `libllama.so.0` SHA `e52e6b57e64e4457ed2cf6955e9b31ccd758c87bb39048d30092632c598f5939`。

### D02-B0 · 首次在 Linux 启用 RAM 专家缓存运行完整五片 1214

相同候选 CPU 服务端、物理内存足够、`host.budget_mib=12288`、`host.headroom_mib=8192`、8 线程、128 批、关闭 GPU 专家层和预读；先缓存 0，再缓存 1280 MiB。用原短续写 17→64、greedy、固定输入，冷进程配对。启动时预算与载荷设置出现在 `[ssd.settings]` 和 CPU sink 生效日志。原始对照启动记录（本地记录 `benchmarks/wsl-baseline/d02-cpu-pair-20261215T164158Z.log`）保留两目录配置和响应。验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-cpu-pair.py`）与验收 JSON（本地记录 `benchmarks/wsl-baseline/d02-cpu-pair-20261215T164158Z-verified.json`）核对了两端 64 token IDs、文本和 63×40 条有序 Top-6；关缓存遥测不写 token label，按每个前向的完整 0–39 层顺序配对，开缓存的绝对位置另验证 17–79。未以这些指标替代全 logits 比对。

| 缓存 | Decode tok/s | Decode 专家读 GB | 各步累计等盘中位 ms | 请求墙钟 s | 峰 RSS GiB |
|---|---:|---:|---:|---:|---:|
| 关闭 | 1.238 | 113.616 | 469.6 | 57.232 | 6.367 |
| 1280 MiB cap | 1.632 | 78.824 | 297.2 | 44.648 | 7.602 |

缓存峰值 `1,341,849,600` B，4,655 次真实 RAM 命中；专家读少 30.62%，该配对 Decode 吞吐提高 31.86%，无读取失败、fallback 或进程换页；来宾最少可用约 23.20 GiB，服务已退出。Windows 端整个机器用量未在此对照测量，`resources.tsv` 保存 WSL 读数；遥测专家读与进程 IO 累计分开。下一轮在同一 D02 候选上构建 CUDA，先测 0/1280 MiB RAM × 0/384 VRAM 同放置的四臂、再反序和留出更多任务，最后验证预取候选是否可由 `no_slot` 恢复发出并产生净收益。

### D02-B1 · CUDA 四臂预注册

同候选 CUDA 构建、12 GiB 进程上限，固定 GPU 常规层数 8、上下文 2048、`U=B=128`、线程 8、0 预读。方案码第 1 位为 RAM 0/1280 MiB，第 2 位为 GPU 专家池 0/2 GiB 基座（最大 384 槽、保留 1024 MiB）；不把弹性增长后的实际池字节误报为 2 GiB 硬上限。`CUDA0` 起跑前至少 6400 MiB 可用、Linux 可用至少 12 GiB，推理中仍有 3 GiB 来宾护栏。四臂入口（本地记录 `benchmarks/wsl-baseline/run-d02-cuda-factorial.sh`）以本机锁串行运行 `00,10,11,01`，同时支持反序。保存 `--list-devices`、实际二进制和库的哈希、启动设置及 NVMe/RAM/VRAM 工作计数。验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-cuda-factorial.py`）已用既有 384 槽短轨确认 63 个前向、6494 个 VRAM 命中及各路资源记录可解析。若生成分叉，先按共享输出前缀比较相同模型输入的有序路由，分开报告集合和顺序；未验证质量等价的时间不作最终部署决策。

**既有轨迹的先验。在固定 GPU 命中不变的假设下**，用归档 GGUF 元数据按页重建 384 槽短任务的 65.015 GB Decode 冷读量。额外 4/5 槽每层、先查再更新的冷启动 RAM LRU，容量约 1.12/1.40 GiB，估计少读 9.749/11.222 GB（15.00%/17.26%）。这两个档仅用于解释接下来 1280 MiB 真机试验；真实的联合淘汰、GPU 来源变化及 CPU/GPU 分派会改变结果。

短/长轨迹统一复算（本地记录 `benchmarks/wsl-baseline/d02-lru-prior-short-and-long.json`）及复现脚本（本地记录 `benchmarks/wsl-baseline/replay-d02-cache-prior.py`）保留上面先验与两个 8K、16K 样本。4/5 槽每层对 8K 续写约 9.37%/11.53%、8K 检索 13.19%/15.82%、16K 检索 13.60%/16.08%，均为固定 GPU 冷标签的离线候选。

**预取后续验收口径。** `engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp:1570–1686` 对下一层预测先过滤已在 GPU/RAM 的专家，再依据重用历史、读盘时间和可重叠窗口排序；`no_slot` 是 `cache.prefetch_reserve` 返回不可用。`engine/ggml/src/ggml-ssd/host/expert-cache.h:1882–1919` 表明，RAM 可用仍可能因未触页、在途、租约、受到候选保护等理由无槽。实测以 0/16 深度隔离，拆分候选、`no_slot`、实际发出、ready/hits/unused、额外 reader 字节和 spill，以请求时间判净收益。原生 `count_decay2` 已按层每 token 衰减计数、保护本批全部命中和优先淘汰 VRAM 重复备份；后续 D01 的试验边际集中在跨 token 近期保护及关键路径价值，避免重复实现已有本批保护。

**CUDA 老基线的数值边界。** 三个先前 CUDA 日志用同一新验收器核对：无专家 GPU 池的原版对弹性池及 384 槽档都只共享首个生成 token；同输入的首个 Decode 前向 40 层，384 槽档仅 19 层专家集合、4 层顺序完全相同。该差异早于 D02 补丁，要求四臂采用固定 VRAM 档内的 RAM 开关比较，并报告前缀一致性和首个分歧；跨 VRAM 档的自回归计数必须注明各自续写路径。进一步精确归因要用同后端固定 token 序列、原始 logits 与首处算子对照。

候选 CUDA 构建（本地记录 `benchmarks/wsl-baseline/build-cuda-20261215T164531Z.log`） 507/507 退出 0，CUDA 12.9.1 / sm89，列出本机 CUDA0（RTX 4070 Laptop）。链接、schema 和哈希（本地记录 `benchmarks/wsl-baseline/d02-cuda-native-20261215T165607Z.log`）已核对：加载同一隔离树的 llama/ggml-cuda/ggml-cpu 库。服务端 SHA-256 `58eb00854c590df8230dbe66bbfddd88d2e02ff1d13aa6928b9503cf00bfa9ba`。shell 脚本通过 `bash -n`，错误的 D02 CUDA 普通层数在启动前拒绝。至此四臂尚未开始，下一次直接执行 `bash /workspace/research/benchmarks/wsl-baseline/run-d02-cuda-factorial.sh`，再对输出清单目录运行验收器。此切片只有编译、设备与配置验证，以及旧轨回放。

### D02-B2 · 首轮 CUDA 四臂实测

启动与四臂原始日志（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-launch-20261215T165628Z.log`） / 四臂清单（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-20261215T165628Z-xXWUtG/arms.tsv`） / 验收明细（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-20261215T165628Z-xXWUtG/verified.json`）。固定 CPU/GPU 普通放置、上下文、请求、线程、硬预算与 GPU 保留，依序 00/10/11/01，实际各运行 17→64、63 个完整生成前向。四组配置快照除两个缓存档位外逐项一致，均无换页、无读错误和 fallback，进程均退出。

| RAM / VRAM 专家缓存 | Decode tok/s | 专家读 GB | RAM / VRAM 命中 | 等盘 P50 / P95 ms | 请求 s | 最少可用 VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| 00 无 / 无 | 1.044 | 113.616 | 0 / 0 | 471.5 / 478.9 | 67.544 | 5194 |
| 10 1280 MiB / 无 | 1.397 | 77.335 | 4836 / 0 | 287.3 / 348.2 | 52.031 | 5239 |
| 01 无 / 384 槽 | 1.557 | 64.334 | 0 / 6595 | 245.6 / 337.0 | 47.371 | 2495 |
| 11 1280 MiB / 384 槽 | 1.665 | 56.523 | 2280 / 5370 | 205.0 / 308.9 | 44.791 | 2460 |

00→10 的 64 个输出 ID 和 2520 条有序 Top-6 全同，Decode 吞吐 +33.86%，专家读 −31.93%。01→11 的单次观测为 +6.94% 和 −12.14%，其中 1409 个层事件同时有 RAM 与 VRAM 命中；RAM 真正触页 1,341,849,600 B，峰 RSS 约 7.06 GiB。01/11 续写共享前 16 个 token；共同输入前 16 步的专家读量为 18.306/15.714 GB，640 层事件中 403 条路由顺序、512 条专家集合相同。首处有序变化在 token 位置 21、层 5（后两 rank 交换）；同位置层 7 再出现专家集合差异。跨 VRAM 档输出从第 2 个 token 分叉，与老候选一致；同 VRAM 档有 RAM/无 RAM 的差异仍待固定 token、逐层 logits 和 CPU/GPU 放置的独立归因。

按该轮自回归墙钟，Decode 交互项 `T11−T10−T01+T00 = +12.847 s`，专家字节交互 `+28.469 GB`：两种缓存可同时受益，但边际小于从各自单开的效益直接合计所得。该交互量同时包含不同续写路径，不用于精确因果归因。下一轮先以反序复测并做固定已生成 token 的逐步回放，报告同输入下的净效果和首处数值差；预取后续固定一个测试档、再单独切换深度。

### D02-B3 · 反序实测与同档重复性

反序启动日志（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-launch-reverse-20261215T170119Z.log`） / 四臂清单（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-20261215T170119Z-ILIvL0/arms.tsv`） / 验收明细（本地记录 `benchmarks/wsl-baseline/d02-cuda-factorial-20261215T170119Z-ILIvL0/verified.json`）。顺序 `01→11→10→00`，与 B2 完全相反；相同候选和短续写，四组完成 64 个输出、完整 Top-6、无换页、无读错误，服务全部退出。

| 档位 | 正序 / 反序 Decode tok/s | 正序 / 反序专家读 GB | 正序 / 反序请求 s |
|---|---:|---:|---:|
| 00 | 1.044 / 1.050 | 113.616 / 113.616 | 67.544 / 67.154 |
| 10 | 1.397 / 1.389 | 77.335 / 77.335 | 52.031 / 52.370 |
| 01 | 1.557 / 1.537 | 64.334 / 64.168 | 47.371 / 47.967 |
| 11 | 1.665 / 1.656 | 56.523 / 57.992 | 44.791 / 44.969 |

00→10 保持 **32.30%–33.86%** Decode 提升和逐字节相同的 **31.93%** 读量减幅；两个顺序的所有 00/10 互比，64 token IDs、2520 条有序 Top-6 均相同。01→11 的短任务观察 **6.94%–7.74%** Decode 提升、**9.62%–12.14%** 少读，反序 1426 层事件两级同时命中。组合时间交互项两轮均为正（+12.85/+11.89 s）；两级缓存有重叠收益，且自由生成输入路径对交互数值有影响。

**数值诊断的新对照。** 两次相同设置的 01 自身互比、11 自身互比，都在第 7 个生成 token 分叉；两组的首个有序 Top-6 差异均在绝对位置 17（首个 Decode 前向）层 3，首个专家集合差异均在位置 17 层 4。01/11 的同轮 RAM 开关分别共享 16/22 输出。由此独立证实 VRAM 池启用时存在同设置重复运行的数值／路由变动，RAM 不是其必要条件。具体起因仍待拆分：Prefill 最后 logits、各步 GPU 与 CPU 执行分派、不同精度后端累加和 GPU 池热度不能仅靠自由生成日志分辨。

**固定输入诊断入口。** `engine/tools/server/inferssd/decode-probe.cpp:149–195` 提供普通启动后的单序列批调用样例，但其探针模式主动关闭动态 GPU 专家池，不直接作为本实验。新本地夹具可复用 `common_params_parse` 的普通服务参数及 `engine/common/common.h:904–925` 的 `common_init_from_params`。令二进制读取归档 17-token 输入与同一份 63-token 续写候选，不采样；以 `engine/include/llama-ssd.h:46–57` 开始正常 prompt 批和结束 Prefill，之后每次 `llama_decode` 只喂一 token，`llama_get_logits_ith` 取全词表 float，输出每步时间、argmax 与原始 logits，再配同源 SSD 层事件。按位置 17 集中观察预填最后 logits 和层 0–4，比较四组，优先重复 01＋01 与 11＋11；保留同档的实际设备、事件和启动缓存状态。定位前保持原本数值路径。

### D02-B4 · 固定 token 的原始 CUDA logits 对照

独立 C++ 夹具（本地记录 `benchmarks/wsl-baseline/d02-forced-logits.cpp`） / 受控启动（本地记录 `benchmarks/wsl-baseline/run-d02-forced-logits.sh`） / 验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-forced-logits.py`） / 原始结果与验收（本地记录 `benchmarks/wsl-baseline/d02-forced-logits-20261215T170644Z-fY2KAm/verified.json`）。链接已验证的 CUDA D02 服务库，不经过常规采样器。六路均经正常模型加载、SSD 预载和 17-token Prefill，再输入同 8 个 token，每步 1 行。九次全词表原始 float 观察（16 为 Prefill 末位，17–24 为 Decode）均为有限值，320 个 Decode 逐层事件全 Top-6。资源护栏未触发，进程均退出。

| 配对 | Prefill 末位 logits 最大绝对差 | 九个位置中最大绝对差 | Decode 有序路由相同 / 320 | Decode 读量 GB |
|---|---:|---:|---:|---:|
| 00/10 | 0（位级一致） | 0 | 320 | 14.427 / 10.643 |
| 00/01 | 2.699 | 4.788 | 63 | 14.427 / 9.828 |
| 01/11 | 1.834 | 6.416 | 81 | 9.828 / 8.546 |
| 01/01 复跑 | 2.256 | 4.470 | 87 | 9.828 / 9.775 |
| 11/11 复跑 | 0（位级一致） | 0 | 320 | 8.546 / 8.546 |

00/10 的九个完整 logits 位级一致，8 步真实专家读量少 26.23%；01/11 固定 token 少 13.04%，但精度门失败。01 同配置重复仍可重现前置差异：两份 Prefill 路由并集首处分歧在层 2；数据中所有 Prefill 的 `vram_hits` 总计为 0，但逐专家的 GPU 标志在 01/01 两份记录的层 3 首次变化，不能用汇总命中认定实际算子与放置相同。下一步若继续定位 CUDA 数值路径，应记录层 0–2 每行路由、瞬时 GPU 承载和专家输出/累加，锁定同放置重复试验。仅一次 11/11 位级一致，先前长一点的两轮自由生成的 11 尚有重复差异。现阶段精确性的强对照保留 VRAM 专家池关闭的 RAM 路径；不把 GPU 池档的吞吐用作完整精确路线的达成证据。

### D02-B5 · 3–5 tok/s 的同路由延迟缺口

从 B2/B3 两轮原始完成事件取 `predicted_ms / predicted_n`，对实际 Decode 专家事件取 `Σread_bytes / predicted_n`，两项均按最终生成输出计；首 token 由 Prefill 产生，因此专家事件的实际生成前向为 63 次。两轮 00→10 共同从 1.77524 降至 1.20835 GB/输出，有序路由和输出完全相同，故两点差分可以作为**当前缓存档之间**的边际参考。

| 正序／反序 | 00 ms/输出 | 10 ms/输出 | 实测差分 ms/GB | 两点直线外推至零冷读 ms/输出 |
|---|---:|---:|---:|---:|
| 正序 | 958.12 | 715.74 | 427.56 | 199.10 |
| 反序 | 952.66 | 720.09 | 410.27 | 224.34 |

相对当前 10 精确对照，3 tok/s 需再省 **382–387 ms/输出**，5 tok/s 需再省 **516–520 ms/输出**。在差分斜率不变的纯减冷读情景下，对应需再少约 **0.89–0.94 GB/输出** 和 **1.21–1.27 GB/输出**，当前只有 1.208 GB/输出可省。零读截距仅来自两个档位，受重叠关系、专家处理、温度及缓存命中工作变化影响，特别是 5 tok/s 不应由一次外推判断可达性。后续用同精度多个缓存档、预取对照与单项 kernel 时间验证时间下降曲线，并保留投机每次验证提交多个输出的另一条路线。

### D02-B6 · 预取 0／16 对照预注册

启动器（本地记录 `benchmarks/wsl-baseline/run-d02-prefetch-pair.sh`） 支持正反顺序 `0,16` / `16,0`，固定 CUDA0、8 个普通层、无 VRAM 专家池、12288 MiB 主机预算、1280 MiB RAM 载荷上限、128 行批和同一个 `17→64` 请求。16 档通过单独实验开关和窄范围限制，复用已有 `/proc` 护栏、显存启动门槛和跨实验独占锁。启动器归档服务及动态库哈希、请求、实际运行设置、日志与资源采样。

验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-prefetch.py`） 以 `destroy` 汇总分开报告 `predicted/no_slot/issued/ready/hits/unused/spills`、reader bytes 和 spill time；专家遥测与进程实际观测的物理读取分别记录。配对必须同实际设置、同请求、同 64 输出 ID 与 2520 条有序 Top-6；验收以不同退出码标记分叉，同时保留双方净时长和原始指标。若初轮发现差异，沿 B4 固定 token 夹具分离预取对精度和时序的影响。

归档回放结果（本地记录 `benchmarks/wsl-baseline/d02-prefetch-verifier-20261215T181712Z.log`）：2/2 测试，旧无槽档 14742 候选、实际发出 0；归档 CUDA RAM 对照档发出 0、RAM cache 确有命中。既有四臂复核结果逐字节同一；64K 持有锁时入口拒绝运行。适合后续先跑正序观察、复测反序，再计算净收益。


### D02-B7 · 1280 MiB 同路由收益的阶段和层分布

分段和留出结果（本地记录 `benchmarks/wsl-baseline/d02-same-route-warmup-20261215.json`） 用 B2/B3 的 00/10 四次运行，复核设置、请求哈希、64 个输出 ID 和 2520 条逐层有序 Top-6 相同。以下按生成前向编号，区间从 0 起且右端不含；首个输出来自 Prefill。

| 生成前向 | 专家读取降幅（两轮同值） | RAM 命中比例 | 专家等盘减少，正序／反序（ms/前向） |
|---|---:|---:|---:|
| [0,8) | 28.20% | 28.18% | 160.21／159.22 |
| [8,24) | 30.49% | 30.73% | 174.11／171.19 |
| [24,44) | 34.90% | 34.92% | 196.66／197.46 |
| [44,63) | 31.59% | 31.56% | 176.79／180.31 |

每步按 40 层分项累加，少读字节与少等盘时间的相关系数为 0.994／0.992。专家等盘分项两轮分别减少 11.360／11.388 s，专家计算分项减少 0.063／0.048 s；引擎生成计时减少 15.512／14.885 s。累加层计时与引擎墙钟有不同计时边界，端到端差额仍需要测量。该短任务首 8 步已有收益，后段命中率与等盘没有单调上升，长稳态需要更长样本确认。

同一任务内的时间留出：以前 32 个前向的逐层减少字节或 `wait_io_us` 排序，选十层；计算它们在余下 31 次前向捕获的减少等盘时间比例。**字节排序：32.19%／31.74%；等待排序：31.88%／32.47%**，事后最优十层为 34.29%／33.98%。等待指标在两轮各领先一次，差距小于 1 个百分点。在 D01 首个等预算对照采用字节／频度排序作基线，关键路径等待增益在预取开启、跨任务留出和更长轨迹另测。该统计使用已经运行的策略所获得的等待收益；新配额会改变各专家的实际命中，正式策略需重放或运行验证。


### D01-C0 · 原生近期保护与上一生成位置的可复用读量

D02 固定源码 `host/expert-cache.h:541–588,1248–1374`：常用 `count_decay2` 每层每轮计一次专家出现，半衰期 16 个 age step；频次评分相同才比较 `last_touch`。首先保护同批所有命中，随后处理准入并优先换出与 VRAM 重复的备份。`window` 另有上一位置限制。D01 可独立验证的是 `count_decay2` 下跨生成位置的有限软保护，硬压力回收和在途租约仍按现有安全逻辑。

双轮复算（本地记录 `benchmarks/wsl-baseline/d01-previous-step-opportunity.json`） 仅取同请求、同输出的 D02-B2/B3 10 档：1280 MiB RAM 上限、无显存专家池、零预取、实配 180 槽。按绝对位置配对同层相邻生成前向，排除第一个前向，余下 2480 对。共 5459 个专家下一位置被重新选中，其中 3424 个已命中，2035 个仍需读 15.265 GB（当前 77.335 GB 的 19.739%）。另有 1410 个跨更早位置的命中，合计 10.530 GB 的读取机会。按五片元数据扩至 4 KiB 后，每条日志的冷读字节均重建一致，两轮结果相同。

180 槽少于每层强制保留六个专家所需的 240 槽。以当前路径固定时，15.265 GB 给出只考虑相邻位置重访的理想额外少读机会，实际净值须扣除挤走旧命中等代价。候选优先用有限的上一位置准入奖励，与原 `count_decay2`、等预算近期槽划分做留出对照；按真实等盘及输出正确性选择。此项为源码和实轨复算，尚未改动引擎准入行为。


### D01-C1 · 上一位置准入奖励的固定槽位留出

四条实轨结果（本地记录 `benchmarks/wsl-baseline/d01-recent-bonus-holdout.json`） 使用每层 4 或 5 个槽、冷启动和固定 VRAM 标签。每层先将已有频次乘以 `2^(-1/16)`，加入当前 SSD 请求的计数；在同批命中、已准入条目不可淘汰的约束下，按 `频次 + β × 上一步请求指示值` 和最近触碰顺序挑选候选，候选评分不足时跳过准入。原日志的 SSD 读量按真实页大小逐层复算。短续写为训练集，从 `β∈{0,0.25,0.5,1,2,4,8}` 选择两档均为 4 的奖励；三个长任务使用冻结值。

| 任务 | 每层 4 槽额外少读（百分点） | 每层 5 槽额外少读（百分点） |
|---|---:|---:|
| 短续写训练 | +0.621 | +0.631 |
| 8K 续写留出 | +0.449 | +0.420 |
| 8K 检索留出 | +0.336 | −0.039 |
| 16K 检索留出 | +0.292 | +0.088 |

百分比分母为原版轨迹的 SSD 冷读量，相对同槽位/同初态的 `β=0` 回放。此回放的固定每层槽位和空初态与线上 180 总槽、预装热点的布局不同。与 C0 的相邻重访字节机会相比，实际策略交换后的边际很小；固定槽的弱收益优先排在 D02 预取与容量曲线之后。若进一步做实机对照，先用更长多任务轨迹，保留 `β=0`，结合层内实际槽位和预取状态测净等待并复核输出。


### D02-B8 · 混合任务 512→32 的受控启动门槛

启动器（本地记录 `benchmarks/wsl-baseline/smoke-cpu.sh`） 允许显式 `DS1214_D02_MIXED_PAIR=1` 的 CUDA `prefill512`，固定普通层 8、CUDA0、`B=U=128`、VRAM 专家池关、预取 0 和 12288 MiB 软件预算，配对 RAM 载荷上限为 0/1280 MiB。单次运行内部持有与 64K、预取、四臂和 P03 相同的 `flock`；符合配置但遇占锁返回 73，不合配置返回 2。通过锁后按原有 12 GiB 来宾可用、6400 MiB 空闲显存门槛开始，运行时保留 3 GiB 来宾守卫。

测试（本地记录 `benchmarks/wsl-baseline/test-d02-mixed-gate.py`） 使用正式启动器和实际锁。RED（本地记录 `benchmarks/wsl-baseline/d02-mixed-gate-red.log`） 的两个 RAM 子例旧版均返回 2；GREEN（本地记录 `benchmarks/wsl-baseline/d02-mixed-gate-green.log`） 两档正确返回 73，九个越界子例全部返回 2；既有预取回归 2/2，三个脚本逐个 `bash -n` 通过。脚本 SHA `901cd21f6735805f926313b5f9e52236cb98a714d170756cbfba7f52359a15a7`。64K 进行时只验证门槛，五片模型 B 桶端到端对照待串行执行；各臂需归档配置、输出、路由、资源和请求墙钟，再与第 39 章 A 桶结合。


### D02-B9 · 512→32 流式证据读取

共享验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-cuda-factorial.py`） 新增 `streamed_data`：从 SSE 独立重建 token，和客户端存档逐项相同，检查终止事件及计时，再复用 Decode 的层序／Top-6 及 Prefill 的逐层来源计数验收。在旧的真实五片 512→32（本地记录 `benchmarks/wsl-baseline/cuda-prefill512-20261215T142247Z-ZqwS36/client-timings.json`） 上复核 32 输出、4×128 微批、160 层事件计 122880 路由，以及 512–542 的 1240 条 Decode 层事件。将临时副本的末个客户端 token 改动一位会被拒绝。RED（本地记录 `benchmarks/wsl-baseline/d02-mixed-evidence-red.log`）／GREEN（本地记录 `benchmarks/wsl-baseline/d02-mixed-evidence-green.log`），新测试和旧预取回归分别 2/2，两轮旧四臂验收 JSON 逐字节保持一致。验收器 SHA `05095feacc4ee29093e7a1850e0fa372308e95157efc458cdbb20d3e5c090c55`。下一步将该证据接到 00/10 配对的设置、资源和双计分入口，当前 B 桶的 D02 完整模型配对待执行。


### D02-B10 · 质控配对与时间差输出

验收器（本地记录 `benchmarks/wsl-baseline/verify-d02-cuda-factorial.py`） 新增 `--streamed-pair`，接受 `arms.tsv` 的 00/10 两档。检查逐字节相同请求、实际 D02 设置及资源，再基于同输入位置统计逐层专家顺序。报告 `exact_comparison`、Prefill/Decode 数据、两档请求秒数及其差值；路径分歧仍保存报告并返回 3，供进一步定位。真实旧短任务正序回放的有序 Top-6 为 2520/2520，时间差 −15.512774 s；512→32 的真实旧归档测试按 31×40 层事件计，单层逆序夹具为 1239/1240 并触发精度门。修改前后回归日志（本地记录 `benchmarks/wsl-baseline/d02-mixed-pair-green.log`）：新套件 4/4，旧预取 2/2，原四臂两套 JSON 逐字节同一。CLI 完整 D02 流式配对待机器空闲使用；验收器 SHA `64d504b5a83c5077f90f6787c94a06be51fc0f876585f2a0d14b4f912f6facbd`。


### D02-B11 · 文档续写的正序／反序入口

运行器（本地记录 `benchmarks/wsl-baseline/run-d02-mixed-pair.sh`） 接受 `00,10` 或 `10,00`，序内逐臂运行，启动前探测共享锁，每臂实际持锁并继续检查资源；若锁被占返回 73、若顺序不支持返回 2。正序用回环端口 18184/18185，反序 18186/18187。每臂上限 330 s，沿用正式启动器的退出清理。保存顺序、服务和库、配置事实、脚本哈希、各臂日志、`arms.tsv`、`verified.json`。实测方式（资源空闲时串行）：`bash run-d02-mixed-pair.sh 00,10`、`bash run-d02-mixed-pair.sh 10,00`，随后按第 39 章运行计分脚本。

RED（本地记录 `benchmarks/wsl-baseline/d02-mixed-launch-red.log`）／GREEN（本地记录 `benchmarks/wsl-baseline/d02-mixed-launch-green.log`）：正式锁在 64K 使用中时，两种正反顺序均在生产目录创建之前退出；错误顺序拒绝。启动测试 3/3、证据 4/4、计分 2/2，脚本 `bash -n` 通过，四个二进制／库路径核验存在。服务 SHA 与 A 桶一致（`58eb00854c590df8230dbe66bbfddd88d2e02ff1d13aa6928b9503cf00bfa9ba`），入口 SHA `f2b3b20480d5b34a1295e41883efe647791ccc890bceca79aaf466ed91956b2d`。五片模型正反序运行排队等待。


### D02-B12 · 五片模型的预取正反序实测

0→16 验收（本地记录 `benchmarks/wsl-baseline/d02-prefetch-pair-20261215T200025Z-19A03O/verified.json`）／16→0 验收（本地记录 `benchmarks/wsl-baseline/d02-prefetch-pair-20261215T200228Z-djm33o/verified.json`）。四臂 241.462 s，两个顺序均退出 0。CUDA0 8 个普通层、12288 MiB 进程软件预算、1280 MiB RAM 池、无 VRAM 专家池、相同 17→64 请求，四臂请求逐字节相同。对原始完成事件及遥测二次交叉比对，四臂 **64 个输出 ID 和 2520 条有序 Top-6 均完全相同**；共享锁已释放。

| 口径 | 正序 0→16 | 反序 16 对 0（均写 0→16 数值） |
|---|---:|---:|
| Decode tok/s | 1.227→1.373（+11.85%） | 1.307→1.419（+8.61%） |
| Decode 净节省 | 5.523 s | 3.880 s |
| 请求净节省 | 5.603 s | 3.802 s |
| 专家需求读取 GB | 77.335→61.157 | 77.335→61.252 |
| 进程读量观测 GB | 97.879→104.510（+6.77%） | 97.757→102.947（+5.31%） |
| 每前向累计等盘 P50／P95（ms） | 312.5/379.6→245.6/291.1 | 290.3/358.9→226.4/272.5 |

两个 16 档分别预测 14742，`no_slot` 6975／6686、实际 issued 3011／2955、就绪 3004／2941、命中 2491／2462（就绪中的 82.92%／83.71%）、未使用 513／479，失败均为零。独立预取 reader 字节 22.186／21.741 GB，spill 52／36 次、累计 34.9／25.5 ms。与此前无 RAM 槽的 14742 个候选全部 `no_slot` 相比，D02 已使预取真正参与读算重叠。需求读取下降但含预取的进程读取上升，因此在这个短任务上将 16 保留为延迟优先候选，在更长任务和其他缓存档上确认 SSD 代价及收益，再定全局默认。预取配对报告 SHA `2055689e3cf0349c26c43f4d24e8b179d00f4de226b70a41891a973caf597d14`／`79e10381af1ad970916ac403d2c7940fe80b84ad557d1ceb251c82d20e7a8af1`。


### D02-B13 · 512→32 文档续写的正反序实测

正序（本地记录 `benchmarks/wsl-baseline/d02-mixed-pair-20261215T200942Z-dTZhok/verified.json`）／反序（本地记录 `benchmarks/wsl-baseline/d02-mixed-pair-20261215T201316Z-1zzJYr/verified.json`） 均退出 0。固定同一 D02 CUDA 服务版本、12288 MiB 主机软件预算、`B=U=128`、CUDA0 8 常规层、关闭 VRAM 专家池和预取，只切换 0/1280 MiB RAM 专家载荷。四臂每次 Prefill 512 行、122880 路由计数，32 个输出 ID 与 1240 条生成逐层有序 Top-6 跨两种顺序全部一致。请求 SHA `40108579143a98c3585ee81626923402bbe192b97d73f5433892d71cfc0f1168`。

| 顺序 | 00→10 请求墙钟（s） | 00→10 Decode 时间（s） | 生成专家读下降 |
|---|---:|---:|---:|
| 正序 | 100.768→92.584（−8.184） | 33.775→27.044（−6.731） | 12.956 GB |
| 反序 | 100.096→93.425（−6.671） | 33.431→28.164（−5.267） | 12.956 GB |

两个启用档各 1748 个真实 RAM 命中，进程均正常退出、保留资源证据。与同构建的 `17→64` 两轮生成桶合并见 [第 39 章](39-高阶消融与引擎自适应选档.md)，按真实端到端和纯生成两条时间分别计算。


### D02-B14 · 8K Prefill+Decode 的 01/11 联合筛选

8K 双臂与验收（本地记录 `benchmarks/wsl-baseline/d02-long-pair-20261216T150217Z-WlcM3U/checkpoint.sha256`）。同一候选 CUDA 构建 `58eb0085…`（与 B13 相同）、`host.budget_mib=12288`、U=B=512、`-ngl 8`、VRAM 384 槽/2048 MiB 预算、零预取，先 01（RAM 关）后 11（RAM 1280 MiB 上限），各 8192→32。两臂输出 32 个 Token 完全相同（`178a532e…`），资源无换页。启用 VRAM 专家池后动态 GPU 分流使路由跨运行漂移：640 个 Prefill 层专家并集仅 20 层相同、Decode 1,240 行有序 Top-6 仅 310 行相同、需求字节 53 层相同（同 P03-39/B4 现象），该对只作为同输出性能筛选。Prefill 270.339→284.233 s（30.303→28.821 tok/s），Decode 27.574→28.254 s（1.161→1.133 tok/s），墙钟 297.919→312.493 s（+4.89%）；RAM 使 Prefill 读量 700.389→691.742 GB（−1.23%，命中 7.576 GB、1,002 个专家，需求字节另差 −1.071 GB），Decode 34.971→32.458 GB（−7.18%，RAM/VRAM 命中 893/2,250，但需求字节 11 臂 39.117 GB 高于 01 臂 34.971 GB）。该对不足以分离 RAM 净时延；结论与转向：1280 MiB RAM 对 8K Prefill 读量帮助约 1%，长文 Prefill 仍需依赖 P01/P02/P03/D05。另保留关闭 VRAM 专家预算的提前终止初步臂：5 个完整微批 2,560 Token、290 s、235.25 GB、约 9 tok/s，表明 VRAM 临时专家计算对 8K Prefill 约 3.3 倍加速，是不可关闭的基线组成。
## 追加 · 首次 Linux 显式预算 RAM 专家缓存实机联合（检查点 330）

- 统一树 `p02-spec-fast`（含 D02 Linux 显式预算 5 文件 + P02×DSpark 4 文件 + 批量回放）8K copy run `spec-copy8192-draft-dspark-20261217T030336Z-5pzf9D`：settings `host.headroom_mib=8192`、`host.budget_mib=12288`、`host.cache_max_bytes=1342177280`（1280 MiB）、`prefetch.depth=0`、`prefill.lookahead=0`。
- 生效确认：日志 `[ssd_host_ledger] unified=0 reserve=536870912 margin=8589934592 explicit_reserve=0 cgroup=/sys/fs/cgroup/`；`[ssd_cpu_sink] enabled ... cache_budget=1342177280`；`[ssd_cpu_sink_cache] budget_bytes=1342177280 capacity_bytes=1341849600 mapped/committed/valid_bytes=1341849600`。说明显式进程预算在无有限 cgroup 上限的 WSL 上正确建立 envelope 并驱动 RAM 缓存分配（此前 `auto_budget=0 binding=unreadable`）。
- 性能：Prefill **98.21 tok/s**（prefill_hits 430、hit_bytes 3.05 GB，读 239.52 GB）；Decode **1.6235 tok/s**（59,131.2 ms / 96 token）、读 **83.41 GB（0.8689 GB/token）**、有效 1.411 GB/s；`hits=2,891 misses=11,022 admitted_bytes=11.12 GB evictions=1,508 admission_skips=11,972 pressure_stops=0 shrink_ops=0`；`token_ids` 与无投机基线逐位一致、content 5/6；MemAvailable 最低 22.0 GiB、VmHWM 8.13 GiB。
- 预算口径：`RSS + reserve(512 MiB) + extra ≤ host.budget_mib`；大缓存档（4096/8192 MiB）配套 14336/18432 MiB 预算，扫描进行中；`prefill.lookahead≠0` 仍会与 P02 request_layers 互斥（本次保持 0）。
## 追加 · DSpark×P02×D02 三级缓存容量曲线（检查点 331）

- 同一 8K copy clean 条件（P02=20 + DSpark 固定 5、`prefetch.depth=0`、`prefill.lookahead=0`）四档 RAM 缓存：0 / 1280 / 4096 / 8192 MiB（host 预算 0/12288/14336/18432 MiB）。
- Decode 读盘：0.9337 → 0.8689 → 0.7205 → **0.5826 GB/token**（最大 −37.6%）；Decode 速度：1.5072 → 1.6235 → **1.7966** → 1.7602（8192 档含 2 次 partial 批量回放 2.20 s，扣除 ≈1.834）tok/s；Prefill：96.91 → 98.21 → 99.80 → **101.78 tok/s**，prefill RAM hits 430→1,224→2,471（hit_bytes 3.05→8.73→17.61 GB），prefill 读 243.56→226.96 GB。
- 缓存统计（decode）：1280 `hits 2,891 / admitted 11.12 GB / evict 1,508 / skip 11,972`；4096 `hits 5,951 / admitted 21.45 GB / evict 2,868 / skip 7,326`；8192 `hits 10,446 / admitted 33.68 GB / evict 4,485 / skip 3,163`；三档 `pressure_stops=0`、`shrink_ops=0`、`valid=committed=capacity`（1,341,849,600 / 4,294,508,544 / 8,584,298,496 B）。VmHWM 6.87→8.13→10.89→14.86 GiB；MemAvailable 最低 23.25→22.00→19.24→15.23 GiB。
- 4096 档 `prefetch.depth=16` 联动实验进行中（验证有 RAM 槽位后 decode 预取的 `no_slot` 问题是否解除）。
## 追加 · decode 专家预取 × RAM 缓存（检查点 332）

- 4096 MiB RAM 缓存 + `prefetch.depth=16`（`prefill.lookahead=0`）8K copy `spec-copy8192-draft-dspark-20261217T031651Z-fBytu0`：Decode 读盘 **0.5389 GB/token**（51.73 GB，无预取 0.7205 → −25.2%；无 D02 0.9337 → −42.3%），Decode **1.8690 tok/s**（扣除 2 次 partial 批量回放 2.30 s 后 ≈1.957）；Prefill 100.14 tps。
- 预取统计：`predicted=11,908 skip_vram=2,340 skip_cached=2,442 no_slot=555 issued=6,569 ready=5,793 hits=3,847 unused=1,896 cancelled=776 windows=858 window_us_p50=14.9 ms`；`no_slot` 从旧实验全量（14,742）降到 4.7%，证明 RAM 槽位解锁预取。RAM 缓存 `hits=10,518 misses=6,934 admitted=16.99 GB evictions=8,145 pressure_stops=0`。首次 run `…031323Z-9XHnVv` 读 0.5621 GB/token、`hits=3,939 no_slot=562`。
## 追加 · 预取统计口径更正、depth 8/16/32 与成本模型（检查点 333）

- 更正：总物理读 = 需求 `read_bytes`（D）+ 预取 `reader_bytes`（P）；已用 `/proc/$pid/io` 交叉验证（残差 ~10.1 GB 加载读稳定）。`summarize-spec-run.py` SHA `c5eef5de…`，新增 `analyze-spec-prefetch.py` SHA `48204cee…`。
- 4096 MiB 缓存 depth 曲线（8K copy）：depth0 D=69.17 GB/T=69.17、W=13.25 s、1.7966 tok/s；depth8 D=55.22/P=24.37/T=79.60（0.829/tok）、A=1.441、ready 98.2%、hits/issued 67.1%、no_slot 0%、W=10.02 s、**1.9107 tok/s**；depth16 D=51.73/P=44.14/T=95.88（0.999/tok）、A=1.853、88.2%/58.6%、no_slot 4.7%、W=9.90 s、1.8690（含 2.3 s 回放）；depth32 D=47.57/P=42.74/T=90.31（0.941/tok）、A=1.898、83.0%/56.1%、no_slot 23.9%、W=9.82 s、1.8633。
- 模型：Decode≈W+C（C≈40.2 s 恒定）；预取省暴露等待（−3.23 s 于 depth8）但放大读量 44%–90%；depth=8 性价比最优；更深处 rank 命中率降、no_slot 升。方向：学习型路由预测提升高 rank 准确率 + 成本感知价值阈值/动态深度，在维持 W≈10 s 下压低 P。
### 检查点 334 · D02 预取价值模型与读者并发（Linux 显式预算/三级缓存线）

- **等待价值回归**：depth8 `VOCegs` 800 个 decode 层事件，`wait_io_us = -2218 + 213.62 us/MB(read_bytes)`，R²=0.8716，边际 4.68 GB/s、总计 5.51 GB/s；单需求专家（≈7.4 MB，3 角色读）边际等待 **1.58–1.63 ms**。现有 `prefetch_read_value` 以 `read_us_p50≈3.6 ms` 计一次完整读收益，高估约 2.2–2.3×；且未计预取字节的带宽/缓存代价。跨 6 个 run 拟合 `W_ms/ev = -12.72 + 0.3366 D_MB + 0.0865 P_MB`，对应 P 的等效惩罚 λ≈0.26（注意接受率差异混淆，作保守惩罚）。修正判决：预取期望净价值 ∝ `p_hit − λ`（再乘 7.4MB/BW）。
- **各 rank 命中率**：depth8 位置 0–7 p=`0.818,0.718,0.714,0.651,0.618,0.559,0.665,0.635`（合计 66.8%，unused 965/3287）；depth16 位置 8–15 p=`0.557,0.523,0.519,0.527,0.461,0.458,0.377,0.360`（合计 57.8%）。位置 8+ 仍 >λ 但边际收益递减；depth32 受 no_slot 23.9% 与 cache 压力拖累 W/D 变差到 0.2066 ms/MB。
- **readers 并发**：新增 `prefetch.readers`（1–16，默认 3）。readers=6 单次 `4d34pA`：`reader_bytes 24.37→26.65 GB`、`reader_busy 9.77→10.20 s`（吞吐 2.49→2.61 GB/s，+5%）、`read_p50 3.635→5.606 ms`、`spills 132→267`（0.088→0.222 s）、`no_slot 2`、`hits/issued 64.5%`；按事件归一化 `W/D=0.180 vs 0.1815 ms/MB`（无改善），且该轮 74/80 接受、partial 重算 5.80 s 导致 tok/s 降至 1.6786。结论：3 readers 已接近当前驱动窗口下的有效并发，保持默认 3；若未来按成本模型加大深度再评估 6。
- **结论修正**：depth16 单次 `fBytu0` 的 880 事件含 1 次 partial 拒绝（额外 10% 验证行），“多读 19.77 GB 仅省 0.12 s”需按事件理解：同验证行下 W/ev 降 10.2%、但 W/D 升 5.5% 且 P 翻倍；depth8 仍是综合最优（1.9107 tok/s，T=0.829 GB/tok）。下一步预取改进：按位置 p 的自适应深度/阈值 + 跨行共识合并排序 + 降低 partial 拒绝。
### 检查点 335 · 预取/缓存线同步发现（形状捕获与长上下文）

- 本检查点的 DSpark 变长实验表明：每个新验证行数（2–6）都触发 `sched_reserve`（一次 1.33 s）与 73 张 CUDA graph 捕获，稳态同形状块 ~2.0 s、首块 3.3–5.2 s。对 D02/P02 的长上下文实验来说，微批/行数形状越稳定、捕获越能摊薄；同时这也是与预取读重叠的“空白窗口”来源之一（窗口 p50 13.9 ms 来自层计算）。
- 固定 5 形态 `VOCegs` 15 块中首块 11.14 s 包含首次形状捕获；96-token 短测约 8–10 s 冷启动。预取等待模型（W≈0.214 ms/MB、单专家 1.6 ms）未包含该冷启动项，解码优化收益评估需分开。下一步仍按计划做预取 λ 惩罚/位置自适应与跨行排序，同时把多形状图缓存列为跨线公共基础设施。
### 检查点 336 · D02 三级缓存容量曲线修正：8/10 GiB RAM + depth8

- **修正**：8192 无预取 `FDSP9T` 按事件归一化 D=63.6 MB/ev、W=10.42 ms/ev（优于 4096+depth8 的 69.0 MB/ev、12.53 ms/ev），此前 4096 最优结论系拒绝事件偏差。
- **实测（8K copy，DSpark 5/5，P02=20）**：
  - 8192+depth8 `9gBl9d`：Decode 50.16 s=1.9139 tok/s（80/74、3 partial/recompute 5.41 s）；D=46.58 GB（0.4852/tok）、P=20.51 GB、T=67.09 GB（0.6989/tok）、A=1.44、W=6.46 s；cache slots≈1143 hits=12550 misses=6181 evictions=6306 admission_skips=2809 pressure_stops=0；prefetch issued 2760 hits 1674（60.7%）unused 995 no_slot 0 reader_busy 7.67 s spill 0.045 s；MemAvailable min 15.24 GiB。
  - 8192+depth8 `8o0ot2`（conf log）：Decode **48.93 s=1.9620 tok/s**（80/75、2 partial 2.03 s）；D=44.57 GB、P=19.71 GB、T=64.28 GB（0.6696/tok）、W=6.35 s；cache hits=11902 misses=5914 evictions=6138 admission_skips=2592；prefetch issued 2649 hits 1651（62.3%）unused 900。
  - 10240+depth8 `cGQ0Ln`：Decode 49.99 s=1.9202 tok/s（75/75、0 partial）；D=38.69 GB（0.4030/tok）、P=16.95 GB、**T=55.64 GB（0.5796/tok）**、W=6.44 s；cache slots=1429 hits=10961 misses=5127 evictions=6245 admission_skips=1214 pressure_stops=0；prefetch issued 2286 hits 1437（62.9%）unused 706 spill 0.182 s；MemAvailable min 13.23 GiB、VmHWM 16.87 GiB。
- **解读**：4→8 GiB 使 D/token −19%、W −36%；8→10 GiB D/token 再 −13%、T/token 0.58 GB，但 W 平台在 6.4 s（容量对暴露等待边际趋零，剩余等待更可能来自不可缓存/晚到需求与延迟尾部）。`pressure_stops=0`、内存最低 13.23 GiB 说明 10 GiB 安全；12 GiB 预计 MemAvailable min≈11.2 GiB，可作边缘候选但需监控。预取在 10 GiB 下 skip_cached 占比升、issued 降至 2286，P=16.95 GB，unused 706（30.9%）；按位置 p/λ 的自适应阈值可继续压缩无效预取。
### 检查点 337 · 10 GiB 联合缓存 + 阶段感知 FA 绑定：T=0.571 GB/tok、Decode 2.0609 tok/s

- 配置：RAM 10240 MiB / host budget 20480 MiB、prefetch.depth=8、readers=3、VRAM 384 槽/2048 MiB、DSpark 5/5 p_min=0、P02=20/GPU=1、`-t 8 -ngl 8 -fa on`。
- `HASIOz`：Decode 46.58 s=**2.0609 tok/s**（新最佳）；D=38.42 GB（0.4002/tok）、P=16.43 GB、**T=54.85 GB（0.5710/tok，较 `cGQ0Ln` 0.5796 再降）**、W=6.36 s（vs 6.44）；RAM cache hits 12,807 / misses 5,086 / evictions 5,940 / admitted 28.14 GiB / prefill hits 3,073（21.95 GB）；prefetch issued 2,203 / ready 2,181（99.0%）/ hits 1,405（63.8%）/ unused 686 / reader_busy 6.75 s / no_slot 0；MemAvailable min 13.23 GiB，pressure_stops 0。
- 结论：FA CPU 绑定不改变缓存命中量级（D/T 略降来自路由微小变化），Decode 提速主要来自次要系统开销；10 GiB 配置仍安全（MemAvailable 13.23 GiB）。12 GiB 可作为后续边缘实验，但需盯压力。
### 检查点 338 · 缓存与系统开销：重复 8K 与 wait-mode 审计

- 重复 `V1MTqr`（10240 RAM+depth8、FA_CPU_DECODE=1）：Decode 47.58 s=2.0177 tok/s；D=41.12 GB（0.4284/tok）、T=0.6143 GB/tok、W 5.59 s；RAM cache hits 14,703 / misses 5,445 / evictions 6,298；prefetch 2,419 issued / 1,466 hits（60.6%）/ 802 unused；MemAvailable min 13.25 GiB。与 `HASIOz` 60–64% 预取命中一致，容量与命中稳定。
- `HDLiZZ` 时间戳分解：`cudaHostUnregister` 25 次（1.03 s）是 92.50–93.49 s 的请求收尾一次性成本；`cudaFreeHost` 大停顿只在 78.1/92.1/92.5/94.6 s 阶段边界；`cudaGraphInstantiate` 分两批出现在 70–72 s 与 89–90 s。缓存/内存预算无需调整，10 GiB 继续安全。
### 检查点 339 · 显存与草稿缓存边界

- 8 GiB VRAM 配置下实测峰值：主模型 -ngl 8（1,382 MiB）+ VRAM 专家槽预算 2,048 MiB + 草稿输出层 187.83 MiB + WSL/桌面剩余 ~1.3 GiB → peak 6,384 MiB / free min 1,565 MiB（安全）。
- 加 1 个草稿重复层 1,251.63 MiB → peak 7,457 MiB / free min 492 MiB，越过安全阈值，Prefill/Decode 双退化。VRAM 预算与草稿层卸载需统一规划；10 GiB RAM 缓存不受影响（MemAvailable min 13.24 GiB）。
### 检查点 340 · RAM 容量边界与 12 GiB 退化

- 10 GiB（`HASIOz`/`E75q0E`）：MemAvailable min 13.24 GiB、W 5.31–6.36 s、T 0.571–0.622 GB/tok、Decode 2.057–2.061 tok/s。
- 12 GiB（`etYAlf`）：MemAvailable min 11.25 GiB、VmHWM ~18.68 GiB、T 0.5052 GB/tok（最低读量），但 W 10.26 s（+~4 s）导致 Decode 1.7279 tok/s。读量收益（−0.07 GB/tok）远小于等待代价；缓存容量在 10 GiB 附近出现系统级压力拐点，可能来自 WSL/Windows 宿主机内存回收或内核页表/缺页成本。11 GiB 中间档测试中；若 11 GiB 也退化则确认 10 GiB 上限。
### 检查点 341 · 11 GiB 缓存甜点确认

- 11 GiB：W 4.31 s（最低）、D 38.84 GB、T 0.5802 GB/tok、MemAvailable min 12.24 GiB、VmHWM 预计 ~17.4 GiB；无 pressure_stops。
- 12 GiB：W 10.26 s（拐点），MemAvailable min 11.25 GiB；读量 T 0.5052 GB/tok 最低但速度最差。**结论：11264 MiB 为当前 WSL/32 GiB 宿主机上的最佳安全容量，12 GiB 不采用。**
### 检查点 342 · 11 GiB + 10 线程稳定配置

- `3TgcGg`：RAM cache hits 13,671 / misses 5,294 / evictions 6,457；prefetch issued 2,226 / hits 1,331（59.8%）/ unused 758；MemAvailable min 12.24 GiB、pressure_stops 0；VRAM free（NGL=1、-ngl 8）保持 ~1.56 GiB 安全区。11 GiB + 10 线程为新推荐。
### 检查点 343 · 预取价值与缓存表现

- `JUwNMJ`：RAM hits 13,925/misses 4,983/evictions 6,147，D 37.58 GB（0.3915/tok）、T 0.5557 GB/tok（新低），W 4.23 s；prefetch issued 2,120/hits 1,292（60.9%）/unused 689（32.5%）/declined 72。预取放大 1.42；剩余 unused ~32%，但 0.1 惩罚几乎不改变候选选择，需要更精确的按位置/跨行价值模型。
### 检查点 344 · 显存/内存边界与归一化指标

- VRAM free min：-ngl8+NGL1 1,565 / -ngl9 1,447 / -ngl10 1,281 / -ngl12 1,039 / 草稿NGL2 492 MiB；安全区阈值约 ≥1.4 GiB。-ngl9 读量最低 D 36.49 GB（0.3801/tok）、T 0.5365 GB/tok（0 partial 轨迹）。
- 内存 11 GiB：三连 MemAvailable min 12.24–12.25 GiB，pressure_stops 0，稳定。
### 检查点 345 · UB=2048 的内存与缓存代价

- UB=2048 使 MemAvailable min 从 12.24 降到 11.96 GiB（仍安全，高于 8 GiB headroom），VmHWM 预计 ~18.7 GiB；UB=4096 进一步降到 11.29 GiB 且速度崩。11 GiB RAM 缓存 + UB=2048 是当前安全组合；`DS1214_SPEC_UBATCH=2048` 建议纳入默认。
### 检查点 346 · 内存稳定：16K 上下文 + 11 GiB RAM 仍余 11.9 GiB

- 16K copy（ctx 32768）：MemAvailable min 11.91 GiB、RAM hits 11,414 / misses 4,991 / evictions 6,299、pressure_stops 0；11 GiB 缓存 + UB=2048 + 草稿 NGL1 + ngl9 在长上下文仍安全。
- Retrieval UB=2048：MemAvailable min 11.98 GiB；无 pressure stop。32K copy 运行中，将观察长上下文 KV 增长下余量。
### 检查点 347 · 32K 长上下文内存余量

- 32K copy 全程 MemAvailable min **11.81 GiB**（16K 11.91、8K 11.96），VmHWM 17.88 GiB；11 GiB RAM 专家缓存 + UB=2048 + ngl9 + 草稿 NGL1 在 33K 上下文仍保留 ~11.8 GiB 系统余量。
- RAM 缓存：hits 13,748 / misses 5,181 / evictions 6,421 / pressure_stops 0；prefill 阶段命中 5,637 次省 39.67 GB 物理读；GPU used peak 6,607 MiB、free min 1,342 MiB，无 OOM 或压力回收。
- `/proc/$pid/io` 433.71 GB 与 telemetry（prefill 360.18 + decode 含预取 55.43 = 415.61 GB）差值 18.1 GB 归因于草稿 4 层模型映射、日志和元数据，口径闭合。
### 检查点 349 · VRAM arena 布局、上传与显存预算实测

- 2K copy decode arena：`[ssd_vram_elastic] decode_grow ... before_slots=286 target_slots=384 after_slots=384 added_slots=98 blocks=25`，`async_touch ... blocks=25 bytes=2,883,649,536`，`budget_bytes=2,147,483,648`。
- 上传统计：425–611 uploads、3.17–4.59 GB、`upload_us` 0.90–2.32 s、`upload_wait_us` 19–28 ms（正常）；`async-touch` 轮 `upload_wait_us=10,994,716 µs`（全 arena memset 首次提交计入 drain）。
- warm 无效证据：`PKmjY2` warm(旧temp) `upload_probe first_us=4,169,440.6 µs`、`NDJqQ7` warm(真实 streams) `first_us=6,265,280.3 µs`，与无 warm 对照同量级（arena 尚未分配）；建议保持 `INFERSSD_VRAM_WARM_FIRST_USE=0`。
- `INFERSSD_VRAM_SKIP_PROBE=1`：上传 425 次/3.17 GB/0.91 s、`upload_wait_us=22 ms`，但 block1 decode 12.27 s（out 9.64 s）→ 首次提交转移到首次 kernel/访问，无净收益。
- 加载时 `INFERSSD_VRAM_PRIME_MIB=2816`：prime 2,952,790,016 B，4.31–5.13 s（load 期，请求外）；`Ep8AqB`/`tUeQuA` block1 9.93/9.01 s，Decode 43.35/43.29 s，2.2145/2.2177 tok/s；`/proc/$pid/io` 未受 prime 影响（纯 VRAM）。
- 资源安全：prime 缓冲在加载期释放，不参与 Prefill/Decode 峰值；2K 各轮 content 5/6、草稿 75/75 完全一致。
### 检查点 350 · 真实任务资源与稳定性

- 4 个真实任务全程无 OOM、无 guard 触发、服务器正常退出（pgrep 0）；模型 8K 长文 `prompt_n=8438` 与 `ctx=16384` 配置正常。
- `zUizMA` 异常轮显示系统噪声/外部干扰会显著改变 block1 wait（6.49 s）与 draft_ms（5.2 s），后续 A/B 需配对并剔除受干扰轮次。
- 128K 验证使用 `run-spec-eval-128k.sh`（ctx=132096）、`DS1214_SPEC_TIMEOUT=1800`、RAM 11264 MiB / host 20480 MiB、prime 2816；KV 缓存为固定 SWA/non-SWA 窗口（32K 时 CUDA 18 MiB + CPU 72 MiB），内存预算预计可容纳（待实测）。
### 检查点 351 · 128K 长上下文内存与三级缓存

- 128K `tHrZzd` 全程：MemAvailable min **11.19 GiB**、VmHWM max **18.67 GiB**、GPU used max 6,696 MiB / free min 1,253 MiB；无 OOM/evict 失控（RAM cache hits 11,685 / misses 3,128 / evictions 4,387 / admitted 22.83 GB）。
- KV 缓存为固定 SWA/non-SWA 窗口（32K 时 CUDA0 18 MiB + CPU 72 MiB），128K 上下文不线性膨胀；`decode_grow free_before=2,464,153,600`（2,350 MiB）仍可分配 384 槽（2.88 GB）；prime 2816 在 128K 下 probe `first_us=8.005 s`（此轮 prime 未降低 probe 首遍，与 2K 不同——冷缓存/显存压力）。
- decode 遥测：demand 108.84 GB、decode 读 23.48 GB（0.4891 GB/tok）、含预取 33.14 GB（0.6904 GB/tok）、预取 1,309 issued / 878 hits（67.1%）/ ready 98.6% / amp 1.412 / reader_busy 9.15 s / wait_io 15.55 s（324 ms/tok）；`/proc/io` 1,281.45 GB（与 telemetry 差 16.61 GB）。
- 结论：128K 在 8 GB VRAM / 32 GB RAM 预算内可安全完成，为 256K 预留了内存参照（KV 固定窗口、主要增量在 prefill 时间）。
### 检查点 352 · 差量回滚内存/资源注记

- delta 路径为纯元数据/宿主 KV 索引裁剪（`seq_rm` + `keep_first`），不增加显存或内存占用；32K/128K 全程无新增 guard 触发。
- 运行时日志 `trim_ms` 0.04–0.41 ms（128K）量级，相对单块 1.7–20 s 可忽略；回退时仍走原 checkpoint restore+replay，行为与第三阶段一致。
### 检查点 353 · 资源：普通解码 vs DSpark 与影子/自适应运行

- 普通解码（spec-type none）MemAvailable min 12.68–12.70 GiB、VmHWM 16.6 GiB；DSpark（加载 MRE 草稿）12.48–12.55 GiB、VmHWM 17.4 GiB（+~0.8 GiB 宿主、+草稿模型显存）。
- 自适应/影子运行均正常结束、无 guard 触发；`run-stage4-eval.sh` 首次 lookahead 崩溃为源码断言（`next_rows>0`），修复后无崩溃，见 CP353 §5。
### 检查点 355 · 128K lookahead 内存与缓存

- `mLVrA4`：MemAvailable min **11.18 GiB**（基线 11.19）、VmHWM 18.65 GiB（基线 18.67）、GPU 正常（无 guard/崩溃）；lookahead 预读全部经 RAM cache 额度（11,811,160,064 B）管理，未造成额外内存压力；decode demand 23.11 GB（0.4815 GB/tok，与基线 0.4891 同量级；token 流 idx32 后不同）。

## 4 · 主存容量和解码预读深度的独立作用（CP493）

在同一版五片服务上固定 2048 输入、128 输出、DSpark 宽 5 和 3 个读取线程，关闭预填 lookahead。四档主存各测深度 0、2、4、16。下表每格先列生成 tok/s，再列包含预读的 GB/tok。16 次逐 ID 相同。各格单次，后续换序统计单列。

|主存 MiB|0|2|4|16|
|---:|---:|---:|---:|---:|
|0|2.202 / .9164|2.203 / .9148|2.187 / .9212|2.244 / .9148|
|1280|2.330 / .8603|2.365 / .8801|2.525 / .8926|2.150 / .9301|
|4096|2.697 / .7017|2.759 / .7130|2.805 / .7336|2.882 / .8504|
|8192|3.124 / .5364|3.317 / .5389|3.340 / .5657|3.064 / .6560|

零缓存时预读无可用主存槽，全部四格实发为零。8 GiB 的深度 2 比关闭预读多读 0.5%，每个 token 的等待从 99.3 降到 88.1 ms。深度 16 将按需降到 .3788 GB/tok，但额外预读达到 .2772，等待又回到 99.3 ms。用 [逐次结果](../evidence/CP493-matrix.json) 的命中、等待和字节分项对照 [专家集合](../evidence/CP493-sets.json)。主存高水位分别在 6.64–6.66、7.90–7.92、10.65–10.66、14.64–14.67 GiB。
