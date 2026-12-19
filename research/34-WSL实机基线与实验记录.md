# 34 · WSL 实机基线与实验记录

## 预检与复现入口

- 目标：对现有 UD-IQ1_S 五分片做单流完整 Top-6 基线，再验证异构、缓存、批次、长上下文。CPU/GPU 实验串行；服务只监听回环。大型下载前核实直连，新模型权重需事先同意。
- 环境：Arch WSL2，用户 `lin`，内核 `6.6.114.1-microsoft-standard-WSL2`，来宾 25.44 GiB RAM，空载可用约 24.7 GiB，7 GiB swap。宿主 RTX 4070 Laptop、8188 MiB，空闲约 6180–6887 MiB，Windows 驱动 596.36、驱动 CUDA 上限 13.2；来宾初始无 CUDA 编译器。GCC 16.2.1 已安装。D 盘约 63.2 GiB 物理余量，Arch VHD 在 `WSL 虚拟磁盘`；ext4 报出的约 637 GiB 不代表有对应宿主余量。
- 模型目录 `/home/user/models/ds1214/UD-IQ1_S/`，在 `/dev/sdd` ext4。五片长度与第 22 章逐一匹配。完整 SHA-256 是用户交接前核验，本轮暂复核文件大小；未重复顺读 233 GB。
- O_DIRECT/读环探针（本地记录 `benchmarks/wsl-baseline/probe-io.c`） 已用 GCC `-Wall -Wextra -Werror -O2` 构建，实际对第 2 片 1 MiB 对齐预读成功；以 `lin` 创建 io_uring，SQ=8/CQ=16，features=0x3fff。`RLIMIT_MEMLOCK` 软硬均 65536 KiB。生产环提交和固定缓冲仍由原生引擎验证。
- 工具引导（本地记录 `benchmarks/wsl-baseline/bootstrap-tools.sh`）：Arch 已同步数据库提供固定 SHA-256 与签名。CMake 4.5.1（16,249,521 B）从 TUNA 直连，Ninja 1.13.2 和另外三项使用现有包缓存。五项均通过 SHA-256 及 Arch 签名，解包至 `/home/user/ds1214-lab/toolroot`，CMake/Ninja 的 `--version` 已执行通过。

## 引擎与网络

固定候选 [InferSSD `7da63328`](https://github.com/wici-ai/inferssd/tree/7da63328aa6d46462cc29ca2a6101402dca167dc)；源码下载脚本（本地记录 `benchmarks/wsl-baseline/bootstrap-source.sh`）。官方最新发行 `261211.614` 无 Linux 单文件发行包。固定候选有 `linux-cpu` 和 `linux-cuda` 原生 preset，CUDA 显式构建 8.9。上游 Linux 使用内核 io_uring，不需 liburing；`host.budget_mib` 仅 Darwin/Windows，不能照搬旧路线。生产专家路径硬要求 O_DIRECT。配置与路径证据：[registry](https://github.com/wici-ai/inferssd/blob/7da63328aa6d46462cc29ca2a6101402dca167dc/engine/ggml/src/ggml-ssd/settings/registry.def)、[单读环 ADR](https://github.com/wici-ai/inferssd/blob/7da63328aa6d46462cc29ca2a6101402dca167dc/docs/architecture/adr/0005-one-read-ring.md)、[生产索引](https://github.com/wici-ai/inferssd/blob/7da63328aa6d46462cc29ca2a6101402dca167dc/engine/ggml/src/ggml-ssd/store/index.cpp)。

直连 Git smart HTTPS 返回 TLS EOF；codeload 的 90 秒 GET 实际收到 2,617,377 B，属于传输慢。随后通过代理获取 InferSSD 源码，归档 **35,182,415 B**（约 33.55 MiB），平均传输率约 5.82 MB/s，通过 `gzip -t` 后解包。归档 SHA-256 `260e0fd48931c1afc9694a288f97a5be7ec8a94c54067902ef1446b3b2aec8e9`。GitHub 递归树列出的 3313 个 blob 合计 137,467,754 B。CPU 基线构建入口：build-cpu.sh。所有源和工具下载只写独立工作区；模型文件始终只读。

## 基准口径（冻结前草案）

两种独立排序：固定输出 token 权重 `w_d`，按 `1/sum(w_d*sum(T_d)/sum(N_d))`；固定请求比例 `p_d`，按 `sum(p_d*mean(N_d))/sum(p_d*mean(T_d))`，另报秒/请求。输入、输出、端到端和缓存命中拆开。例：长任务 24 tokens，A/B 耗时 6/8 s；短任务 4 tokens，A/B 为 2/1 s。各一件 A/B 为 3.500/3.111 tok/s；固定两类各半输出（长一短六）变为 2.667/3.429 tok/s。固定输出长桶占比 75% 时打平。普通解码与草稿都按同一预算允许近期专家复用，草稿驻留和探测成本单列。

首轮门槛：原生可执行、facts 确认为 `deepseek41`、五片、40×384 选 6、读取与分配后端日志、可复现短提示连续输出；随后补模板多轮和短文本正确性。

## 第一阶段 · CPU 原生构建与短测

固定候选在 GCC 16.2.1 构建通过，356 个构建步骤；构建日志（本地记录 `benchmarks/wsl-baseline/build-cpu-20261215T132224Z.log`）与引擎设置架构（本地记录 `benchmarks/wsl-baseline/cpu-schema-20261215T132224Z.json`）。GitHub 压缩归档不含 `.git`，版本输出 `InferSSD (unknown)`；版本以固定归档 SHA、提交 URL 和本地二进制记录绑定。实机 facts JSON（本地记录 `benchmarks/wsl-baseline/cpu-facts-20261215T132634Z.json`） 通过 facts-cpu.sh 门槛：5 个分片、`deepseek41`、40 层、384 选 6。原生 SSD 探针（本地记录 `benchmarks/wsl-baseline/cpu-ssdprobe.json`） 在第 2 片上 2,306,048 B 读取 QD1/4/16 为 2.258/3.101/3.045 GB/s，在 4096 B 时为 20.73/79.33/248.0 MB/s；一次扫描、每点最多 128 MiB 或 2 秒。首个完整 CPU smoke 脚本（本地记录 `benchmarks/wsl-baseline/smoke-cpu.sh`） 使用单流 2048 上下文，关闭投机、预取与 GPU，8 个计算线程，Linux 内存 headroom 8192 MiB，且监测内存与换页数据。

### 首次端到端通过

启动命令（本地记录 `benchmarks/wsl-baseline/cpu-smoke-20261215T132808Z-v7YwuM/command.sh`） · 设置（本地记录 `benchmarks/wsl-baseline/cpu-smoke-20261215T132808Z-v7YwuM/settings.ssd`） · 响应（本地记录 `benchmarks/wsl-baseline/cpu-smoke-20261215T132808Z-v7YwuM/completion.json`） · 路由 JSONL（本地记录 `benchmarks/wsl-baseline/cpu-smoke-20261215T132808Z-v7YwuM/telemetry.jsonl`） · 资源采样（本地记录 `benchmarks/wsl-baseline/cpu-smoke-20261215T132808Z-v7YwuM/resources.tsv`）。原始 `server.log` 包含非 UTF-8 字节，解析时应用替代解码并保留原件。

输入 `The capital city of France is` 生成 ` Paris.`，token IDs `[11111,16,1]`，末位 EOS。6 输入 token 耗时 2434.446 ms，2.465 tok/s；引擎口径 3 采样 token、1645.871 ms、1.823 tok/s，HTTP 总耗时 4.086 s。对外可见输出是 2 个 token。仅短烟测，尚无稳定吞吐。预填充与继续生成均实际执行。生成侧两次 forward 的 80 条逐层事件均为六个不同专家，成功且 `gpu_device=-1`；每次 720 请求，应用层直读 1.80335/1.80344 GB，等待 I/O 468.46/472.60 ms、路由专家计算 110.10/108.51 ms、逐层 wall 和为 619.55/622.81 ms。逐层分项与服务器吞吐计时边界不同，不能直接相加为请求总耗时。CPU 延迟专家 mmap 确认 active=1；Engram 103 GiB 的映射已启用 MADV_RANDOM。Linux 观测峰值 RSS 6,642,172 KiB（6.33 GiB），`VmSwap=0`，运行结束后无留存 server 进程。

**发现的第一处调优入口：** 两个 decode forward 的所有专家均未命中缓存；日志给出 `auto_budget=0 ... binding=unreadable`，同时系统余量约 16.46 GiB。Arch 此时 PID 1 为 WSL init，当前进程 cgroup `0::/`，cgroup v2 根有 `memory` controller 但无自身 `memory.max/current`。`ledger.h:217–255` 只在找到有限、可读的内存上限后设置 cgroup 预算；`expert-cache.h:556–566` 要求这个预算可读，`geometry:1088–1102` 因此将自动缓存容量定为零。用户级 `systemctl --user is-system-running` 返回 `offline`，`lin` 对 cgroup 根没有写权限。上游支持的入口为带 `MemoryMax` 的 systemd scope（见 `docs/development/testing.md`、`bench/native_linux.py`）。

### 64 输出 token 的同路由预取诊断

请求夹具（本地记录 `benchmarks/wsl-baseline/decode64.json`）为英文叙事，固定贪心与 64 个输出 token，屏蔽 EOS，17 输入 token。两次都重新启动相同二进制，2048 context、8 CPU 线程、SSD 读取，唯一设定差为 `prefetch.depth`。按顺序运行 A→B，一次配对。

| 设定 | PP tok/s | TG tok/s | HTTP 秒 | 仅生成前向专家读盘 | 路由每步等盘中位数 | 峰值 RAM RSS |
|---|---:|---:|---:|---:|---:|---:|
| 0（本地记录 `benchmarks/wsl-baseline/cpu-decode64-20261215T133752Z-p2iUHW/completion.json`） | 3.023 | 1.235 | 57.457 | 113.616 GB | 458.680 ms | 6.354 GiB |
| 16（本地记录 `benchmarks/wsl-baseline/cpu-decode64-20261215T133859Z-JU9Hsj/completion.json`） | 3.101 | 1.252 | 56.599 | 113.616 GB | 469.323 ms | 6.353 GiB |

两次全部 64 输出 ID 相同，63 个生成前向、每次 40 层的 2,520 条记录中每层的六专家顺序也相同。总需求读取严格相同（113,615,847,424 B、45,360 请求），RAM hits=0、misses=15,120、VmSwap=0。在深度 16 时有 14,742 个实际提示项，全部 `no_slot`，`issued=0 reader_bytes=0`，所以这组约 1.4% TG 差值不能记为预取收益；有无 RAM 槽才是下一项对照。`cpu-sink.cpp:692–699` 对下一层候选的存储目标明确是该层 RAM cache slots。

对同一真路由重放，前一行的六专家槽可以覆盖下一行 **35.733%** 的路由选择（62 个相邻 token 对、40 层，每层只比较自己的专家集合）。这为完整计算下的近期复用提供了可测试目标；实机能回收多少读盘时间取决于槽保留、调度和 GPU/CPU 分工。完整路由、原始日志、请求和资源记录保存在两个上述运行目录。


## 第二阶段 · CUDA 工具链与隔离构建

CUDA 下载与校验脚本（本地记录 `benchmarks/wsl-baseline/bootstrap-cuda-redist.sh`） 固定 NVIDIA 12.9.1 redist 清单中的 nvcc、cudart、CCCL、cuBLAS 共 1,017,224,312 B。四个包均按实际字节数及 NVIDIA SHA-256 通过。D 盘物理余量约 63 GiB。

GCC 14（本地记录 `benchmarks/wsl-baseline/bootstrap-gcc14.sh`） 与 glibc 2.36 sysroot（本地记录 `benchmarks/wsl-baseline/bootstrap-glibc236.sh`） 通过 Debian 签名 InRelease、索引摘要与包摘要三层校验，均在用户实验路径。GCC 16 不在 CUDA 12.9 的支持范围；GCC 14 配 Arch glibc 2.44 有六个声明异常规范冲突（sinpi/cospi/rsqrt 各 float/double）；2.41 仍有 sinpi/cospi 的四项。2.36 完成设备和主机编译；隔离 sysroot 内将原绝对 loader 链接改为相对，使用 shared cudart、显式 CUDA lib 目录和 sysroot `-rpath-link` 完成链接。

最小 CUDA 探针（本地记录 `benchmarks/wsl-baseline/probe-cuda.cu`） 在 RTX 4070 Laptop `sm_89` 上通过：CUDA kernel 写入 21，cuBLAS 拷贝及乘二，回读严格等于 42。运行使用本机 glibc，`LD_LIBRARY_PATH` 仅添加 CUDA 和 WSL 驱动库。InferSSD 的 GPU 构建脚本（本地记录 `benchmarks/wsl-baseline/build-cuda.sh`） 使用原生 GCC 16 编译常规 C/C++ 文件、GCC 14 加隔离 sysroot 编译 CUDA 主机部分，固定 `89-real`。首次 CMake 配置通过、期间进程等待 Windows 挂载的 9p RPC；构建脚本将 PATH 限为实验依赖和 Linux 路径。原生 CUDA 目标已构建，在 2K 上下文完成单流短测和 64-token 对照，结果见下。

### CUDA 链接诊断与重建

首次全量构建日志（本地记录 `benchmarks/wsl-baseline/build-cuda-20261215T135601Z.log`）显示 CUDA 设备对象已编译，失败位于共享库由 Arch C++ 链接器链接时：CMake 在 CUDA ABI 探测中记录了 Debian `--sysroot` 的隐式链接目录，又把它传播给了原生 C++ 链接。旧的 `libm.so` 脚本把绝对 Debian 路径传给不使用该 sysroot 的链接器，因此无法找到 `libm.so.6`、`libmvec.so.1`。构建脚本通过 CMake 4.5 的 `CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES_EXCLUDE` 剔除九个隔离宿主目录，`--refresh-abi` 只在重新探测既有树时使用。保留显式 CUDA 库目录及 nvcc 的宿主编译 sysroot。重建日志（本地记录 `benchmarks/wsl-baseline/build-cuda-20261215T140549Z.log`）已记录 `libggml-cuda.so` 链接通过。

### 独立记录 · 真实路由的逐层 LRU 重放

重放脚本（本地记录 `benchmarks/wsl-baseline/replay-cache.py`）及数表（本地记录 `benchmarks/wsl-baseline/decode64-lru-replay.json`）以 CPU 无预取的 63 个生成前向做冷启动、逐层按请求整组查找/更新，使用每角色最坏页对齐占用，不包括引擎额外元数据。6/12/20/28 槽每层对应 1.681/3.362/5.603/7.844 GiB 与 35.19%/47.44%/57.29%/62.84% 字节命中。重放仅预测这条轨迹下可规避的专家读取，实际准入、重用、等盘与吞吐须成对测量。

### CUDA + SSD 短测与 64-token 对照

原生服务端构建成功，`--list-devices` 识别 CUDA0（RTX 4070 Laptop，sm89，8187 MiB，VMM 可用）。构建日志（本地记录 `benchmarks/wsl-baseline/build-cuda-20261215T140549Z.log`）末尾记录服务端 SHA-256 `1a7f0b547a966eab3e770dfaa40d64b17cad2d77fc8ba9cd8e343305fa1e0bc3`。

`-ngl 8` 实际卸载 7 个重复层及输出层。模型 CUDA 缓冲 1382.16 MiB，计算缓冲 27.69 MiB。短句 响应（本地记录 `benchmarks/wsl-baseline/cuda-smoke-20261215T141017Z-NAgwG5/completion.json`） 正确接上 `Paris.`，随后继续生成到 16 个 token；CPU 版本在句点后采样 EOS。两者都是完整 Top-6。逐层遥测 `gpu_device` 由 `cpu-sink.cpp:3490` 按全局 CUDA 配置填写，不能用它统计 GPU 执行了哪些路由专家；本轮 `vram.budget=0`，`vram_hits=0`。

| 配置 | Prefill tok/s（17 输入） | Decode tok/s（64 输出） | 请求耗时 | RSS 峰值 |
|---|---:|---:|---:|---:|
| CPU，预取 0 | 3.023 | 1.235 | 57.457 s | 6.354 GiB |
| CUDA `-ngl 8`，配对日志（本地记录 `benchmarks/wsl-baseline/cuda-decode64-20261215T141109Z-A7YOBV/completion.json`） | 2.844 | 1.104 | 63.943 s | 5.781 GiB |

两组 2,520 条生成层事件均为不同的 6 个合法专家，读请求均为 45,360，专家直读量分别为 113,615,847,424 B 与 113,615,540,224 B；每前向等盘中位数 458.680/465.255 ms，专家计算 114.241/110.240 ms。CUDA 全设备显存采样初始/峰值 1300/2893 MiB，峰温 55°C，进程无换页。生成 token 首个差异位置为 14（CPU 3214 / CUDA 3165）；生成 trace 在已消费相同 token 的 position 17，层 0 的顺序不同，层 2 的集合不同。两种输出语义连贯；具体首个数值偏离的图节点与 logit 间距尚未测量。此单次配对的 TG 低 10.6%，同时权重读量几乎相同，优先验证 RAM 槽；该 GPU 配置保留为后续对照。

### 显存专家缓存：弹性配置与有上限配置

用户级 systemd scope 复查：`systemd-run --user --scope -p MemoryMax=15G -p MemorySwapMax=0 /usr/bin/true` 返回 `Failed to connect to user scope bus ... No such file or directory`。本节先使用原生离散 CUDA 专家缓存，三组的 RAM 专家命中均为零。与 CUDA `-ngl 8` 基线使用相同请求字节、采样和输出上限，均完成 64 输出 token、63 次生成前向、2520 条成功的完整 Top-6 层事件。每项一次，输出内容及路由轨迹有分歧，按同请求性能作初步比较。

| CUDA `-ngl 8` | PP tok/s | TG tok/s | HTTP 秒 | 生成专家请求读取 GB | 生成 VRAM 命中 | 每步等盘中位数 | 采样最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无专家缓存 | 2.844 | 1.104 | 63.943 | 113.616 | 0/15120 | 465.26 ms | 5056 MiB |
| 2 GiB 基础预算，默认弹性（本地记录 `benchmarks/wsl-baseline/cuda-decode64-20261215T141618Z-5mLwQd/completion.json`） | 2.793 | 1.752 | 42.622 | 49.504 | 8573/15120 | 173.60 ms | 54 MiB |
| 2 GiB 基础预算，384 槽，预留 1024 MiB（本地记录 `benchmarks/wsl-baseline/cuda-decode64-20261215T141829Z-5uPkoY/completion.json`） | 2.809 | 1.422 | 51.065 | 65.015 | 6494/15120 | 242.34 ms | 2521 MiB |

无槽位上限的一次测试，原生 `reason=allocated` 报 750 槽、容量 5,630,238,720 B，2 GiB 只是基础预算。384 槽档原生日志为 2,883,649,536 B；最低显存余量满足 1024 MiB 预留，生成专家读量较无缓存下降约 42.8%，TG 提升约 28.8%。`vram-tier.cpp:1116–1117` 的实际逻辑把增长上限约束为 `min(logical_max,max(base_slots,elastic_max_slots))`；因此要将基础预算与槽上限一起验算。本轮基础 286 槽小于 384。当前脚本在启用 GPU 专家缓存时默认写入 384 槽和 1024 MiB 预留。后续用该档开展更长任务、缓存分层研究与混合任务计分；原始三组记录用于归因与复现。

### 512-token Prefill / 32-token Decode 配对

流式采集脚本（本地记录 `benchmarks/wsl-baseline/run-prefill512.py`）用原生 `/tokenize` 生成固定 512 个输入 ID，SSE 记录首个输出 token 到达及每个输出事件；两次 `request.json` 字节完全一致，零提示缓存，固定 Greedy + 32 输出预算。配置均 `-ngl 8`, `ctx=2048`, `b=ub=128`；因基线服务停止后立即复用 18088 时绑定失败，缓存档使用 18089，串行运行。两组均成功输出 32 个相同的 token ID，生成阶段 31×40 条事件的六专家列表完整合法。

| 配置 | Prefill tok/s | TTFT | Decode tok/s | 后 16 token tok/s | HTTP 总时间 | 峰值 RAM RSS | 采样最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无专家缓存（本地记录 `benchmarks/wsl-baseline/cuda-prefill512-20261215T142247Z-ZqwS36/client-timings.json`） | 7.459 | 68.644 s | 1.059 | 1.026 | 98.859 s | 5.833 GiB | 5082 MiB |
| 384 槽，预留 1024 MiB（本地记录 `benchmarks/wsl-baseline/cuda-prefill512-20261215T142721Z-rhbga0/client-timings.json`） | 9.832 | 52.077 s | 1.240 | 1.235 | 77.880 s | 5.858 GiB | 2618 MiB |

后 16 token 以第 16 到第 32 个流式 token 的到达时间差测量。两组无换页。引擎的 prefill 层事件还包括请求前的探测，累计报告的 expert read 为 140.084/140.093 GB，基本相同；GPU routes 计数 0/53,629。因此 PP 提速不能归因于少读专家，后续应复测并分解 GPU 分组执行与读算重叠。生成需求读取 55.906/38.052 GB，VRAM 命中 0/2401 次（7440 次路由选择）。首词提前 16.567 s、请求总耗时少 20.979 s。每档单次，未测逆序与长时间热稳定。

### 混合任务计分实测初版

使用两条预先固定输出长度的请求：17→64 和 512→32。两种 CUDA 配置均 `-ngl 8`；含 Prefill 的时间用客户端请求墙钟，不含启动，单独列引擎 Decode。固定输出 token 权重各半对应秒/token 按桶平均；固定请求各半对应一条短提示任务加一条长提示任务。这里对不同请求独立启动得到的测量重加权，跨请求缓存和请求序列效应需要做交错实测。

| 配置 | 固定输出比例：端到端 tok/s | 固定任务比例：端到端 tok/s | 固定任务比例：秒/请求 | 固定输出比例：仅生成 tok/s | 固定任务比例：仅生成 tok/s |
|---|---:|---:|---:|---:|---:|
| 无专家缓存 | 0.4892 | 0.5897 | 81.401 | 1.0812 | 1.0888 |
| 384 槽 | 0.6189 | 0.7445 | 64.472 | 1.3249 | 1.3558 |

本配对两种计分都偏向 384 槽。17→64 样本的输出分歧见前节，512→32 的输出一致。下一步需要放大输入长度，并以相同文档型输入验证 `-ub` 的专家复用收益；按上下文参数逐级试验。

### 1024-token Prefill：128 对 256 微批

两次请求的 1024 个输入 token、采样参数、输出预算及 SSD 设置逐字节相同。`-c 2048 -b 256 -ngl 8`、384 槽与 1024 MiB 显存预留固定，微批 `-ub 128/256` 各一次，同一引擎、独立回环端口。流式客户端的长度扩展先以本地 HTTP 夹具复现旧实现收到 1024 仍只发送 512，再通过 512/1024 两档验证；本表是实机端到端证据。

| 微批 | 真实微批数 | Prefill tok/s | 输入阶段专家读取（含启动探测） | TTFT | Decode tok/s | 后 16 token tok/s | 请求墙钟 | RAM 峰值 | 采样最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128（本地记录 `benchmarks/wsl-baseline/cuda-prefill1024-20261215T143216Z-Wpjqsc/client-timings.json`） | 8 | 10.471 | 270.950 GB | 97.792 s | 1.402 | 1.446 | 120.612 s | 5.879 GiB | 2695 MiB |
| 256（本地记录 `benchmarks/wsl-baseline/cuda-prefill1024-20261215T143423Z-ddAW2A/client-timings.json`） | 4 | 17.638 | 164.808 GB | 58.058 s | 1.380 | 1.428 | 81.251 s | 5.916 GiB | 2694 MiB |

微批事件按 `ssd.prefill.layer` 的 `n_tokens` 和 40 层核对；两组各额外记录 80 条单行探测事件。累计 PP GPU 路由执行计数 106,354 → 162,736。两组的 32 个输出 ID 一致；31×40 个生成层事件的六专家列表都完整合法。生成专家读取 38.684/38.176 GB，VRAM 命中 2328/2390，VmSwap=0，采样温度峰值都是 57°C。本配对 PP 吞吐提升 68.4%，首词提前 39.73 s，输入阶段专家读取下降 39.2%。下一档优先 reverse-order 复测并将输入放大到 4K，以检查较长请求的读量、微批与显存曲线。


### 1024-token 微批逆序复测：256 → 128

相同引擎、1024→32 Greedy 请求、`-c 2048 -b 256 -ngl 8`、384 槽，独立端口 18092/18093 串行。四次的请求 SHA-256 均为 `2db9542b96bb596e8e1bf3a7f6d961b9f2cf73b21317b176908eccefcfabda87`，SSD 配置 SHA-256 均为 `5e9fd77b53c1734f5b251edcb342b0a980f5160484a1f2e94bfa44348007ce71`。正规化归档命令后，实验参数仅微批不同。正式 PP 读量按 `ssd.prefill.layer` 排除 2×40 个单 Token 探测事件（每次共 3.607 GB）。

| 逆序档 | 实际微批数 | PP tok/s | 正式 PP 专家读 GB | TTFT | TG tok/s | 后 16 tok/s | 请求墙钟 | 峰值 RSS | 最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256（本地记录 `benchmarks/wsl-baseline/cuda-prefill1024-20261215T143912Z-F2q2vO/client-timings.json`） | 4 | 17.514 | 161.855 | 58.469 s | 1.401 | 1.425 | 81.319 s | 5.915 GiB | 2713 MiB |
| 128（本地记录 `benchmarks/wsl-baseline/cuda-prefill1024-20261215T144040Z-HeIwrt/client-timings.json`） | 8 | 10.749 | 266.151 | 95.264 s | 1.369 | 1.416 | 118.641 s | 5.878 GiB | 2804 MiB |

两种顺序下，256 相对 128 的 PP 吞吐是 **1.63–1.68×**、正式 PP 专家读量少 **39.2–39.7%**、TTFT 缩短 **36.80–39.73 秒**；两次/档的算术平均 PP 分别是 10.610、17.576 tok/s。这是两对观测的范围。生成 TG 四次为 1.369–1.402 tok/s，差异方向随顺序而变。逆序两组生成读取各为 38.034/38.545 GB、VRAM 命中 2411/2343 次，峰温 55/57 °C，进程无换页、服务已退出。

正确性核查：四次都是 1024 已评价输入、零提示缓存、32 个相同的输出 ID，全部 4,960 条生成层事件均成功且每层恰好 6 个不同的合法专家。按位置和层比较，专家集合在任意两次间有 587–672/1240 项不同；同微批重复也有差异。该田野结果支持此提示上的输出一致与微批性能排序；确定性路由和更广泛的语义质量仍待验证。下一步把 256 微批基线扩到精确 4096 输入，在至少 8192 配置上下文中分开记录实际填充、KV 分配、计算工作区与 TTFT，再决定是否试 512 微批。


### 4096-token 实填：配置与边界验证

沿用 384 槽、1024 MiB 显存预留、`-ngl 8 -b 256 -ub 256`；把配置上下文设为 8192，给 4096 输入与 32 输出留足空间。4K 夹具只在旧文档 60 条后追加记录；512/1024 档的文本保持字节内容一致。循环访问真实 `/tokenize` 后截取精确 ID 数量，`/completion` 验证评价输入数、零提示缓存、输出数和停止原因。局部 HTTP 夹具在改动前对 4096 因旧白名单失败，改动后 512、1024、4096 都通过；`bash -n` 以及三组不合预设的 4K 配置拒绝检查通过。4K 客户端 socket 空闲时限为 420 秒、外层请求总时限为 465 秒，常规 3 GiB RAM 护栏适用。启动前 Windows D 盘实际余量约 63 GiB，WSL 可用 RAM 约 24 GiB、无换页。

```bash
logs=/workspace/research/benchmarks/wsl-baseline
DS1214_BENCH_PORT=18094 DS1214_BENCH_UBATCH=256 bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" prefill4096 0 8 CUDA0 2048
```

**实机结果：**原始流式计时（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T144622Z-xQG1uS/client-timings.json`）、响应（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T144622Z-xQG1uS/response.sse`）、逐层遥测（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T144622Z-xQG1uS/telemetry.jsonl`）、服务日志（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T144622Z-xQG1uS/server.log`）。请求 SHA-256 `359606805e2ad756a986d92a94ada6adfe65c812059b0403c34b51e4dedb99af`，前 1024 ID 与既有基线逐项相同。引擎报告实际评价 4096、零提示缓存、32 生成、按长度停止；40 层各通过 16 次正式 256-token 微批，外加两次启动探测。31×40 条生成层事件按位置完整，每条含 6 个不同合法专家。流式输出接续了维护记录，包括 87 分钟以及第 137 条的仓库台灯，和文本生成规则吻合；当前夹具用于性能及连贯性验证，长程位置检索需专门夹具。

| 实填 | 配置上下文 | Prefill | TTFT | 生成 | 后 16 token | 请求总计 | 正式 PP 专家读量 | 生成专家读量 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 输入 + 32 输出 | 8192 | 18.160 tok/s | 225.557 s | 1.320 tok/s | 1.344 tok/s | 249.801 s | 616.146 GB | 36.934 GB |

PP 读量排除 3.607 GB 探测，正式 PP 约 38.51 GB/微批；1024 微批 256 的两次实测为 40.30/40.46 GB/微批。对任务与长度的推广需另测。进程峰值 RSS 6.032 GiB，VmSwap=0，最低来宾 `MemAvailable` 23.542 GiB；全设备显存采样峰值 5234 MiB、最低空闲 2715 MiB、峰温 61 °C。结束时引擎 `context` 栏为主机 56 MiB、CUDA 3 MiB（整数栏，启动分项日志显示 CUDA 原始 KV 为 3.50 MiB）；同档 1024→32 为主机 26 MiB、CUDA 3 MiB。显存计算缓冲从 28.19 到 45.63 MiB，最后 CUDA_Host 计算缓冲 19.50 MiB。源码 `llama-kv-cache-dsv4.cpp:1118–1137,1560–1580` 分配并汇总活动 KV 和 compressor state，`llama-context.cpp:2440–2490` 单独维护图计算预留长度；启动所打印的规划及活动 KV 两组不能累加，分项与 RSS/设备峰值分别报告。服务已经退出。

下一项做固定 4096→32、配置上下文 8192 的微批对照；令逻辑批固定 512，先用 `-b 512 -ub 256` 桥接，再比较 `-b 512 -ub 512`，核对实际放行批大小、读量、语义、显存余量。这能检验进一步减少重复读盘的收益，同时隔离 `-b` 改动。


### 4K 微批扩展：同逻辑批对照

`smoke-cpu.sh` 的 4096 模式接受 `(逻辑批, 微批)=(256,256),(512,256),(512,512)`，前一组合仍为默认。`DS1214_BENCH_BATCH` 只在这一模式生效。启动边界测试在旧版捕获未应用新逻辑批与拒绝 512 微批，新版十组接受/拒绝及兼容性配置和 `bash -n` 均通过。实验仍固定 8192 配置上下文、384 专家槽、相同模型和解码请求。复现顺序如下：

```bash
logs=/workspace/research/benchmarks/wsl-baseline
for ub in 256 512; do
    port=$((18094 + ub / 256))
    DS1214_BENCH_PORT=$port DS1214_BENCH_BATCH=512 DS1214_BENCH_UBATCH=$ub bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" prefill4096 0 8 CUDA0 2048 || break
done
```

| 逻辑批/微批 | 正式微批数 | PP tok/s | TTFT | 正式 PP 专家读 GB | 生成 tok/s | 后 16 tok/s | 请求墙钟 | 峰值 RSS | 最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256/256 历史（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T144622Z-xQG1uS/client-timings.json`） | 16 | 18.160 | 225.557 s | 616.146 | 1.320 | 1.344 | 249.801 s | 6.032 GiB | 2715 MiB |
| 512/256 桥接（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T145347Z-Zda30d/client-timings.json`） | 16 | 18.096 | 226.353 s | 616.542 | 1.265 | 1.314 | 251.655 s | 6.033 GiB | 2189 MiB |
| 512/512（本地记录 `benchmarks/wsl-baseline/cuda-prefill4096-20261215T145805Z-DgCc9o/client-timings.json`） | 8 | 30.319 | 135.099 s | 356.401 | 1.297 | 1.310 | 159.781 s | 6.099 GiB | 2623 MiB |

相同请求与设置逐字节核验；三者都实际评价 4096、零提示缓存、限长 32、输出 ID 完全相同。生成 3720 条逐位置逐层的记录全部为完整 Top-6；各配对专家集合差异 632–668/1240。两组新实验无换页、峰温分别 68/69°C，设备全量显存采样包含桌面负载。`512/512` 引擎结束时 `context` 主机/CUDA 整数分项为 64/5 MiB，计算缓冲 CUDA/CUDA_Host 为 46.25/20.06 MiB。相同逻辑批时，512 微批将 PP 吞吐提高 67.55%、正式 PP 读量减少 42.19%，TTFT/请求墙钟各少 91.25/91.87 秒。生成读量 37.248→36.925 GB，后半段速率基本相同。该单次配对用于选择 8K 候选基线；显存峰值的组间返差需结合设备背景波动复核。服务已退出。


### 8192-token 实填：固定 512 微批、16K 配置上下文

保留 4K 基准文本，在其末尾继续追加记录，实际请求由模型 tokenizer 编码并截取 8192 个整数 ID。运行后核对 4K 输入 ID 前缀、真实评价长度、输出和逐层遥测。修改前，本地 HTTP 夹具对 8192 命中旧白名单，启动器也无此档；修改后精确 4096/8192 HTTP 请求、旧文本前缀、四组 8K 启动边界和 `bash -n` 均通过。保持 `-ngl 8`、384 专家槽、1024 MiB 显存预留和原有 RAM 护栏；新增档的客户端空闲时限 660 秒、请求总时限 720 秒。启动前 D 盘物理余量约 62 GiB，WSL 可用 RAM 约 24 GiB、无换页。

```bash
logs=/workspace/research/benchmarks/wsl-baseline
DS1214_BENCH_PORT=18097 DS1214_BENCH_BATCH=512 DS1214_BENCH_UBATCH=512 bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" prefill8192 0 8 CUDA0 2048
```

8K 原始计时（本地记录 `benchmarks/wsl-baseline/cuda-prefill8192-20261215T151358Z-dkagEv/client-timings.json`）、流式输出（本地记录 `benchmarks/wsl-baseline/cuda-prefill8192-20261215T151358Z-dkagEv/response.sse`）、逐层遥测（本地记录 `benchmarks/wsl-baseline/cuda-prefill8192-20261215T151358Z-dkagEv/telemetry.jsonl`）。真实 tokenizer 的 8192 个输入 ID 与 4K 轨前缀逐个一致，设置及生成参数一致；请求 SHA-256 `9f383820b1e8ffbef80179981be6459290016a3722d17465a1fbd5ba1bed67d6`。引擎实际评价 8192、零提示缓存、16 个 512-token 微批、按长度生成 32；核验 8192–8222 的每个位置 × 40 层，共 1240 条完整 Top-6。文本自然续接第 272 条（院里的仪表、75 分钟）与第 273 条（时钟），符合夹具生成规则。

| 输入/配置上下文 | PP tok/s | 首 Token | TG tok/s | 后 16 tok/s | 请求墙钟 | 正式 PP 专家读取 | 生成专家读取 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096/8192，512/512 | 30.319 | 135.099 s | 1.297 | 1.310 | 159.781 s | 356.401 GB | 36.925 GB |
| 8192/16384，512/512 | 30.107 | 272.103 s | 1.233 | 1.214 | 298.052 s | 698.831 GB | 35.320 GB |

8K 的正式 PP 为 43.677 GB/微批，生成 2751 次 GPU 专家命中（7440 次路由选择），逐步各层等待相加的中位数 267.707 ms。系统采样：峰 RSS 6.178 GiB、最低来宾可用 RAM 23.441 GiB、0 VmSwap；最低空闲显存 2372 MiB、全设备峰用量 5577 MiB、峰温 67°C。退出时引擎 `context` 主机/CUDA 整数栏 104/5 MiB，计算缓冲 CUDA/CUDA_Host 为 64.25/38.06 MiB。服务已退出。4K→8K 的吞吐接近、专家读取 1.96 倍，表明这条负载在该范围的单批代价相近。下一步实现并校验位置回收短控制，再放大到 8K/16K；对吞吐长期外推单列假设。


### 位置回收短控制：精确位置及逐项评分

[客户端](../bench/run_retrieval.py)固定 seed=1234，构造精确输入 ID 数，目标记录分别从 5%、第 508 个零基位置、中点、95% 开始。第 508 个位置的记录跨越 512 微批边界。使用真实 `/tokenize` 和 `/detokenize`；请求前确认每个答案只出现一次且不在问题中。请求尾部要求按指定键顺序以 `|` 隔开 4 个六位值；判分保留位置分数、整体格式和各值是否在任意位置出现。离线夹具通过 2K/8K 长度、位置、唯一性、正常/错序/缺项/多余项以及数字边界测试。实机 2K 短控制沿用 384 GPU 槽、`-c 4096 -b 512 -ub 512 -ngl 8`，策略为 greedy、最多 48 个输出，保留原生 EOS，遇空行可停止。

```bash
logs=/workspace/research/benchmarks/wsl-baseline
DS1214_BENCH_PORT=18098 DS1214_BENCH_BATCH=512 DS1214_BENCH_UBATCH=512 bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" retrieval2048 0 8 CUDA0 2048
```

2K 短控制响应（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261215T152050Z-68XvO5/response.sse`）和原始判分（本地记录 `benchmarks/wsl-baseline/cuda-retrieval2048-20261215T152050Z-68XvO5/retrieval-score.json`）：**键值回收 4/4，严格输出格式未通过**。模型先输出四对正确的键值映射，随后又用 `|` 按正确顺序输出全部四值，另带标签和句点。原始位置判分按单一 `|` 分隔序列切分，首尾字段因附加文字得到 2/4；独立核验确认四个键值对及末尾四个有序值完全正确。真实输入零基区间为 `[102,117)、[508,523)、[1024,1039)、[1945,1960)`。实际评价 2048，4 个 512 微批，48 个采样输出，逐层核对 1880 条生成事件均为完整 Top-6；无换页，无遗留服务。首次返回 69.794 s，PP 29.345 tok/s，生成 1.442 tok/s，墙钟 103.081 s，峰 RSS 6.011 GiB、最低空闲显存 2313 MiB。

下一步在 8K 上保留相同任务合同，分别计分「内容回收」与「格式遵守」。内容计分预先定义可接受的明示答案表示，拒绝仅出现在无关位置、错序或有矛盾的值；2K 原始 JSON 不覆盖。可用这个短控制对照来区分长距离失配与格式偏好。

### 8K 位置回收：双评分口径

发起 8K 请求前冻结评分：纯数字格式要求四个六位字段由 `|` 分隔；内容按明示的 `键=值`/`键:值` 或完整有序值列表（独占行，或 `Output:`、`Values:`、`Answer:` 标记）判断。将明确答案映射到各位置；同一位置所有候选必须一致且正确，拒绝仅在无关文本出现的数字、冲突值、超长数字及带额外字段的列表。旧字段评分仍保留。九条离线用例通过，重评 2K 的存档响应为内容 4/4、格式未通过，原始 JSON 保留。8K 复现实验沿用同样四对键值、512 微批、greedy、48 输出上限和 384 槽，在 16K 配置上下文内实际请求 8192 输入。

```bash
logs=/workspace/research/benchmarks/wsl-baseline
DS1214_BENCH_PORT=18099 DS1214_BENCH_BATCH=512 DS1214_BENCH_UBATCH=512 bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" retrieval8192 0 8 CUDA0 2048
```

8K 原始流式响应（本地记录 `benchmarks/wsl-baseline/cuda-retrieval8192-20261215T152337Z-SWK4bf/response.sse`）、判分（本地记录 `benchmarks/wsl-baseline/cuda-retrieval8192-20261215T152337Z-SWK4bf/retrieval-score.json`）：内容 **4/4**，格式未通过。四对键值及一行完整有序值都精确匹配，之后生成了一个不完整的重复列表，达到 48 token 上限。内容规则没有把这个不完整列表当作矛盾答案。真实记录区间 `[409,424)、[508,523)、[4096,4111)、[7782,7797)`，问题内没有答案。请求设置和 2K 相同，实际 8192、零提示缓存、16 个 512 微批、48 个输出 ID、1880 个逐层完整 Top-6 事件。

| 位置回收输入 | 内容 / 严格格式 | PP tok/s | 首 Token | TG tok/s | 请求墙钟 | PP / TG 专家读取 |
|---|---|---:|---:|---:|---:|---:|
| 2048 | 4/4 / 未通过 | 29.345 | 69.794 s | 1.442 | 103.081 s | 182.917 / 48.619 GB |
| 8192 | 4/4 / 未通过 | 33.400 | 245.271 s | 1.264 | 283.248 s | 620.188 / 48.006 GB |

8K 峰值 RSS 6.058 GiB，最低空闲 VRAM 2216 MiB、峰温 68°C，逐步各层等盘相加中位 227.371 ms，进程无换页，服务已退出。这个受控模板的内容得分可作为首批 Prefill 算法质量回归的一部分。


### 16K 位置回收：原生基线配置

沿用 GPU 384 槽、`-ngl 8 -b 512 -ub 512` 与同样四对键值，配置 `-c 32768`。新档输入 16384，第二条记录从 1020 开始、跨过 1024 微批边界，2K/8K 既有起点保持不变。GREEDY、48 输出上限、双评分口径与前档一致。客户端与服务端空闲时限 900 秒，客户端总时限 1020 秒，3 GiB 来宾 RAM 护栏仍生效。已通过 2K/8K/16K 的夹具边界和启动参数离线验证。

```bash
logs=/workspace/research/benchmarks/wsl-baseline
DS1214_BENCH_VARIANT=baseline DS1214_BENCH_PORT=18106 DS1214_BENCH_BATCH=512 DS1214_BENCH_UBATCH=512 bash "$logs/smoke-cpu.sh" "$logs/cpu-facts-20261215T132634Z.json" retrieval16384 0 8 CUDA0 2048
```

16K 实机复核摘要（本地记录 `benchmarks/wsl-baseline/cuda-retrieval16384-20261215T161339Z-TVXn3k/verified-summary.json`）及复核脚本（本地记录 `benchmarks/wsl-baseline/verify-retrieval.py`）：请求 SHA-256 `e3c5d7956a7c9f9a7ad372ebeb880794d1e72a86b2ab892595cb6e235436339c`，实际评估 16384、零提示缓存、32 个 512 行微批、47 个输出后 EOS。四条记录的零基区间 `[819,834)`、`[1020,1035)`、`[8192,8207)`、`[15564,15579)`，内容 **4/4**，输出多标签导致严格格式未通过。生成阶段 46×40=1840 条完整有序 Top-6；无换页，服务已退出。

| 位置回收输入 | PP tok/s | 首 Token | TG tok/s | 请求墙钟 | 正式 PP 专家读取 | 最低空闲显存 | 进程峰 RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 33.400 | 245.271 s | 1.264 | 283.248 s | 620.188 GB | 2216 MiB | 6.058 GiB |
| 16384 | 32.559 | 503.211 s | 1.143 | 544.332 s | 1217.957 GB | 1732 MiB | 6.105 GiB |

16K 生成专家读取 48.028 GB，各步层等盘中位 237.010 ms，来宾最低可用 RAM 23.425 GiB，峰温 71°C。退出时 `context` 主机/CUDA 146/5 MiB，`compute` 56/83 MiB。此任务在 8K 与 16K 的 PP 速度接近，TTFT 约翻倍，主要时间仍在 Prefill；64K 与 128K 后续实测不按这两点宣布结果。


### 32K／64K／128K 启动与真实分词预检

固定 CUDA0、`-ngl 8 -b 512 -ub 512`、最多 384 个 GPU 专家槽（2 GiB 预算参数）、预取深度 0。新增 `run_retrieval.py --prepare-only`，由基线脚本以 `DS1214_RETRIEVAL_PREPARE_ONLY=1` 启用。它用运行中的真实模型分词器完成编码和反解码，检查记录仅在指定位置出现，保留原始请求和四条答案位置。每档 `-c` 为实填目标加 1024。外层共享实验锁，启动门槛来宾可用 RAM 12 GiB、空闲显存 6400 MiB，运行时保留来宾 RAM 3 GiB 护栏。

三档启动流水（本地记录 `benchmarks/wsl-baseline/long-retrieval-preflight-20261215T172326Z.log`）：三次按序退出，正式 slot 的 `n_ctx` 和请求 token 数经独立脚本复核，均满足对应端点约束，第二条记录均跨 512 行微批边界。未发送 `/completion`；表内资源采于启动和夹具准备阶段。128K 的正式 non-SWA、CSA、HCA、indexer 日志容量为 132096 cells，raw SWA 为 768 cells，启动时计算图 `n_ctx_reserve=512`，实填过程的工作区、驻留容量和检索质量需要另外测量。

| 准备输入 | 服务 `n_ctx` | 最低空闲显存 | 峰值 RSS | 最少来宾可用 RAM | 预检目录 |
|---|---:|---:|---:|---:|---|
| 32768 | 33792 | 5337 MiB | 5.440 GiB | 24.071 GiB | 32K（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261215T172326Z-UPZEGj/fixture-prepared.json`） |
| 65536 | 66560 | 5335 MiB | 5.442 GiB | 24.071 GiB | 64K（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T172332Z-2V8q03/fixture-prepared.json`） |
| 131072 | 132096 | 5341 MiB | 5.444 GiB | 24.069 GiB | 128K（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T172337Z-0D9G31/fixture-prepared.json`） |

三份 `request.json` 的 SHA-256 依次为 `951142b962f322f0ffa5a121c03fd416018c72972c23ce467c999ad82f359b3b`、`6fdef622ef61375d590e2c8c6cb8d69dd1f45036df58bc74878d2796bc28de0c`、`25b7f14d0a4d470940a892e1b0ef778d12f1038ce11ed8bec31a97dd46b066d4`。完整测试从 32K 开始：清除预检环境变量，按同配置运行，使用 `verify-retrieval.py` 复核请求长度、微批、完整 Top-6、内容和格式；实填请求应对照上述 SHA-256。

#### 如何区分长文容量、KV 提交与换图失败

固定源码 `engine/src/llama-context.cpp:5267–5297,3667–3686`：跨 horizon 时先同步并释放原调度器（可保留 KV staging），随后重新保留计算图；`engine/ggml/src/ggml-alloc.c:1712–1739` 的计算缓冲替换也先释放旧块。同一缓冲的这两条路径不需要叠加完整旧、新 arena；应测 **现有 KV/可能保留的 staging + 新计算区 + 权重/专家池** 的共同峰值。`engine/src/llama-kv-cache.cpp:917–939` 增长后只清新增内存区；CUDA VMM 的 `engine/ggml/src/ggml-cuda/ggml-cuda.cu:1550–1596` 对新增页执行映射。`grow_cells` 的行数是相应子缓存的内部行域，不能直接当作已送入的输入 token 数。

本次固定配置为 `kv.spill_directory=[]`；32K 运行日志确认 CUDA `VMM: yes`。当时已观测的两次 compressed KV 扩展中，两个实际分配子缓存各增长 8192 行，分别新增 **8 和 32 MiB 主机内存、合计 0.0 MiB 设备内存**。按该放置，两类每同增一行合计 5120 B（5 KiB）；这是已观察到的 KV 载荷口径，独立于 GPU 专家池、计算工作区、RSS 与主机文件页。诊断优先区分 `grow_cells: no memory for`、`set_committed: device … has no memory` 和 `failed to allocate compute … buffers`；实际 GPU/进程/系统峰值由采样报告。

`engine/src/ssd/cpu-runtime.h:889–932` 中正式 `ssd.prefill.layer` 在专家层成功后才发布，默认包含行数、GPU 路由数和读取字节；每行专家 ID 和完整专家槽数只可通过详细 trace 或另有插桩验证。长文基线以源图 `deepseek41.cpp:1448–1454` 及模型日志 `n_expert_used=6` 核验 Prefill 配置、以成功层事件核验行数；Decode 逐事件核对六个互异专家 ID。不要把普通 Prefill 遥测当作逐行路由对照。

#### 32K 实填：首次显存拒绝与原生回退

基线启动记录（本地记录 `benchmarks/wsl-baseline/long-retrieval32k-20261215T172428Z.log`）及分层服务日志（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261215T172428Z-AvNPxB/server.log`）。真实请求和预检逐字节相同。约 21K 时，日志先报告 21504 行已提交（含当前尚待成功的 512 行），继而 CUDA 计算区申请 `3366930432 B`（3210.96 MiB）。当时 `4186 MiB` 可用，扣掉既定 `1024 MiB` 保留后仅 `3162 MiB`，差约 49 MiB。`process_ubatch` 收到计算图分配失败，原生 `prefill_refit` 清理调度器并降到 384 行；下一次 `sched_reserve` 的 CUDA 区为 2438 MiB、CUDA_Host 23.71 MiB，随后实机继续处理。日志 `requested_tokens=11776` 对应恢复点 20992（32768−11776）；21504 是失败尝试的右端，不是确认完成的边界。

这一阈值由**计算图**触发。同期压缩 KV 扩展仍为主机内存。源码 `llama-context.cpp:3813–3855,5375–5384` 说明会在较小真实 ubatch 上重分该批；公开配置的 512 是上限。现有严格验收会将实际非 512 的 Prefill 单列；自适应验收需要按成功遥测的层序复原每个微批，完整累计原始输入并保留全部 Decode 与内容检查。若多档继续遇到同类压力，优先量化内核/计算图工作区，而非缩减 Top-6 或显存护栏。

#### 32K 实填与生成结果 · 自适应基线

完整复核 JSON（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261215T172428Z-AvNPxB/verified-adaptive-summary.json`） / 原始 SSE（本地记录 `benchmarks/wsl-baseline/cuda-retrieval32768-20261215T172428Z-AvNPxB/response.sse`） / 验收器（本地记录 `benchmarks/wsl-baseline/verify-retrieval.py`）。请求和预检逐字节同一，零缓存实际处理 **32768** 行；75 个成功微批各有顺序完整的 40 层。行数分布为 **41×512 + 21×384 + 1×128 + 11×320 + 1×64 = 32768**。实际首个切换点 20992（零基），第二次 29184；后者拒绝 3219.25 MiB，此时空闲 4154 MiB、保留 1024 MiB，回退到 320 行后预留 2705.76 MiB。两个切换点均由实际遥测、原始失败日志与请求总长度校核；128/64 是分批尾段。

| 实填输入 | Prefill tok/s | 首 Token | Decode tok/s | 墙钟 | Prefill / Decode 专家字节 | 内容 / 严格格式 |
|---|---:|---:|---:|---:|---:|---|
| 16384 | 32.559 | 503.211 s | 1.143 | 544.332 s | 1217.957 / 48.028 GB | 4/4 / 未通过 |
| 32768 | 27.569 | 1188.588 s | 0.887 | 1242.707 s | 2738.599 / 48.949 GB | 4/4 / 未通过 |

32K 生成 48 个 ID，服务报告 EOS；47×40=1880 条 Decode 层事件各含 6 个互异且合法的专家 ID。四个位置均在回答内明确找回；标签和重复答案导致严格格式未通过。峰 RSS 6.195 GiB、最低来宾可用 23.329 GiB、空闲显存采样最低 812 MiB、峰温 74°C、进程无换页且已退出。分配守卫使用即时驱动读数和单次分配边界，独立的 1 秒全局显存采样不作为每时刻的硬保留。Decode 各步各层等盘相加的中位数为 239.468 ms，与 16K 的 237.010 ms 接近，而总生成速度下降；差额仍需通过 Attention 和其他算子的逐步分项测量归因。

原启动流水最后的固定 512 验收按预期返回失败；保留其严格判据。使用 `python -B verify-retrieval.py <run_dir> --allow-adaptive-prefill` 单独复核端到端成功。新增 7 项离线测试均通过；同一验收器对归档 16K 的默认输出逐字节相同，自适应档另外给出 32×512 和无切换记录。64K 应沿用同权重、资源护栏、基线配置和自适应验收，分别报告首次触限和最终实际完成情况。

#### 32K 按实际微批分段复算

按成功的 40 层循环分组并只累计正式 Prefill。在 32K 单条实测中，不同宽度的输入区间和路由分布也随之改变，表内用于描述该次运行，固定输入分段的成对消融留待后续。

| 实际宽度 | 批数 | 平均 GB/批 | 平均 MB/输入 token |
|---:|---:|---:|---:|
| 512 | 41 | 37.980 | 74.179 |
| 384 | 21 | 35.012 | 91.176 |
| 320 | 11 | 35.825 | 111.953 |
| 128（余批） | 1 | 28.161 | 220.009 |
| 64（余批） | 1 | 23.953 | 374.267 |

算上余批，`[0,20992)`、`[20992,29184)`、`[29184,32768)` 的专家读量分别为 1557.165、763.408、418.026 GB，GPU 路由量占当组全部 `6×40×输入行` 的 82.825%、79.430%、74.397%。缩小 Attention 微批后，单批仍需读约 35 GB，单位输入冷读成本显著上升。P01 在小 Attention 微批下延长专家复用跨度，直接针对这项额外成本；P03 则瞄准占用显存的 Attention 路径，随后需测叠加边际。

把两次失败和成功探测的显存请求除以 `(当前尝试的右端位置 × U)`，分别为 305.81／309.59 和 297.30／299.86 B/(位置·行)。这四个观测可用于设定长档的调试先验。在同等 arena 资源约 3130 MiB、系数约 297–320 且路径延续的情景下，64K 末段候选宽度约 156–168，128K 约 78–84，Native 探测受量级、形状和当时空闲显存影响。该比例是症状拟合；算子占比由分配器证据判断。

16K/32K 的 Decode 每步平均层事件合计 `wall_us` 为 374.84/369.15 ms、`wait_io_us` 为 249.02/251.35 ms、`compute_us` 为 65.33/61.16 ms；同时引擎每已输出 token 时间 874.85/1127.38 ms。分项统计按实际生成前向、引擎统计按最终输出口径。专家层读盘和计算分项没有随 decode 总时长同幅增长，下一步优先观测专家 telemetry 窗口之外的 Attention 和其他算子，并记录长上下文真实会话追加。

#### 64K 实填启动

启动流水（本地记录 `benchmarks/wsl-baseline/long-retrieval64k-20261215T174551Z.log`） / 运行目录（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/command.sh`）。同基线 CUDA0、8 个常规 GPU 层、384 专家槽上限、B/U 初始 512 和 1024 MiB 显存分配保留。真实服务已接收 65536 行的冷提示请求，`n_ctx=66560`；外层保留相同串行锁和资源护栏。串行任务结束后将用预检哈希同一性和 `--allow-adaptive-prefill` 完整验收。

#### 32K／64K 回退门槛交叉复核

两档在绝对位置 20992／29184 处分别拒绝 512／384 行尝试。两档的 CUDA arena 请求 **3210.96／3219.25 MiB**、拒绝时可用 **4186／4154 MiB** 及 **1024 MiB** 保留值逐项相同。首轮回退均选 384（2438 MiB arena）；第二轮 32K 选 320（2705.76 MiB）、64K 选 256（2161.36 MiB）。回退器以剩余行数和实际可用资源试探，需把选中的宽度和失败门槛分开记录。配置容量由 33792 增至 66560 时，实测最早的两个压力点仍随当前已用位置重现。

本次 64K 中途快照已有连续 **31360** 行成功的 40 层事件。按满微批宽度，512/384/256 行档平均读 **73.17／88.87／122.55 MB/输入 token**；两个 128 行余批平均 **198.67 MB/输入 token**。此项按完整层循环统计，属于已运行前缀；总时长和质量由请求完成后另行计算。P01 的候选应分别抓取 512、384、256 档的有序路由，并与设备端算子宽度独立验证。

#### 64K 的 128 行尾段实测速率和测试时限

起始样本 到 测量窗口（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/capacity-window-20261215T182041Z.json`）：绝对位置 45568→46720 的 9 个 128 行完整微批，40 层顺序逐批核对；108.73 秒内处理 1152 行、正式专家读取 241.674 GB，折合 **10.60 tok/s、209.79 MB/输入 token、2.223 GB/s 专家读取率**。最近进程零换页，客户端 SSE 尚无数据。第三次列入记录的计算区回退实际发生于 43648 行后，256→128。

从该快照粗算，64K 剩余 18816 行，若保持 10.60 tok/s，启动至填完约 3867 s。现行 3600 s 服务／客户端空闲时限内，需要剩余段约 **12.47 tok/s**；3720 s 是外层总限。按相同已完成前段和相同末段速率映射到 128K，仅作排程估计约 **10052 s（2 小时 48 分）**；要在现行 7200 s 内结束，剩余段需约 **16.51 tok/s**。服务器起点包含启动，且读取和计时只取一段短窗口，后段变速、SSE 收包和操作超时应以终态日志确认。保留当前试验与中途证据，后续先量 Flash CUDA 夹具及整模型小档；若需重新跑固定配置，将评估延长独立测试时限的显式档，时间上限与显存分配拒绝分开归因。

#### 64K／128K 可选长时限档

未来实填允许设置 `DS1214_RETRIEVAL_TIMEOUT_PROFILE=extended`。同一 Python 函数提供客户端 socket 空闲时限、服务端 `--timeout` 与外层请求总限：64K 分别为 5400／5400／5520 秒，128K 为 14400／14400／14520 秒。其余请求以及 `prepare-only` 拒绝此档；该档仍适用原实验共享锁、WSL 可用内存和 GPU 资源门槛。服务端命令落入 `command.sh`，客户端另外保存 `request-timeouts.json`，请求本身保持可与预检按哈希比对。

RED（本地记录 `benchmarks/wsl-baseline/retrieval-timeouts-red-20261215T182129Z.log`） / 离线验收（本地记录 `benchmarks/wsl-baseline/retrieval-timeouts-green-20261215T182214Z.log`）：4 项时限策略测试和 7 项检索验收测试全部通过，16K 和 32K 的归档复核 JSON 逐字节相同，错误范围、预检组合及已持有实验锁均按预期拒绝。当前原配置 64K 请求继续按先前启动的 3600/3720 秒执行。待终态决定使用延时原版基线或从短档验证后再实测优化配置；若用后台 Bash 调起延时档，其工具超时须额外覆盖启动、请求和验收。


#### 64K 长窗口复核和三处时钟

实填采样（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/capacity-window-20261215T183422Z.json`） 对请求 SHA 和 65536 输入再次核对。服务端已提交 55808 行；逐批检查可确认 **55680 行、214 个 40 层循环**，另有 28 条在途层事件。正式专家累计读 **6.591 TB**，进程 I/O 采样 **6.612 TB**（包含启动、非专家和在途，两个口径分别计）。最近 8960 行用时 **821.16 s**，为 **10.91 tok/s**、每输入 **209.33 MB 专家读量**。采样期间进程零换页，峰 RSS 约 6.25 GiB，SSE 文件 0 字节。

客户端 `run_retrieval.py:92,127–145` 的 3600 秒是 socket 阻塞读取时限，外层 `smoke-cpu.sh:171–175` 的 3720 秒从 Python 入口计，包含请求准备。`server-http.cpp:115–117` 把 `--timeout` 用于 HTTP 读写；是服务端 socket I/O 参数。空 SSE 文件建于完成 HTTP 头、开始读取响应体之前，可用其修改时间估算本轮等待起点。在本样本还需完成 9856 行，按长窗口速率线性估算首响应前时间为 **3811 s**（约过 3600 档 211 s）；在 3600 档余量下需 **14.23 tok/s**，延长为 5400 秒时在相同断点需 **3.95 tok/s**。此处以整微批结束确认，采样和首个响应实际时间可能相差一批。故障终态用 traceback、SSE、服务端最后日志和进程退出交叉复核；保留当前成功前缀与现有配置。


#### 同任务检索的注意力选档

检索启动器（本地记录 `benchmarks/wsl-baseline/smoke-cpu.sh`） 支持 `DS1214_RETRIEVAL_ATTENTION=native|off|flash-float|flash-index`。三种显式档分别对应 `-fa off`、`-fa on`＋`GGML_FA_SPARSE_IDX=0`、`-fa on`＋`GGML_FA_SPARSE_IDX=1`（允许按后端和形状选 I32）。`command.sh` 保存真实参数和掩码环境值。显式档限固定原版 CUDA0、8 个普通层、B/U 初始 512、2048 MiB 显存基座、零预取的实填检索；即使是 8K 也走同一独占锁、来宾可用 ≥12 GiB、起跑空闲显存 ≥6400 MiB，持有时按原逻辑拒绝启动。64K／128K 可独立加 `DS1214_RETRIEVAL_TIMEOUT_PROFILE=extended`。

启动门槛核验（本地记录 `benchmarks/wsl-baseline/retrieval-attention-gate-20261215T184201Z.log`）：占锁情况下 8K 的三个显式档和 64K 长时限档均被拦截；错误选档、非检索、预读、prepare-only 和 D02 变体均在启动资源前拒绝，11 项时限／验收回归通过。启动器 SHA-256 `7fb55eff90bb49288339fcc5e38abcecc3d4be5ad148825411e268f118624926`。取得 P03 CUDA 和固定 token 对照后，先用同一 `retrieval8192` 请求检查端到端内容、格式、Top-6 和速度，再选长档；各组验证命令、明确的服务端 Flash 状态、请求 SHA、读量和回退。


#### 64K 原版首轮终态：外层总时限

逐层复核（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/verified-partial-timeout.json`） 和 客户端启动日志（本地记录 `benchmarks/wsl-baseline/long-retrieval64k-20261215T174551Z.log`）。后台总墙钟 3726.306 s、退出码 124，对应启动脚本的 3720 s `timeout`；日志无 Python `TimeoutError`。请求和预检内容逐字节相同，最后提交到 64384 行，逐层确认完整 **64256 / 65536（98.0469%）**，最后在途组有 22/40 层记录。281 个完整微批：41×512、21×384、56×256、163×128。未覆盖的整网位置为 1280。正式专家读 **8.401 TB**，进程 I/O 采样 **8.419 TB**，峰 RSS 约 6.30 GiB，零换页，来宾内存守卫未触发。采样最低空闲显存 799 MiB，最高 GPU 72°C；SSE 0 字节、无 Decode 层事件，因而没有生成和检索评分。服务已退出，共享锁释放。

首轮的时限和微批回退均为实测。后续对相同配置可用现有 extended 档完成冷输入验证；优先独占完成 P03 工作区和固定 token 对照，以便决定单独复测原版及优化档的顺序。评估全链路长档时同时记录 3720 秒总限、3600 秒 socket 读取配置和实际停止证据。


#### 64K 原版延时复跑

启动日志（本地记录 `benchmarks/wsl-baseline/long-retrieval64k-extended-20261215T185219Z.log`） / 服务命令（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/command.sh`） / 请求时限（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/request-timeouts.json`）。后台任务 `本地作业` 在回环端口 18179 持独占锁执行。与首轮逐字节比较请求及 `settings.ssd` 均一致；命令只差实验目录、端口及 `--timeout`。客户端 socket 5400 s、外层 5520 s，Bash 任务限 5700 s。日志已确认 65536 行图请求，初始微批 512 并开始逐层执行。退出后自动逐字节复验请求并写自适应的逐层和生成验收。D 盘实测可用约 62 GiB。

首次包装命令失败（本地记录 `benchmarks/wsl-baseline/long-retrieval64k-extended-20261215T185203Z.log`） 是 `smoke-cpu.sh` 在解析自检 JSON 前切换工作目录，外层传相对路径出现 `FileNotFoundError`。已改传绝对路径且事先检查文件，随后实测进入整模型请求。空启动目录已移除，原错误日志保留。


#### Prefill Top-6 路由计数交叉验收

验收器（本地记录 `benchmarks/wsl-baseline/verify-retrieval.py`） 增加 `--require-prefill-top6`。按原顺序逐层配对 `server.log` 的 `[ssd_cpu_prefill_sources]` 和 `telemetry.jsonl` 的 `ssd.prefill.layer`：总条数须一致，逐条核对层号和专家读取字节，再核对 `vram_routes + ram_routes + ssd_routes = 6 × n_tokens`。按正式请求的序列号排除启动预热至汇总之外。SSD/RAM 到 GPU 的执行子集包含在来源总数内。该验收提供每层的槽数证据；每个输入位置的具体专家 ID、顺序和权重仍由 P01 路由追踪核对。

RED/修复后验证（本地记录 `benchmarks/wsl-baseline/retrieval-prefill-top6-20261215T185420Z.log`）：新选项加入前回归因参数不识别失败；加入后 13/13 通过。默认档重算 16K/32K JSON 逐字节相同。真实 16K 共 1280 个正式层事件、3,932,160 路由；32K 共 3000 事件、7,864,320 路由；64K 首轮只核完整 64256 行，11240 事件、15,421,440 路由。三组来源计数均配平。运行中的 64K 延时档结束后，用 `python -B verify-retrieval.py <run_dir> --allow-adaptive-prefill --require-prefill-top6` 追加验收。脚本／测试 SHA-256 `119efa2543631e02fc94a36fc698fce8e7055f36d3f1815ade4b2402babcc9bd`／`9a38e1abc4ae61f1f5493ca8b270caa03e861c2efccf1ce1379b1a75a40ac562`。


#### 两次原版 64K 的共同前缀重现性

共同前缀对照（本地记录 `benchmarks/wsl-baseline/64k-native-repeat-prefix19968.json`）。两次请求和 SSD 设置逐字节一致，跳过预热；以 `ssd.prefill.graph` 的 65536 行正式请求为起点，将连续 `ssd.place.layer`／`ssd.prefill.layer` 配对并核对层号、字节、成功状态。仅纳入相同绝对起点、相同实际宽度且 40 层齐全的共同前缀：39×512＝19968 行，1560 个逐层事件。

| 观测维度 | 相同层事件 | 最早变化（输入起点，层） |
|---|---:|---|
| 专家并集 | 97/1560 | (0, 4)：151／150，交集150 |
| 并集出现顺序 | 54/1560 | (0, 2)：集合仍相同 |
| 专家读字节 | 134/1560 | (0, 4) |
| GPU 路由数 | 49/1560 | (0, 1)：2434／2368 |

全部并集的交并比中位数 0.856。专家读取 1462.528／1467.013 GB，相差约 **0.307%**；GPU 路由数 4,002,851／3,979,150。各微批逐层等盘累加的中位数 5.085／5.142 s。此处观测的是微批并集及实现的放置计数，逐行 rank、权重和首处算子变化须用另一路追踪测量；事件先后关系给出留存节点，未确认因果。后续 P01 / P03 配对试验先报同档复跑波动、实际分派及固定输入首差，再比较优化前后的数据。当前延时档仍在执行完整请求。


#### 64K 延时复跑：首个显存回退点重现

采样 `captured_unix_s=1797361582.6778247` 时，逐层确认完成 25344 行，服务提交计数为 25728。两次 64K 运行的 512 宽度 `kqv-20` 池前 **41 点逐项相同**：首点 `(512, 512, 96 MiB)`，末点 `(20992, 512, 1392 MiB)`；跳过首次增长后的 39 个差分均为 32 MiB。两次均在尝试右端 21504 时记录 `3210.96 MiB with 4186 MiB free while preserving 1024 MiB`，已完成输入 20992 行，随即把宽度由 512 改为 384。实际执行 `[20992, 21376)`，再用 128 行余批补到 21504。此处也与 32K 实验的首阈一致。采样截至这一刻尚未到达第二个回退点。


#### 64K 首轮：在同一显存预留线下的分配缺口

从首轮 server.log 的三次分配警告及紧随其后的 `sched_reserve` 取数。以 MiB 计，旧宽度的单笔缺口为 `请求 − (当时空闲 − 1024)`。回退后成功缓冲是相邻日志中实际保留的 CUDA0 compute buffer，可能采用不同的预留视界。

| 已完成行 | 尝试右端 | 宽度变化 | 旧宽度请求／可用 | 单笔缺口 | 回退后实占计算缓冲 |
|---:|---:|---:|---:|---:|---:|
| 20992 | 21504 | 512→384 | 3210.96／3162.00 | 48.96 | 2438.00 |
| 29184 | 29568 | 384→256 | 3219.25／3130.00 | 89.25 | 2161.36 |
| 43648 | 43904 | 256→128 | 3177.01／3134.00 | 43.01 | 1652.11 |

在同一分配时点、同样空闲量下，减少这些 MiB 才足以跨过对应的单笔预算检查。后续上下文继续增长，需要测每段持有的实际宽度和下一次回退；P03 小图的 arena 缩减只有在生产图采用相应计算路径、且释放量落在同笔设备缓冲或同一时点前的其他实占缓冲时，才能与该表直接比较。长档同时保留分配请求及分派路径、逐层完整位置、专家字节和质量结果。

延时档随后重现第二阈值：服务日志（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/server.log`） 已完成 29184 行，尝试 29568 时拒绝分配 3219.25 MiB（当时空闲 4154.00、预留 1024.00 MiB），同样由 384 降到 256。新视界 29440 的 CUDA0 计算缓冲亦为 2161.36 MiB，日志继续提交至 29568 之后。第三个阈值待延时档到达后核对。


#### 128K 延时档排程：尾段降速灵敏度

锚定 64K 首轮终态（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/verified-partial-timeout.json`） `x=64256` 已完成、`t=3726.306 s` 已用后台墙钟（保守计入启动、在途、退出时间）。以其末段实测窗口（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T174551Z-BGXDHC/capacity-window-20261215T183422Z.json`） `r₁=8960/821.1601=10.9114 tok/s` 为参考。将 `p` 设为出现下一次降速的已完成行数，`r₂` 为随后恒定速度，预测填完时间为 `t + (p−x)/r₁ + (131072−p)/r₂`。延时档有 14400 s socket 空闲限和 14520 s 外层总限；为排程比较用 14220 s 的填充预算（自选 180 s 余量，包含等待、生成等的不确定性，实际计时仍按各阶段独立记录）。不再降速的填完估计约 9850 s（2h44m）。

| 假设降速位置 `p` | 满足填充预算的尾段最低 tok/s | 尾段 6 tok/s 的预计填完秒数 | 尾段约 5.46 tok/s 的预计填完秒数 |
|---:|---:|---:|---:|
| 65536 | 6.316 | 14766 | 15856 |
| 73728 | 5.957 | 14152 | 15105 |
| 81920 | 5.538 | 13537 | 14355 |
| 90112 | 5.042 | 12923 | 13604 |
| 98304 | 4.444 | 12308 | 12853 |

5.46 tok/s 是参考速度折半的压力情景，微批折半后的真实性能待测。预计绝对完成时间同时受专家重读、GPU 放置、注意力增长和持续时钟影响。实时复核用两个采样之间完整 40 层的行数和间隔刷新吞吐，用实测已用墙钟重算 `(131072−x_now)/(14220−t_now)`；见到微批回退则从该点重新采样。提交行只用来定位在途批次。四小时时限应看真实 SSE 与分层记录；出现超时、显存拒绝和守卫退出时各自归因。这一估计沿用 64K 的同配置性能，128K 对话请求内容与实际路径仍以该次日志为准。


#### 64K 两轮中段同配置波动：384 宽度

原始配对统计（本地记录 `benchmarks/wsl-baseline/64k-native-repeat-middle20992-29184.json`）／脚本（本地记录 `benchmarks/wsl-baseline/compare-prefill-window.py`）。对齐 `[20992,29184)` 的完整批，普通宽度 21×384（840 层）和首次回退后的单个 128 余批分开。脚本检查请求与 SSD 设置逐字节相同、配对事件顺序与层号、两种事件的读量一致，拒绝落在批内的边界。重复运行结果逐字节相同；同脚本重算旧 512 共同前缀的相同项、Jaccard 及字节一致；首轮 384 总字节与旧独立验收一致。

| 384 宽度阶段 | 首轮 | 延时轮 | 相对变化 |
|---|---:|---:|---:|
| 专家读取（GB） | 716.668 | 718.456 | +0.250% |
| GPU 路由数 | 1,565,887 | 1,555,974 | −0.633% |
| 40 层专家阶段计时累计（s） | 242.568 | 243.228 | +0.272% |
| 层级等盘累计（s） | 100.083 | 100.477 | +0.393% |
| 层级专家计算累计（s） | 140.637 | 140.956 | +0.227% |

相同专家集合只有 50/840 层，交并比中位 0.853；批内集合顺序仅 33/840 相同。聚合性能在该段的两次观测接近，集合不同可显著超过聚合字节波动。层级累计是专家阶段口径，与客户端墙钟分别报告，此双样本也不能作为跨任务的误差上限。优化对照仍应同时跟踪真实分派、专家阶段和端到端效果。脚本 SHA `142d27ab69db2dbb8b28cad4f8f8925b1118fdcc0ad5ae7830c4e43c57475079`，JSON SHA `1c4855a4c9cbb537a438600c0e6a659c573602852d92e3f9bab57d85d4ea7cc9`。


#### 64K 延时复跑：第三阈值与 256 宽度对照

服务日志（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/server.log`） 重现首轮的第三阈：完成 43648 行、尝试右端 43904 时申请 3177.01 MiB，空闲 4158.00 MiB，预留 1024.00 MiB，因此退到 128。新视界 43776、CUDA0 实际计算缓冲 1652.11 MiB；继续处理到 43904 并提交后续批。三个原版回退点及请求量至此全部重现。

原始配对数据（本地记录 `benchmarks/wsl-baseline/64k-native-repeat-middle29184-43648.json`） 对齐 `[29184,43648)`；把一个 128 余批从 56×256（2240 层事件）分开。普通 256 宽度的专家读取 1771.211→1781.316 GB（+0.5705%），专家阶段 587.491→590.665 s（+0.5403%），等盘 232.766→234.456 s（+0.7263%），专家计算 350.786→352.411 s（+0.4633%），GPU 路由总数 +0.0569%。两轮逐层的专家集合相同 142/2240，交并比中位 0.848。脚本二次输出逐字节一致；首轮 56 批读量与独立部分终态验收相同。JSON SHA `4b346b96e07a2af3f136b4dbf897d17f71ee1e04b46af7b0e06c1aca12e3a760`。


#### 64K 两轮 128 微批长尾复现性与当前进度

两轮配对数据（本地记录 `benchmarks/wsl-baseline/64k-native-repeat-tail43648-51840.json`） 覆盖第三阈之后的 `[43648,51840)`，64×128、2560 条完整层事件，不计前两次回退的 128 余批。首轮→延时轮专家读取 1711.235→1717.959 GB（+0.393%），专家阶段 552.844→554.141 s（+0.235%），分项等盘 +0.085%、专家计算 +0.345%。专家集合相同 155/2560，Jaccard 中位 0.835。与已归档的 384／256 配对合在一起，覆盖全部已观察到的微批宽度；各组样本范围以原始 JSON 为准。该文件 SHA `20315ad5ddfb836d1337dd2a01368ad43eeb7e0b436425343c88f359ef96221b`。

延时档 `sample_unix_s=1797363451.038658`：完整填充 53504/65536，服务提交 53632，当前批在途 13/40 层；正式专家读取至采样点 6.166 TB（包含在途），最近进程 I/O 6.149 TB（异步另一采样时间）。最近来宾 `MemAvailable` 约 23.27 GiB，进程 RSS 约 6.25 GiB，未采到换页；同附近采样点显存可用 1961 MiB。SSE 尚为 0 字节、已等约 2707 s；若保持首轮经连续窗口实测的 10.91 tok/s，剩余 12032 输入约需 18.4 分钟，约在首响应等待 3810 s 左右填完。后续要用终态核对全部输入、生成与检索。


#### 64K 延时档末段实测

新采样（本地记录 `benchmarks/wsl-baseline/64k-extended-final-tail-sample.json`） `capture_unix_s=1797364206.76644`：完整 **61568/65536**，提交 61696，尾批在途 12/40 层；正式专家读 **7.851 TB**（完整微批）及 7.083 GB（单在途批已记录层），进程 I/O 抽样 **7.862 TB**。相比前一采样完整的 53504 行，755.728 s 内新增 8064 行，实测 **10.671 tok/s**。三个回退点后保持 U128，峰 RSS 约 6.30 GiB，零进程换页，来宾最少可用约 23.20 GiB。SSE 仍为 0 字节，已等 3462.950 s。若末段维持该窗口速率，剩余 3968 行约需 372 s，预计约在首响应等待 3835 s 附近填完；客户端 5400 s 空闲限仍有约 1565 s 余量。保留最终实际 wall、SSE 和 40 层验收结果作终态。JSON SHA `6d15234ba3264395fddc64282b378d8d59283c1037687578443c53d4751f1b01`。


#### 64K 终态验收前：既有检索格式的独立复核

2K／8K／16K／32K 四组记录（本地记录 `benchmarks/wsl-baseline/retrieval-strict-format-review.json`） 从原 `retrieval-score.json` 和 `answers.json` 重算评分，并用独立的完整字符串匹配定位格式违约。四档均按正确顺序产生完整四值串、内容 4/4，也都先输出四项键值；2K、32K 另有末尾句点，8K 有未完成的后续重复，16K 不带后缀。在严格评分下，四档分别只有 2／2／3／2 个字段完全符合，格式均失败。64K 继续沿用同一评分，分别报告渲染原文、无歧义内容命中与严格格式命中。顺便对照 32K 原始日志：其第二显存拒绝与 64K 同值同位置，但剩余 3584 行时选择 **320**，64K 此处选择 **256**；回退宽度不能从拒绝点直接类推。


#### 64K 两轮首轮终止点的完整前缀对照

64,256 行配对数据（本地记录 `benchmarks/wsl-baseline/64k-native-repeat-prefix64256.json`）：延时档已通过首轮终止前最后完整位置。相同输入与设置，第一轮和延时轮均为 281 个完整微批、11240 层事件。逐宽度首轮字节与已经保存的独立终止验收一致。合计专家读 8.401337→8.431671 TB（+0.3611%），专家阶段 2760.029→2769.133 s（+0.3299%），等盘 +0.3309%、专家计算 +0.3586%、GPU 路由数 −0.2943%。这是层级计时口径和同配置复现的量级，终态另报客户端墙钟及资源。JSON SHA `e8c413b571f551f8fb32d231ec79a5568e8eb170164a3c1307db9657f262e48c`。


#### 64K 原版延时档终态：完整实填与生成

逐层 Top-6 验收（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/verified-top6-summary.json`）／原始 SSE（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/response.sse`）／请求（本地记录 `benchmarks/wsl-baseline/cuda-retrieval65536-20261215T185219Z-nUHErY/request.json`）。五片完整权重，原版 CUDA、普通层 8、384 槽上限，`-c 66560 -b 512 -ub 512`，零提示缓存，正式输出 33 token 后 EOS。客户端 TTFT **3849.326 s**、总墙钟 **3914.257 s**，后台用时 3921.421 s、退出 0。与预检请求逐字节相同；服务退出并释放共享锁。原有验收及新增证据逐项一致。

- Prefill：**65536** 输入、**291 个完整微批**、**11640** 层事件（41×512、21×384、56×256、173×128）；合计 **15,728,640** 个来源路由槽。统计为 SSD 来源，可在读出后分派至 GPU 或 CPU 计算。Decode：**1280 条**成功的逐位置逐层事件，各有六个不同合法专家；32 次生成前向，首个输出来自 Prefill。
- **PP 17.025 tok/s，TG 0.508 tok/s**。正式专家读盘分别为 **8.712807 TB／34.742428 GB**，生成每次最终输出约 1.053 GB 专家读取；进程全部 I/O 采样最大 **8.752127 TB**。逐生成前向 40 层等盘累计的中位数 251.277 ms。首轮已终态验证为外层时限；延时轮提供纯冷 64K 的端到端结果。
- **内容 4/4，严格格式失败（严格字段 0/4）**。四值无歧义命中，输出为 `QX-17=662141, QX-34=322526, QX-51=207855, QX-68=295046.`，未遵守只输出管道分隔值的格式；SSE 285726 B。
- 峰 RSS **6.459 GiB**、来宾最低可用 **23.064 GiB**、采样最低空闲显存 **805 MiB**、GPU 峰温 **78°C**；进程零换页、看守日志为空。Top-6 报告 SHA `ae15edea30d5c77779e4a0241b82547a6b3e25495c90893c4ec132887c6898ea`。

排程：释放后先执行准备好的 P03 短固定输入采样、D02 正反预取、P01 编译验证及有价值的短对照，再进入 128K 独占实填；128K 继续保存状态样本与终态，按同一质量口径比较。


#### 128K 原版冷检索启动

启动日志（本地记录 `benchmarks/wsl-baseline/long-retrieval128k-extended-20261215T201912Z.log`）／服务命令（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/command.sh`）／时限（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/request-timeouts.json`）。任务 `本地作业`，原版同五片和 CUDA0 普通层 8、2 GiB VRAM 池基座与 384 槽上限、原生 Attention、预取 0，`-c 132096 -b 512 -ub 512`。回环端口 18191、共享锁；客户端空闲及服务端时限 14400 s、外层请求 14520 s、后台 14800 s。D 盘可用 65,920,282,624 B（约 61.39 GiB）；运行 SSD 设置与 64K 延时档逐字节同一。实际请求与预检逐字节相同，SHA-256 `25b7f14d0a4d470940a892e1b0ef778d12f1038ce11ed8bec31a97dd46b066d4`。

正式接收 131072 token，初始 U=512，图序号 162；首次逐层采样首批 37/40 层，正在填充。进度以完整 40 层的微批计。任务正常返回时自动比对请求并写 `verified-top6-summary.json`，包括逐层来源计数、生成、内容与严格格式；异常终止则按最后完整微批及错误原因另验。比较已通过的 64K 三处容量阈值及后续减宽，并区分进程实际读量和专家读取。


#### 32K→64K Decode：路由专家阶段之外的时间增长

复算 JSON（本地记录 `benchmarks/wsl-baseline/long-decode-time-budget-32k-64k.json`）。两条原版 CUDA 冷检索的 SSD 设置逐字节相同，配置上下文及请求长度不同。按绝对位置验证完整 Decode 层序，分别是 47×40、32×40；以实际提交的 48／33 输出为分母，首输出来自 Prefill。验证真实读取字节及 40 层逐前向等盘中位数均与两组已归档验收一致。

| 每最终输出 | 32K | 64K | 增量 |
|---|---:|---:|---:|
| 引擎生成时间（ms） | 1127.38 | 1967.35 | +839.97 |
| 专家阶段计时合计（ms） | 361.46 | 373.69 | +12.23 |
| 其中等盘（ms） | 246.11 | 248.60 | +2.49 |
| 其中专家计算（ms） | 59.89 | 64.42 | +4.53 |
| 引擎生成减专家阶段（ms） | 765.92 | 1593.66 | **+827.74** |
| 专家读取（GB） | 1.020 | 1.053 | +0.033 |

以引擎生成时间和层事件累计为边界，约 98.5% 的 32K→64K 延时增量落在专家阶段计时之外。差额包含注意力、稀疏索引、后端调度及两计时域边界；需用算子或调度时间线细分。在其他成本固定、仅扣除全部已记录专家等盘的情景下，64K 为 **0.582 tok/s**，连同全部已计专家阶段扣除为 **0.627 tok/s**。这说明该档冲击 3–5 tok/s 时，必须同时缩短专家阶段之外的工作；优先把 P03 的真模型长历史注意力／索引和 D02 的缓存/预取分开计时。JSON SHA `77ed2a82daf208e0acc6902b7b4e23b74c36b3d8b7eb7ee17b6129e112fe13b4`。


#### 128K 逐层进度工具与首次完整位置

只读脚本（本地记录 `benchmarks/wsl-baseline/snapshot-long-prefill.py`） 用法 `python -B snapshot-long-prefill.py <run_dir>`。按冻结请求长度找到正式图，逐项核对成功的 placement 与 Prefill 层事件的序号、字节、层序和固定批宽，每次完整 40 层后才累计行数；另列在途层与字节。仅跳过写到一半、尚无换行的尾记录。回归（本地记录 `benchmarks/wsl-baseline/long-prefill-snapshot-green.log`） 3/3：首轮 64K 超时复现 64256 完整行、281 批和在途 22 层；完成档复现 65536 行和 1280 Decode 层事件；文件中已换行的损坏 JSON 会报错。脚本 SHA `4184d9249a0017b4fc0461624f123db205d1fa85c70345444c0ce38725d602ea`。

128K 首次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/early-verified-prefill-snapshot.json`） 已确认 **6144/131072** 行全部走完 40 层，12×512 微批，正式专家读 **473.098 GB**，在途批已记录 5 层约 4.432 GB。后续使用脚本对齐容量回退和尾段速度，结束后仍用完整检索验收器核对 Top-6 与生成。


第二次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-10752.json`）：正式图 162 的 **10752/131072** 行已完整通过 40 层，21×512 微批，专家读 **813.675 GB**，另有在途 37 层、32.809 GB。相邻快照相隔 151.060 s，已完整行增加 4608、相应专家读增加 340.577 GB；约 30.50 行/s 仅代表早段两个采样边界间的整批进度，后续回退和终验按实时事件更新。


第三次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-15872.json`）：正式图 162 的 **15872/131072** 行已完整通过 40 层，31×512 微批，累计专家读 **1171.586 GB**，另有在途 2 层、1.987 GB。到采样时仍为 U512，目标 131072 行后核验生成与检索。


第四次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-21376.json`）：正式图已完成 **21376/131072** 行，41×512 后成功跑完 1×384；累计专家读 **1570.131 GB**，另有在途 8 层。服务日志（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/server.log`） 11008–11024 行确认，位置 20992 的下一批需要 3210.96 MiB 设备缓冲；当时空闲 4186.00 MiB、要求保留 1024.00 MiB，实际差约 48.96 MiB。随后以 U384 重新预留成功，CUDA0 compute 缓冲为 2438.00 MiB。首次缩批位置和宽度与已归档的 64K 原版一致。


第五次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-25728.json`）：**25728/131072** 行完整通过，累计 54 批（41×512、12×384、1×128），专家读 **1965.800 GB**，另有在途 14 层。128 行为实际观测批宽；持续宽度及下一次正式缩批点以后续序列和预留日志核验。


第六次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-32896.json`）：**32896/131072** 行完整通过，累计 78 批（41×512、21×384、2×128、14×256），专家读 **2726.224 GB**，另有在途 18 层。此样本已经观察到多批 U256；后续用逐序号记录核对实际换档位置。


第七次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-36736.json`）：**36736/131072** 行完整通过，累计 93 批、专家读 **3193.534 GB**。相邻快照间新增 15×256，间隔 220.562 s，完整批进度约 17.41 行/s；在途 37 层独立计。Decode 验收仍待填充结束。


第八次进度快照（本地记录 `benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-42368.json`）：**42368/131072** 行完整通过，累计 115 批、专家读 **3882.192 GB**。相邻快照之间新增 22×256，313.675 s，完整批进度约 17.95 行/s；另有在途 11 层。

### 128K 原版 CUDA 在途快照：50,944 输入位置

运行 `cuda-retrieval131072-20261215T201912Z-SoqyAn`：快照经逐批逐层顺序核查，177 个完整微批累计 **50,944/131,072**，余 80,128；按 U512/U384/U256/U128 分别为 41/21/56/59 批。完整批累计专家读取 5,557,226,696,704 B（5.557 TB）；末批已有 28 层，另读 16,526,823,424 B。当前 Decode 层事件为 0。正式计算图序号 162 与完结微批数的统计范围不同。

与 42,368 行快照相隔 740.495 s，新增 8,576 行：`5×256 + 57×128`，两次快照之间完整批进度约为 11.58 行/s。输入全量吞吐、质量和稳定生成要以请求完成后的验证为准。机器可读证据：`benchmarks/wsl-baseline/cuda-retrieval131072-20261215T201912Z-SoqyAn/verified-prefill-snapshot-50944.json`。

### 128K 原版 CUDA 在途快照：58,240 输入位置

同一运行 `cuda-retrieval131072-20261215T201912Z-SoqyAn`：234 个完整微批（U512/U384/U256/U128 分别 41/21/56/116 批），累计 **58,240/131,072** 位，余 72,832；完整批专家读取 7,078,184,071,168 B，末批已完成 30 层、另读 19,077,091,328 B；Decode 层事件 0。相较 50,944 快照，679.660 s 内新增 57×128 行，完整批快照区间约 10.74 行/s。机器可读归档 `verified-prefill-snapshot-58240.json`。

### 128K 原版 CUDA 在途快照：完整迈过一半输入

运行 `cuda-retrieval131072-20261215T201912Z-SoqyAn`：逐层验证 **65,536/131,072** 输入位置、291 个完整微批，U512/384/256/128 分别 41/21/56/173 批。完整微批专家读 **8,597,586,018,304 B**；末批 27 层在途另读 19,774,844,928 B。与 58,240 快照相隔 696.213 s，完整 57×128 新增 7296 个位置，约 10.48 行/s。截点仍处于原 128K 请求的 Prefill，终点生成单独验收。机器可读证据 `verified-prefill-snapshot-65536.json`。
