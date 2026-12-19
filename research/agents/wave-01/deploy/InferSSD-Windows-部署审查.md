# InferSSD Windows 可部署性与版本审查

## 版本快照

- `main`：`ad6ceedb7980bf7e413bdcde2671e575d7098f73`（与 GitHub 提交 API 交叉核验）。
- Windows 发布 `261211.614`：`875de804fb0ac92f9ea76cc09bc807a680f4e75c`。以上均由 `git ls-remote --heads --tags https://github.com/wici-ai/inferssd.git main '*261211.614*'` 取得。
- 原始证据：[Windows 发布页](https://github.com/wici-ai/inferssd/releases/tag/261211.614) · [发布资源](https://github.com/wici-ai/inferssd/releases/expanded_assets/261211.614) · [固定 SHA 对比](https://github.com/wici-ai/inferssd/compare/875de804fb0ac92f9ea76cc09bc807a680f4e75c...ad6ceedb7980bf7e413bdcde2671e575d7098f73) · [main HEAD](https://github.com/wici-ai/inferssd/commit/ad6ceedb7980bf7e413bdcde2671e575d7098f73)。
- 发布说明明确列出 Windows IoRing 与 prefill lookahead、WDDM non-local guard、`deepseek4`、多批 MoE SSD 放行；已按下文固定提交源码核实开关与运行边界。

## 先读：两个部署门槛

1. **Windows 8 GiB 跑 `deepseek41`，首测不要把面向普通用户的 `inferssd serve/cli` 当成显存自动分层器。** 发布版仅给 `kimi-k3` 打开非专家层 fit；`deepseek41` / `dsv` 发出 `--fit off -ngl 99`，并保护 `-ngl`、`--fit` 不受透传参数覆盖。main 在本次快照仍是这一分支。`vram.budget=0` 只关专家 GPU 缓存，普通权重仍按 `-ngl` 分配；8 GiB 首测应以原生 `inferssd-server.exe`、CPU 基线及保守的 `-ngl 1` 核对，分层通过日志逐级增加。[发布型启动器 L420–511](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L420-L511) · [fit 判定 L542–564](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L542-L564) · [生成原生命令 L706–737](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L706-L737) · [main fit 判定 L608–631](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/framework/src/inferssd/launch/typed.py#L608-L631)。
2. **`deepseek41` 和 `deepseek4` 是不同的 GGUF 路径。** `deepseek41` 有 `dsv` 启动 profile 及 Engram；`deepseek4` 有原生图和 SSD adapter，但 hash routing 层数 `dsv4_hash_layer_count > 0` 时 adapter 直接拒绝（此条件不等于 Engram 层数），且发布版友好启动器没有 `deepseek4` profile。main 新增该 profile，仍需 adapter 和实际张量布局通过。名称带 DeepSeek 或 GGUF 能被识别均不足以证明 SSD 模式可运行。[adapter L81–102](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/ssd/model-adapter.cpp#L81-L102) · [发布版 profile L160–181](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L160-L181) · [main profile L160–250](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/framework/src/inferssd/launch/typed.py#L160-L250)。

## 版本差异与发布选择

`git merge-base --is-ancestor` 成功；`git rev-list --count` 为 **42**；`git diff --shortstat` 为 545 文件、+16,508/−1,961（含迁移、许可证头、测试与 CI）。下面只列对部署有实质影响的差异：

| main 相对发布版 | 部署判断 |
|---|---|
| [#735](https://github.com/wici-ai/inferssd/commit/68f2295) / [#736](https://github.com/wici-ai/inferssd/commit/024a375)：新增 MiniMax M3 和多种原生 SSD MoE 的友好启动 profile | 发布已有多类原生 adapter，受友好 CLI profile 限制。`deepseek41` 两边都有，`deepseek4` 新增的是启动 profile；hash routing 限制仍在。 |
| [#715](https://github.com/wici-ai/inferssd/commit/732388a) / [#750](https://github.com/wici-ai/inferssd/commit/61bdb4f)：为实际 admitted prefill pass 定 KV/图预留，shared heap refit 覆盖该 pass 的内存 | 触及低内存和长提示的 admission 路径，发布版的实测阈值不能抄给 main，反之亦然。main 不是自动改变 `dsv` 非专家层数的修复。 |
| [#751](https://github.com/wici-ai/inferssd/commit/b537aa3)：取消的读操作保留驻留专家 | 对 cache/IO 尾延迟 A/B 有实质影响；`win-ring.cpp` 在两版之间无差异；IoRing 与 prefill lookahead 已是发布版功能（[#687](https://github.com/wici-ai/inferssd/pull/687)）。 |
| [#713](https://github.com/wici-ai/inferssd/commit/43ac0fc) / [#724](https://github.com/wici-ai/inferssd/commit/6d27e21)：AVX2 decode 内核和线程选择；[#738](https://github.com/wici-ai/inferssd/commit/ee53399)：CUDA graph capture 时预留 SGEMM workspace | CPU/GPU、批量或线程性能不跨版本外推，保持同一硬件和配置比较。 |
| [#755](https://github.com/wici-ai/inferssd/commit/da33a20) / [#756](https://github.com/wici-ai/inferssd/commit/5118fd7)：DFlash2 prefix restore 与显式 replacement prediction head 校验；[#770](https://github.com/wici-ai/inferssd/commit/ad6ceedb7980bf7e413bdcde2671e575d7098f73)：page checkpoint 不拆分 prefill | 草稿模型、prompt checkpoint 改动分别核对；page checkpoint 与专家 lookahead 是不同机制。 |
| main 新增独立 `windows-vulkan` preset，脚本重组（[#739](https://github.com/wici-ai/inferssd/commit/f3f7797)），另有 server 工具链相关变更 | 发布版 Vulkan 用 `windows-llvm -DGGML_VULKAN=ON`；main 打包脚本在 `scripts/release/`。使用原生 loopback 首测；本报告不审计开放式服务安全。 |

**建议先用固定发布包。** [官方 latest](https://github.com/wici-ai/inferssd/releases/latest) 本次指向 `261211.614`；官方 [CUDA 清单](https://github.com/wici-ai/inferssd/releases/download/261211.614/latest-windows-cuda.json) / [Vulkan 清单](https://github.com/wici-ai/inferssd/releases/download/261211.614/latest-windows-vulkan.json) 的 `revision` 都等于发布 SHA。Windows x64，最低 manifest 值为 `10.0.10240`、CPU 为 AVX2。CUDA 包 737,546,732 B，Vulkan 包 57,259,986 B。CUDA 清单中原生算力为 **8.6/8.9/12.0**，一般驱动门槛 **576.57**；清单对原生算力声明 minor compatibility 下限 **528.33**，仍须实际驱动支持显卡本身。NV 驱动/运行库不匹配可先切同标签 Vulkan 或纯 CPU，不需要升级到 main。[Windows 打包说明 L3–49](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/windows-package.md#L3-L49)

## Windows 构建、发布包与入口

- **预编译包**自带 `bin/inferssd.exe`（native console 包装器）、`bin/inferssd-server.exe`、探针、Python 3.12、DLL、模板和 `engine-resources.json`。有 GPU 时仍要对应显卡驱动；运行无需 VS/CMake/Ninja/Python/SDK。隔离首测用固定发布 ZIP，核对清单 SHA-256 后解压到各自独立目录，直接用其 `bin` 内的绝对路径；不用执行远程安装脚本或动 PATH/驱动。正式安装后的入口为 `%LOCALAPPDATA%\inferssd\bin\inferssd.cmd`，实际包程序位于 `%LOCALAPPDATA%\inferssd\current\bin\`。[包结构 L34–49](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/windows-package.md#L34-L49) · [入口 L162–187](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/quickstart.md#L162-L187)。
- **源码编译**：Visual Studio x64 Developer 环境（MSVC C++ 工具、Windows SDK ≥ 10.0.22000，为 `ioringapi.h`），LLVM `clang`/`clang++`、Git、Ninja、建议 CMake **≥3.23**（preset schema v4；CMakeLists 自身最低 3.19），框架 Python ≥3.9、setuptools ≥61；已有本地模型时框架无必需 PyPI 运行依赖，HF 下载才装 `hf` extra。Windows CUDA 用 `windows-cuda`，同类发布环境 CUDA Toolkit **12.9 Update 1** / `CUDA_PATH`，NVCC 的 host MSVC 用 `vcvars64.bat -vcvars_ver=14.44`；`clang++` 仍参与宿主 C++ 和包装器。Vulkan 用 LunarG SDK `VULKAN_SDK\Bin\glslc.exe`（该 CI 固定 **1.4.363.0**）。CPU 用 `windows-llvm`（CUDA 默认 OFF，Vulkan 显式 OFF 即可）。Windows 不要求 Linux `liburing`；运行动态探测系统 IoRing。打包还需要可用 `pwsh`/Python 打包器、Git 历史和受支持工具链；发布签名/发布权限不是本地 engine 构建依赖。[preset L1–11、L166–195](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/CMakePresets.json#L166-L195) · [实际编译器 L1–19](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/cmake/x64-windows-llvm.cmake#L1-L19) · [CI SDK L70–99](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/.github/workflows/package-windows.yml#L70-L99) · [CI host L175–194](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/.github/workflows/package-windows.yml#L175-L194) · [打包 CMake 参数 L124–158](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/scripts/package-windows.ps1#L124-L158) · [Python L1–25](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/pyproject.toml#L1-L25)。
- **框架真实公开 CLI**：`inferssd --version --json`；`inferssd serve -m MODEL [--ple TABLE] --context N --draft-model off --set key=value --host 127.0.0.1 --port N`；`inferssd cli -m MODEL [--ple TABLE] -p PROMPT -n N` 同样接受 settings/context；GPU 有 `--main-gpu INDEX` 或 `--split-mode layer --tensor-split 1,1`，这些不是 CPU 层数。`inferssd profile` 有模型/预算估算模式；`--memory-gib` 属于 profile，`serve` 不接受。`launch` 是内部 argparse 命令/开发入口，发行 `inferssd --help` 顶级只注册 `serve/cli/profile`，不要把文档中的 `inferssd launch` 当成发行可执行公开子命令。原生 `-ngl`/`-b`/`-ub`/`--fit` 请走 `inferssd-server.exe`。发布 `serve/cli -hf` 会下载；首测必须 `-m`。[公开 dispatch L27–52](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/cli.py#L27-L52) · [友好参数 L23–107](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/app/command.py#L23-L107) · [内部入口 L40–125](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed_command.py#L40-L125) · [GPU 选项 L166–177](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed_command.py#L166-L177) · [profile L85–130](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/machine/command.py#L85-L130)。

已有工具链时，可按下列命令复核源码构建（本次未执行）。发布源码需固定上文标签 SHA；对 main 使用独立目录和精确 SHA，保留足够 Git 历史以产生有效 build 编号。

```powershell
# 在发布版源码根目录、VS x64 开发环境：CPU 或 Vulkan 二选一
cmake --preset windows-llvm -DGGML_VULKAN=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
# Vulkan 改为 -DGGML_VULKAN=ON，并使用对应的独立构建目录，避免复用旧 cache。
cmake --build build-windows-llvm --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe --parallel 4
python scripts/engine-resources.py --build build-windows-llvm --output engine-resources.json
# CUDA 另开目录；环境已设 CUDA_PATH，nvcc 可用
cmake --preset windows-cuda -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
cmake --build build-windows-cuda --target inferssd-server inferssd-cpuprobe inferssd-ssdprobe inferssd-memprobe --parallel 4
python scripts/engine-resources.py --build build-windows-cuda --output engine-resources-cuda.json
```

## 模型、文件布局与 DSpark

**1214 checkpoint 证据边界。** 两个固定版本的友好 CLI 内置 DeepSeek 下载目录都指向 `DeepSeek-V4.1-Flash-1017` 的 Q8_0 10 分片；报告的 ISTA GSQ-RCO 示例也属于 1017。若本项目目标是另一个 1214 checkpoint，先用其现有 GGUF 核对 `general.architecture`、`experts`、Engram metadata、张量和分片，再作小上下文首测，不把 1017 的体积、可加载性和吞吐套给它。[发布版 catalog L39–61](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/app/catalog.py#L39-L61) · [main catalog L39–60](https://github.com/wici-ai/inferssd/blob/ad6ceedb7980bf7e413bdcde2671e575d7098f73/framework/src/inferssd/app/catalog.py#L39-L60)。

- **三个阶段分别验证**：原生可识别 GGUF `general.architecture`；`--ssd-model-facts` 返回非空 `experts` 才进入此部署方案；友好 CLI 还要求对应 profile。未获 adapter 认可的 MoE，原生常规图只能作为另一个全内存/映射负载方案评估，不能照搬 SSD 预算。以 `deepseek41` 为首选；`deepseek32`、`deepseek4`、`minimax-m3`、`qwen3moe` 等不要仅由发布说明推断友好 CLI 可用。`experts: null` 既可能是 dense，也可能是拒绝的 MoE，先核对 `architecture`、metadata 和具体张量。[模型 facts L124–181](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/ssd/model-facts.cpp#L124-L181) · [原生兼容表 L4–14](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/model-compatibility.md#L4-L14)。
- **Engram 三种布局**：mrfakename Q8_0 `engram.*` 每 Engram 层表；Unsloth/ISTA `ple.*` 统一 `per_layer_token_embd.weight`；antirez `e4m3_e8m0_32_row264` 每层 I8 原始 264 字节行在 CPU 解码。由 metadata 统一成哈希/门控表示，使用 mmap 时表留主机、随机按行取；无 token ID 的 embedding 输入跳过。ISTA GSQ-RCO 的五块 backbone + 共享 IQ4_NL 表用 `-m ...-00001-of-00006.gguf --ple X:\...Engram-IQ4_NL.gguf`；`--ple`= `--shard`，逗号列表，可重复。只允许因 table 补齐缺一片且总张量数吻合；纯表能替换原 model 表，其他重复名拒绝；内置表的 model 不额外指定。发布 `dsv` profile 将未显式设置的 `model.engram_prefetch` 从 registry `0` 提为 `1`，原生首测可手动 `0/1`，它和 routed expert lookahead 独立。`--ple` 是附加 GGUF shard 路径，不是任意 SSD 文件或数值开关。[布局与文件](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/deepseek-v41-engram.md#L6-L77) · [实际 metadata 分支 L2498–2548](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-model.cpp#L2498-L2548) · [分片加载 L692–804](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-model-loader.cpp#L692-L804) · [prefetch/行解码](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/models/deepseek41.cpp#L146-L237) · [dsv 默认 L588–604](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L588-L604)。
- **DSpark**：发布原生参数 `--spec-type draft-dspark --spec-draft-model DRAFT.gguf`。必须是能被 engine 判为 DSpark 的配套 GGUF；目标 `general.architecture` 必须是 `qwen4exp`，且 companion context 是一个序列、没有 target 的 SSD settings。Qwen4 的 MTP、DSpark、DFlash2 是不同路径。发布框架只有 `qwen4exp` 进入自动发现/测量选择；源码树测试覆盖不等于目的显卡、量化和提示一定加速。DeepSeek V4.1 首测固定 `--spec-type none` / `--draft-model off`；基准中所用 text GGUF 的描述也明确省略 MTP/DSpark。[原生形参](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/arg.cpp#L3726-L3767) · [配对检查与单序列](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/speculative.cpp#L2065-L2130) · [框架发现](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/launch/typed.py#L888-L922) · [基准权重差异 L55–69](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/benchmark.md#L55-L69)。

## 8 GiB 放置、内存和 I/O 边界

| 资源或开关 | 源码支持的操作结论 |
|---|---|
| **普通张量放置** | `-ngl N` 对尾部算层生效，输出层占一个名额：`0` 为 CPU；对发布版 `deepseek41`，`1` 先把输出层放 GPU，`2` 才包含最后一个重复块，依次递增。token embedding 默认 CPU；在第 0 层已上 GPU 等条件满足时才可能提升。普通非专家权重包括 attention / router / shared expert / 输出等，不能假定都可在 SSD 按专家单位流式读取。映射、保留及量化以 `--ssd-model-facts` 的 `tensors` 和加载日志为准。可显式 `--fit on -ngl auto --fit-target 1024` 作另一条候选路径，先固定 `-c`，不和手选 `-ngl N` 或 `--override-tensor` 混跑；本版 fit 失败后仍进入模型加载，**必须看日志**确认成功，不能把它当硬显存限额。 |
| **主机预算** | `host.budget_mib` 是引擎主机净用量 envelope（原生直启无 framework Job），`host.headroom_mib` 管可用内存的缓存水位，默认 512 MiB，读到不足先缩 RAM expert cache；必需 graph/compute/KV 等可以继续争用资源，超硬限仍会失败。官方友好启动另有 Windows Job commit 硬限，默认 policy 使用物理内存，Job limit = policy RAM + 离散 GPU dedicated bytes；`--set host.budget_mib=…` 只改引擎 envelope，不改这个 Job 上限。额外 WDDM non-local、物理可用、系统 commit、分页/压缩是不同观察量。硬件未知，不承诺最低 RAM；示例 24 GiB/2 GiB 仅供有足够空闲的 32 GiB 系统起步，实际须按 `facts + model/compute/KV 日志` 修订。 |
| **显存预算** | 8 GiB 是物理容量，先实际读空闲/设备 budget，扣常驻分配、普通权重、GPU KV/图/scratch/驱动余量，余量才可进专家缓存。`vram.budget` 用**字节**或 `auto`，`0` 关 GPU 专家路径和 whole-expert-layer 提升；不改普通张量放置。CUDA 数值是初始分配，不可单当硬上限；需要配合 `vram.max_slots` 和 `vram.reserve_mib`（MiB），slot 大小与最宽的该模型专家有关。CUDA 的 WDDM 守门和 pinned host KV 的 non-local guard 不等同于能把 Windows “共享 GPU 内存”加到 8 GiB 当显存。短上下文验证时保持 `kv.spill_directory=[]`；KV 是独立压力，后续再测。 |
| **CPU/GPU** | 显式非空 `expert.source` 才启用 CPU SSD sink，要求 `-np 1`；单设备或 layer split，禁 tensor split 和多 GPU row split。`--device none -ngl 0 --no-op-offload` 可建立纯 CPU 放置线；`-ngl N` 增加 dense GPU 放置且 `vram.budget=0` 时，路由专家仍由 CPU sink 计算。CUDA 可用独立专家 GPU 缓存；该标签的 registry 同时列 CUDA/ROCm/**Vulkan**，原生 Vulkan 有离散 GPU tier provider 和 UMA lane，实际须驱动/算子/设备测试；旧配置文档表仅列 CUDA/ROCm，不宜用来否定 Vulkan 原生实现，也不能把 CUDA 带宽/缓存行为照抄到 Vulkan。 |
| **专家读盘与缓存** | `--mmap --defer-experts --no-repack` 配合 `expert.source`（通常就是完整 GGUF 集，expert pack 并非必需；可另用匹配 pack/index），把支持的主要 `ffn_{up,gate,down,gate_up}_exps` 置于 CPU 文件映射、按文件偏移读取，避免启动 eager fault 或 GPU 全量复制。`--mlock`/张量全检会取消相关 defer；不要为确认 GGUF 完整而在 8 GiB 方案中加它们。Windows expert reader 使用 `NO_BUFFERING|OVERLAPPED`、读偏移/长度 4 KiB 对齐，优先 IoRing，系统不能建立时降为重叠 `ReadFile`；可选文件注册不成立时 IoRing 仍可用普通 handle。RAM cache 与 GPU cache 是运行时保留、可回收的 tier；初始 seed、冷/热路径和提示路由会改变命中，缓存不跨进程持久化；prompt/prefix cache 和 Engram 的文件映射是其他机制。 |
| **Prefill lookahead** | `prefill.lookahead=1` 默认：仅有 grouped prefill、有效下一路由层预测、测得命中/驱动条件及可用 RAM cache slot 时读，避开 GPU/RAM 已有项，将缺的优先投入下一层 RAM slot，必要时借 slot，容量归现有 cache。它靠层间 attention/router 与读盘重叠，只改变 I/O 排程，无可用 slot 或最后一层时不构成加速。`prefill.lookahead=0` 作 A/B；`prefetch.depth=0` 关的是 decode 下一层预测读，不是此项；长提示分多个 pass 会重新读该 pass 实际用到的专家，减 `-ub` 降峰值会影响 TTFT。 |

证据：[层分配、defer 条件 L5289–5384](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-model.cpp#L5289-L5384) · [原生 fit 的输出与参数限制](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/fit.cpp#L350-L375) · [fit 后继续加载](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/common.cpp#L1214-L1233) · [Job L2–29](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/framework/src/inferssd/platform/windows/resources.py#L2-L29) · [host/WDDM 预算 L155–196](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/configuration.md#L155-L196) · [原生 Windows ledger L209–268](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-ssd/host/ledger-native.cpp#L209-L268) · [CUDA WDDM](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-cuda/ggml-cuda.cu#L166-L194) · [非本地 KV guard](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-context.cpp#L688-L718) · [原生 settings L6–19](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-ssd/settings/registry.def#L6-L19) · [GPU 专家预算/回收 L37–62、L86–95](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/configuration.md#L37-L95) · [whole-layer 排除 L1888–1902](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-context.cpp#L1888-L1902) · [Vulkan 离散 provider L439–453](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-vulkan/vulkan-vram-tier.cpp#L439-L453) · [SSD context 限制 L270–305](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/llama-context.cpp#L270-L305) · [专家 offset index L33–85](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/ssd/model-source.cpp#L33-L85) · [Windows 打开文件 L192–211](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-ssd/platform/file.cpp#L192-L211) · [IoRing 注册与普通句柄 L139–180](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-ssd/io/win-ring.cpp#L139-L180) · [IoRing 回退与对齐 L471–505](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-ssd/io/win-ring.cpp#L471-L505) · [cache/预读规则 L97–161](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/docs/configuration.md#L97-L161) · [lookahead 实现 L4193–4282](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L4193-L4282)。

## Windows PowerShell 初测清单与回退

以下是供后续操作者复核的命令。本次只下载小量源码并静态审查，未执行 InferSSD、构建、探针、模型或 GPU 测试。只用已取得并验证的包和本地现有 GGUF；例子的路径、内存预算和设备名按现场替换。先核对 ZIP：

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'X:\staging\inferssd-261211.614-windows-x64-cuda.zip'
# CUDA: f207f3efd4730441c4772db9c54f3f7ae274f6fcc092bf8863ebae0370e684db
# Vulkan: 2d7c8e0d70a2e74dfaad2f64b24e98fb03100f6b27ee9ef37efc8d7f79563642
$root = 'X:\staging\inferssd-261211.614-windows-x64-cuda'
$cli = Join-Path $root 'bin\inferssd.exe'
$engine = Join-Path $root 'bin\inferssd-server.exe'
& $cli --version --json
& $cli serve --help
& $cli cli --help
& $engine --help
& $engine --ssd-schema
& $engine --list-devices
```

先验证版本 `revision=875de804…` 和后端 `capabilities.gpu_backends`，随后只读 GGUF 元数据。分片/PLE 不完整或 `facts.experts` 为 null，停止后续的 SSD 专家测试：

```powershell
$mainModel = 'X:\models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf'
$ple = 'X:\tables\DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf'  # 内置表改为 $null
$shards = @()
if ($ple) { $shards = @('--ple', $ple) }
$facts = (& $engine --ssd-model-facts $mainModel @shards | Out-String) | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or -not $facts -or -not $facts.experts) { throw '未通过 SSD 专家元数据门槛' }
$facts | Select-Object architecture,layers,draft_layers,files
$facts.experts | Select-Object @{Name='routed_layers';Expression={$_.layers.Count}},count,used,expert_bytes,expert_read_bytes
# 输出按张量逐项含 bytes；在此量化/文件上统计 ordinary 与 PLE 体积，再核对日志。
$ordinary = $facts.tensors | Where-Object { $_.name -notmatch '^blk\.\d+\.ffn_(up|down|gate|gate_up)_exps\.' -and $_.name -notmatch '(engram_embd|per_layer_token_embd)\.weight$' }
$ordinary | Measure-Object -Property bytes -Sum
$ordinary | Where-Object name -Match '^output(_norm)?\.weight$' | Select-Object name,bytes
```

用临时测试目录创建 settings。`expert.source` 保持引擎事实给出的路径顺序，forward slash 可避开 Windows JSON quoting。原生的 `--ssd-telemetry` **要求新文件**；每次重启使用不同名字。以下第一条运行后由 Ctrl+C 停止，再运行第二条，勿开两个模型服务同时抢内存。CPU/GPU 变量外的所有输入保持相同。

```powershell
$work = Join-Path $env:TEMP ('inferssd-smoke-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$s = Join-Path $work 'settings.ssd'
$sourceJson = ConvertTo-Json -InputObject @($facts.files | ForEach-Object { $_.Replace('\', '/') }) -Compress
@(
  'inferssd-settings 1'
  "expert.source = $sourceJson"
  'host.budget_mib = 24576'       # 示意：按实际可用 RAM 改
  'host.headroom_mib = 2048'
  'vram.budget = 0'
  'prefetch.depth = 0'
  'prefill.lookahead = 0'
  'model.engram_prefetch = 0'
  'kv.spill_directory = []'
) | Set-Content -LiteralPath $s -Encoding ascii  # 此版示例全为 ASCII 路径
$base = @('-m',$mainModel) + $shards + @('--ssd-settings',$s,'--host','127.0.0.1','--port','8088',
  '-np','1','-c','1024','-b','128','-ub','128','--mmap','--defer-experts','--no-repack',
  '--no-warmup','--fit','off','--cache-ram','0','--spec-type','none')
# A：纯 CPU 放置 + SSD 专家路径
& $engine @base --device none -ngl 0 --no-op-offload --ssd-telemetry (Join-Path $work 'cpu.jsonl') 2>&1 |
  Tee-Object (Join-Path $work 'cpu.log')
# B：只试输出层放 GPU；把 CUDA0 换成 --list-devices 的实际字符串（例如 Vulkan0）
& $engine @base --device CUDA0 --split-mode none -ngl 1 --ssd-telemetry (Join-Path $work 'gpu1.jsonl') 2>&1 |
  Tee-Object (Join-Path $work 'gpu1.log')
```

在第二个 PowerShell 窗口，用单机 loopback 复核 ready 和一次短生成，先用原生 completion 排除 chat template 的影响。验证 Chat Completions 时再给原生 server 加 `--chat-template-file "$root/templates/deepseek-ai-DeepSeek-V4.1.jinja"`（以 descriptor 为准）。

```powershell
Invoke-RestMethod 'http://127.0.0.1:8088/health'
Invoke-RestMethod 'http://127.0.0.1:8088/v1/models'
$body = @{prompt='One plus one equals'; n_predict=8; temperature=0; stream=$false; cache_prompt=$false} | ConvertTo-Json -Compress
Invoke-RestMethod 'http://127.0.0.1:8088/completion' -Method Post -ContentType 'application/json' -Body $body
```

**成功判据与升级顺序**

1. `--ssd-model-facts` 列出模型目标架构、完整文件及非空 `experts`；典型 ISTA IQ2_XXS 示例是 6 个文件、40 个路由层（实际数据以该 checkpoint 为准）。日志应同时有 `defer expert mmap probe ... active=1`、`keeping deferred expert tensors in mapped CPU buffers` 和 `[ssd_cpu_sink_io] read_ring backend=...`。持有完整的 `ssd.place.layer` 事件，`success` 正常，能区分 prefill / decode、`demand_bytes` / `read_bytes`、`cache_hits` / `vram_hits` 与 `wait_io_us`。仅 `/health` 成功不足以验证一次生成。
2. 对比 CPU 和 `-ngl 1` 的实际设备、`CPU.../CUDA.../Vulkan... model buffer size`、`offloaded ... layers`、KV/compute buffer、dedicated 与 WDDM shared 分量和 host available/commit。没有余量就回 `-ngl 0`；余量可信才试 `-ngl 2` 后逐层递增。GPU 构图/内存失败则先缩 `-ub`（`128→64`）、再 `-b`/`-c`，或者回落 CPU。每次只改一项，仍不满足预算就换已验证的小 backbone/量化；避免误把 CPU/普通 mmap 当成过关的 SSD 路径。
3. 分别 A/B `prefill.lookahead=0/1`（原生可附 `--ssd-prefill-lookahead 1`）、`prefetch.depth`、`model.engram_prefetch` 和专家 tier；同一提示/模型/批量，禁 prompt cache，区分刚启动与第二次请求，记录 TTFT、decode 时间和盘读量。看 `[ssd_cpu_prefill_lookahead]` 的候选/读完/命中，不仅看 enabled；8 GiB 上开启专家 tier 前重新检查普通权重、KV、图、驱动占用是否给 slot 留空间。CUDA 驱动/依赖失败切同标签 Vulkan 或纯 CPU，IoRing 初始化自动回退；用户可用日志判断这两种回退，不能将二者混同。
4. 回退包时 Ctrl+C 停当前绝对路径程序；核对端口已释放，再启动旧标签或同标签另一后端目录，重用原 GGUF，只给新测试目录/遥测文件。读盘错误时先复核本地 SSD、分片完整、原始路径及 4 KiB 支持；不用 `--no-mmap` / `--mlock` 当常规回退。档位仍不稳则停止这档：保留 CPU/local 元数据证据、错误日志和失败的资源余量，不把未测出的性能估计写成实测吞吐。

证据：[原生 facts/schema/telemetry 入口 L1118–1135](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/arg.cpp#L1118-L1135) · [facts 字段 L358–419](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/src/ssd/model-facts.cpp#L358-L419) · [原生 `--device/-ngl` L2410–2483](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/common/arg.cpp#L2410-L2483) · [原生 HTTP 路由 L181–195](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/tools/server/server.cpp#L181-L195) · [每层 telemetry L3455–3483](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L3455-L3483) · [lookahead 日志 L4390–4427](https://github.com/wici-ai/inferssd/blob/875de804fb0ac92f9ea76cc09bc807a680f4e75c/engine/ggml/src/ggml-cpu/ssd/cpu-sink.cpp#L4390-L4427)。

**证据复查**：`deploy/source/` 是本地小型源码浅克隆，当前 detached HEAD 指向发布提交，另含 main 快照的 Git 对象；正文引用均为固定提交原始链接。版本比对运行过 `git ls-remote`、`git merge-base --is-ancestor`、`git rev-list --count`、`git diff` 并交叉核对两个发布清单。KV 容量公式和 estimator 由其他报告负责。
