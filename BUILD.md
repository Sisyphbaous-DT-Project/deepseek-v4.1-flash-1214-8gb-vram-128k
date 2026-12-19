# 构建与复现 · DS1214 v28

[首页](README.md) · [English quick start](README.en.md) · [技术报告](实现与实机验证.md) · [测量方法](comparison/README.md)

## 1. 环境和空间

本仓库的运行和构建目标是 Windows + WSL2 Arch Linux、RTX 4070 Laptop 8 GiB、32 GiB 系统内存、单张 GPU、一个并发槽位。构建脚本指定 CUDA **sm_89**。不同算力架构要相应更改 `build.sh` 的目标并重新验证。上游的其他后端不属于本次硬件实测范围。

- 在 WSL 内用普通用户操作，确认 `nvidia-smi` 能识别显卡，`/usr/lib/wsl/lib/libcuda.so` 可读。需要支持 CUDA 12.9 的 Windows 驱动、Python 3.11+、Bash、GNU 编译工具、Git、curl、bsdtar、tar、ar、xz、flock、pgrep。Arch 的 `base-devel`、`libarchive`、`util-linux`、`procps-ng` 可提供其中大部分命令。
- 主模型五片合计 **232.98 GB**，可选草稿约 4.14 GB。建议为权重、工作目录和少量实测预留 260 GB 以上的可用 SSD 空间。长测会产生额外记录，留意 WSL 虚拟磁盘与宿主盘余量。
- 建议将仓库、权重和构建目录放在 Linux 文件系统。主模型需要直接 I/O 和 io_uring。运行期间不要让其他模型占满显存，给 WSL 留足可用内存。测得的进程峰值接近 20 GiB，WSL 实验可用总量约 25.4 GiB。
- 启动器要求至少 12,288 MiB 可用主存、6,400 MiB 空闲显存。通过预检后，执行器仍会检查实际内存申请。默认只监听本机回环地址。

## 2. 准备依赖

从本仓库根目录执行。完整源码已在 [ds1214/](ds1214/)，无需额外克隆上游或应用补丁。

```bash
python3 -B check-public.py
python3 -B fetch-toolchain.py --list
python3 -B fetch-toolchain.py
python3 -B prepare-toolchain.py --check
export DS1214_LAB="$HOME/ds1214-v28"
python3 -B prepare-toolchain.py --dest "$DS1214_LAB"
bash build.sh
```

`DS1214_LAB` 必须是新目录，保留在仓库外。建议使用不含空格的短路径。准备工具链只需要执行一次。以后打开新终端请重新导出它。编译默认并发 10，可用 `DS1214_JOBS=4 bash build.sh` 降低并发。若本地已修改源码，要先检查差异再更新自己的源文件清单，脚本会拒绝在不匹配的源码上续编。

[工具链清单](toolchain-lock.json) 固定了 20 个包的名称、大小和 SHA-256。下载器将它们放到 `toolchain-cache/<group>/`，只从 HTTPS 源下载。工具链在工作目录内解包，不替换系统编译器、系统库或显卡驱动。包来自 Arch、Debian、NVIDIA，各自许可适用。网络不可用时可手动下载同一文件，或为下载和准备命令指定相同的 `--cache /path/to/cache`。若仓库镜像轮换，须找回清单指定版本，不要跳过哈希检查。

## 3. 权重

仓库提供引擎、分词测试夹具、校验值和可复现脚本。推理权重请依各自的模型许可获取。请保留原文件名，避免把不同量化或修订混在一起。

|用途|来源|默认存放位置|
|---|---|---|
|阅读、聊天和所有其他模式所需的五片主模型|[Unsloth UD-IQ1_S 文件目录](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ1_S)|`$HOME/models/ds1214/UD-IQ1_S/`|
|固定或动态投机解码用的 IQ2_XXS 草稿|[MicaQuant DSpark MRE](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE/tree/c9247319d815e366b5ee1ac0a9a9650350c8e113)|`$HOME/models/drafts/MicaQuant-MRE/`|

五片主模型和第六个可选文件的确切文件名见 [weights.sha256](weights.sha256)。默认布局下可这样核对。读完整个模型需要一些时间。

```bash
manifest="$PWD/weights.sha256"
(cd "$HOME/models" && head -n 5 "$manifest" | sha256sum -c --strict)
# 安装了 DSpark 时再检查第六项
(cd "$HOME/models" && tail -n 1 "$manifest" | sha256sum -c --strict)
```

其他位置用 `DS1214_MODEL_DIR` 指定主模型目录，用 `DS1214_DRAFT` 指定草稿文件的完整路径。模型应在引擎的同一 WSL 发行版内可读。

## 4. 启动与验证

```bash
export DS1214_LAB="$HOME/ds1214-v28"
bash start-128k.sh --check
bash start-128k.sh
```

用另一个终端进行健康检查与首轮问答。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18821/health
curl --noproxy '*' -N http://127.0.0.1:18821/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"计算 17 加 25，只写数字。"}],"temperature":0,"stream":true,"max_tokens":48,"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":false,"thinking_mode":"chat"}}'
```

按 Ctrl+C 退出，切换任务时按需重启。Windows 可从仓库目录直接运行 `start-128k.cmd --check` 或双击 `start-128k.cmd`，默认发行版为 `archlinux`，默认用户是该发行版的默认用户。可用 Windows 环境变量 `DS1214_WSL` 更改发行版。脚本不读取交互式 Bash 配置。使用自定义模型、工具链路径或 WSL 网络共享路径时建议直接在 WSL 终端运行。

## 5. 复核实验

先关闭正在运行的服务，以下命令依次执行。建议将每次输出放进全新目录，避免覆盖或混淆历史记录。

```bash
python3 -B verify-kernels.py --fixture-dir /dev/shm
python3 -B verify-server.py --task read --out "$DS1214_LAB/service-check"
python3 -B comparison/replay.py --out "$DS1214_LAB/replay64"
python3 -B comparison/compare.py --replay "$DS1214_LAB/replay64/score.json"
bash verify-context.sh 65536
bash verify-context.sh 131072
# 下面两项另需 DSpark MRE
python3 -B verify-server.py --task read --integrated --out "$DS1214_LAB/integrated"
bash verify-context.sh 8192
```

[核对首屏数据](comparison/README.md) 只需 Python 标准库。可运行 `python3 -B results-view.py` 重建 [87 条记录的本地对照页](benchmarks.html)，在本机用浏览器打开 HTML。GitHub 的文件预览只显示网页源码。服务参数在 `$DS1214_LAB/service-runs/`，复核实验默认写入 `$DS1214_LAB/benchmarks/`。不要把含有实际用户内容的本地运行目录加入提交。

## 6. 与上游逐项比对

[upstream.json](upstream.json) 记录上游修订、变更清单及校验值。[ds1214.patch](ds1214.patch) 是同一份 v28 源码相对上游的统一补丁，便于审阅或重建。含 58 个修改文件和 16 个新增文件。当前补丁包含工具调用兼容性修复及回归测试。若需复现最初发布时的源码，请检出提交 `814d168`。请勿将它重复应用到本仓库的 ds1214 目录。

```bash
repo="$PWD"
git clone https://github.com/wici-ai/inferssd.git "$DS1214_LAB/upstream-check"
cd "$DS1214_LAB/upstream-check"
git checkout --detach 7da63328aa6d46462cc29ca2a6101402dca167dc
git apply --check "$repo/ds1214.patch"
git apply "$repo/ds1214.patch"
sha256sum --check --strict --quiet "$repo/source.sha256"
```

交付记录中的旧工作路径都已替换为示例路径。原始实验的二进制摘要用于区分测试环境。公开源码给修改文件加了归属说明，当前源码哈希以 [source.sha256](source.sha256) 为准。
