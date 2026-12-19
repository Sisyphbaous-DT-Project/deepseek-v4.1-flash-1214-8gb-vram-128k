# 64K 同题复跑 · 64K replay

[中文首页](../README.md) · [English](../README.en.md) · [完整复现](../BUILD.md)

## 先看题，再看成绩

这次保留了两道不同的 64K 检索题。首页的倍数来自第一道题，第二道题用来验证长文阅读档。每条记录都是单次独立启动，不把一次观测当作长期平均值。

|记录|用途|输入与输出|
|---|---|---|
|[原版](upstream/score.json) · nUHErY|固定上游提交 `7da63328` 的 CUDA 服务|[英文登记表](upstream/prompt-source.txt) · [原始请求](upstream/request.json) · [答案位置](upstream/answers.json)|
|[同题复跑](replay/score.json)|从本仓库公开源码编译的 v28|逐字节发送左上方同一份请求，完整返回 33 个 token，逐 ID 与原版相同|
|[v28 中文档](release/score.json) · NcJG4c|与 128K 阅读测试使用同一个交付构建|[中文清单](release/prompt-source.txt) · [独立请求](release/request.json) · 生成 12 个 token|

两次英文请求都保留 Top-6 专家、同一份五片 UD-IQ1_S、温度 0、seed 1234、关闭提示复用。两组都找对了四个数值，也都多输出了键名。严格格式判定为失败，结果原样保留。中文题四个数值与格式都通过。

|英文同题|上游 CUDA|公开版 v28|
|---|---|---|
|服务设置|[命令](upstream/command.txt) · [缓存配置](upstream/settings.ssd)|[启动计划](replay/launch.json) · [缓存配置](replay/settings.ssd)|
|上下文容量 / 实际输入|66,560 / 65,536|66,560 / 65,536|
|batch / ubatch 上限|512 / 512|8,192 / 8,192，内部注意力微批 1,024|
|CPU 线程 / GPU 卸载层参数|8 / 8|10 / 9|
|前瞻 / 预读深度|关 / 0|开 / 8|
|引擎读入策略|按需，微批可缩小|分组合并、主存缓存、在线批宽和预读|

不同构建、配置、后台负载、模型文件缓存和温度都可能影响速度。这里比较完整系统的两种配置。隔离某个机制的收益请看[受控实验](../实现与实机验证.md)。

## 不加载模型，直接复算

```bash
python3 -B check-public.py
python3 -B comparison/compare.py
```

脚本检查原始请求的 SHA-256，校验引擎上报的实际长度、缓存状态与输出数量，以 token 数除以相应阶段的秒数求吞吐。预填速度比为 466.6633 / 17.0254，增长率为（速度比 − 1）× 100%。解码统计采用引擎口径，包括 EOS。

- 首字延迟和整次耗时取自流式客户端的单调时钟，从发送请求算起。后者还包括读取结束事件。
- 读取量使用服务进程 `/proc/<pid>/io` 的 `read_bytes`，不是 SSD 全盘流量或模型文件体积。原始记录为 [resources.tsv](upstream/resources.tsv) 第七列峰值，复跑为收到完整结果时的计数。含启动与预读，采样边界略有差别。
- 主存峰值使用进程 `VmHWM`，以 KiB 记录。旧记录取 TSV 第五列峰值。整卡显存使用 GPU 采样，不将其当成进程专有显存。公开版英文复跑未单独采样显存，故同题表中不列显存降幅。
- 路径已替换，命令快照仅供复核。原始请求 SHA-256 为 `6fdef622ef61375d590e2c8c6cb8d69dd1f45036df58bc74878d2796bc28de0c`。

## 本地重放 · Run it yourself

After building v28, stop any other inference service. The replay script launches a fresh local server, sends the archived request to `/completion`, checks the input and output counts, scores content and formatting separately, and stops its own server. It needs the five target shards only. Use an empty output path.

```bash
export DS1214_LAB="$HOME/ds1214-v28"
python3 -B comparison/replay.py --out "$DS1214_LAB/my-replay"
python3 -B comparison/compare.py --replay "$DS1214_LAB/my-replay/score.json"
```

The published replay used byte-identical English input, the same sampling parameters and the same 33 output IDs. Numeric content passed in both runs, while both printed labels in addition to numbers. The second table uses an independent Chinese prompt of equal length. See the JSON files for the exact output and raw timing values. Process reads include startup and read-ahead. Rates are single-run observations on one laptop.

## 其他实测的证据

[32K 索引器](prefill-32k.json) · [2K 后缀续写](suffix-2k.json) · [2K 代码修复](code-2k.json) 各含计分、运行配置和命令。它们记录研发期间不同策略的单次结果，不属于同一次请求。完整测量记录见 [evidence/](../evidence/)。
