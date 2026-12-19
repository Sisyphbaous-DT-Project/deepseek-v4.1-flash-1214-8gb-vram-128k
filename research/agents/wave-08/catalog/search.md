# 检索清单与边界

## 当前批次

| 路径 / 实际查询组 | 结果 |
|---|---|
| [HF 主站模型索引](https://huggingface.co/api/models?search=dspark&limit=100)、两版的 HF 树/配置、[Z Lab DFlash2 collection](https://huggingface.co/collections/z-lab/dflash-2) | 当前访问通道连接失败；用可读的作者 GitHub 发布列表作补充。 |
| HF-Mirror `/api/models` 名称：[dspark](https://hf-mirror.com/api/models?search=dspark&limit=100)、[1214](https://hf-mirror.com/api/models?search=DeepSeek-V4.1-Flash-1214&limit=10)、[1017](https://hf-mirror.com/api/models?search=DeepSeek-V4.1-Flash-1017&limit=10) | FetchURL 未抽取出可用正文；不是 API 返回 `[]`。普通 `/tree` 部分 403，内置浏览器当前研究组不可用；未绕行。 |
| HF-Mirror 关系：[1214 base_model](https://hf-mirror.com/api/models?filter=base_model%3Adeepseek-ai%2FDeepSeek-V4.1-Flash-1214&limit=10)、[1017 base_model](https://hf-mirror.com/api/models?filter=base_model%3Adeepseek-ai%2FDeepSeek-V4.1-Flash-1017&limit=10)、[1214 quantized](https://hf-mirror.com/api/models?filter=base_model%3Aquantized%3Adeepseek-ai%2FDeepSeek-V4.1-Flash-1214&limit=100&full=true)、[1017 quantized](https://hf-mirror.com/api/models?filter=base_model%3Aquantized%3Adeepseek-ai%2FDeepSeek-V4.1-Flash-1017&limit=100&full=true) | 正文未取到；关系网页只出标题/镜像广告；亦尝试官方、Lucebox、Unsloth 重点 `/api/models/{repo}/tree/{revision}`。不填当前命中数、截断数或空仓结论。 |
| 公开模型与实现关键词（WebSearch，精确名与无日期名分开） | `DeepSeek-V4.1-Flash-{1214,1017}` 分别与 `DFlash`、`DFlash2/DFlash-2`、`EAGLE/EAGLE3/EAGLE-3`、`standalone MTP/NextN/drafter/safetensors/speculator` 组合，并使用 HF/GitHub 域；`DSpark + quant/GGUF/Q8_0/BF16/Q4_K/EXL3/MLX` 用于找本文量化候选，另从 `mxxm-t` 模型卡追到 DFly2。出现的 Qwen、GLM、DeepSeek V4-0731、R1-Distill 和论文同段提及已拆分。 |
| 研究分支与相似名：DSpine、Medusa、suffix、ngram、VSpark、DLite、TVP、ASpec、DFly2 | 先用文本卡/论文核目标，再用 GitHub 公共 API 查 `repo:vllm-project/vllm is:pr "deepseek-v4.1" "dfly2"`，返回 3 条，其中两条明确 1017，一条 GLM。对照 GitHub `#70137/#71558`、oMLX `#5724/#5725`、Maya `#1321`；ASpec 作者公告核对为 1017 托管。另做 GitHub `"DeepSeek-V4.1-Flash-1214" "DFly2"`（1 条，#429 仅在验证段测目标模型的 prefill 调优；无 DFly2 配对）和 `"DeepSeek-V4.1-Flash-1017" "DFlash2" is:pr`（109 条，只核首 3 条，DFlash2 属 GLM 或 Qwen；1017 属 DSpark）。没有把运行时技巧或其它目标的工件纳入。 |
| 原文与厂商通道 | Z Lab、Inco、SafeAILab、DeepSpec、AngelSpec 的发布/训练表；vLLM、SGLang、llama.cpp、TokenSpeed、Lucebox、Gufo、Basalt、Abyss、oMLX 的文档与公开实现。HF-Mirror `raw` 文本、GitCode 1017 卡、ModelScope `repo/files` 只读成功案例见 [evidence.md](evidence.md)；ModelScope `gpuworks` INT4-W4A8 仅见索引/摘要，草稿量化及完整度未核，不计。 |
| 论文 | 上述原文可直接读 arXiv 摘要/HTML。结构化 arXiv 搜索后端将 `OR` 解析为普通词且返回 HTTP 400，本轮没有形成结构化搜索结果文件；不以该错误作为学术缺失证据。 |

## 已存索引交叉核对（非本轮分页）

- [wave-01 研究](../../wave-01/weights/1214权重与极低位量化调研.md)保存了 HF-Mirror 首轮精确名／直接 `base_model`／直接 `quantized` 的分页记录 **177/155/109**；后续因 429、超时未穷尽递归。可复查其 TSV（本地记录 `../../wave-01/weights/hf-api-index-snapshot.tsv`）。
- [wave-04 刷新](../../wave-04/refresh/1214刷新与独立排序.md)将 **1214** 三路分页至末，分别 **186/162/116**；还查 `finetune` 42、`adapter` 5、`merge` 0，与其它名称合并 197 条候选；宽搜未翻尽。此次用它的 [detail-pass.json](../../wave-04/refresh/detail-pass.json) 和 supplement.json 查具名树记录，没有把它的计数当作 1017 或本轮结果。

## 复查标准

- `base_model` 既可指训练目标，也可只指被转换的草稿仓。沿卡片链追到精确目标与 revision；无后缀 V4.1、1017、1214、V4-0731 各独立计。没有填写规范标签的仓可能遗漏；检查文件名时同时看卡片、合法的文本文档、树和专用加载路径。
- 能升级发布证据的最小组合是**目标 revision + 公开完整的草稿文件/索引与大小 + 对应实现 pin**；算法/加载器支持、发布者自报与独立验证分别记录。检索未覆盖所有 HF 分支、未索引/私有仓、无标识派生仓或非公开服务。
- 只读文字及公开元数据；没有请求模型权重下载、HEAD 或 Range，没有本机推理、执行第三方代码、部署或框架开发。历史作者自行使用的取证方法没有在本轮复做。按分工不展开 MicaQuant。
