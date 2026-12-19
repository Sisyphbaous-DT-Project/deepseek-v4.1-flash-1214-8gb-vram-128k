# 31 · 1214 投机解码候选和证据边界

## MicaQuant 1214 DSpark MRE

通过公开镜像读取 [发布方 c9247319 固定模型卡](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE/blob/c9247319d815e366b5ee1ac0a9a9650350c8e113/README.md) 和 [固定目录](https://huggingface.co/MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE/tree/c9247319d815e366b5ee1ac0a9a9650350c8e113)。[本地文字快照](speculation/card.md) 与 [目录 JSON](speculation/tree.json) 在 speculation 中。此次只获取普通文本和目录，不访问模型文件。主站直连未成功，模型卡 23578 字节，目录声明单个 `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf`，4139505728 B（约 3.855 GiB），LFS 声明 SHA-256 `7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942` 与卡片一致。该值未通过模型文件实算。HF 公开 API 报 architecture=dflash、总元素 14225362146，base_model 指 1214。**它是 DSpark 的一种量化，不能因此再算成一套独立训练的普通 DFlash。** 作者明确要求 1017 与 1214 分开。

### 四个容易混淆的容量

|对象|容量|用途|
|---|---:|---|
|整个 GGUF|4.139506 GB|含文件开销，非主模型|
|9 个路由矩阵|3.503555 GB|3 层，每层 128 个草稿专家|
|非专家区|约 630.7 MB ≈ .5874 GiB|含三层共享、注意力、fc、Markov 等，不含主干词表头和临时空间|
|108 个草稿专家|985.375 MB ≈ .9177 GiB|模型卡 16 GB 档的独立预算，加非专家后约 1.505 GiB|

Q2 类型需按块编码复算。每个完整专家 `3×5120×2304×66/256=9123840 B`，384 个共 3503554560 B。表中总张量约 4134.24 MB，其余约 5.27 MB 为容器及元数据差额。不能以文件长度减 630.7 MB 再均分给专家。上述精确值由 [官方几何和调用推导](agents/wave-08/dspark/report.md) 加 IQ2_XXS 块长交叉计算，替代该附录仅凭 4.14−.6307 所作的近似。5 个新提案在草稿端消耗 45 次路由调用，唯一专家介于 9 和 45，逻辑载荷 **82.115–410.573 MB/轮**。均匀独立路由下期望为 `384[1−(125/128)^5]` 个。若全部读盘，在 2.85 GB/s 下单此项约 29–144 ms。常驻主机改用 RAM 读或 H2D 计费，不能重复省两次。若每层只激活同一组 3 个，45 次计算仍在。

**显存挤压。** 128K S 上轮解码约 4.243 GiB，过程上限 4.95 GiB，仅加 .5874 GiB 约 4.830 GiB。剩余约 123 MiB 还要容纳草稿图、并行验证、分配粒度、回滚与拷贝槽。M 已占约 4.389 GiB，非专家加入就过线。即使访问主机 RAM，完整草稿专家区也会占约 3.263 GiB。旧 8 GiB 主干热槽不可能免费保留。卡片的 48/36/24 不可照搬。单个 128K 阶段要改放置或在草稿/验证阶段复用 scratch。绝不能把主模型加草稿总和当成 GGUF 已支持的运行时。

### 发布者陈述的量化与效果

作者称在 5880 个校准窗口以 256 列 Hessian-GPTQ 压缩路由，`H_e=(H_obs+64 H_layer)/(n_e+64)`，稀有专家向层均值收缩。9 个敏感矩阵 Q8_0，16 个大矩阵 Q6_K，Markov 保持 BF16，原置信投影 F32。详见卡片 101–143 行。三件事要拆开看。

- 882 个窗口的 99.7% 是相对于未压缩草稿的随机期望 `1+a` 保留比例。92.40% 是相对草稿教师的 top-1 一致。两者均不能直接作为真实目标每位置的通过概率。
- 作者的 RTX 5070 Ti 16 GB、96 GB、9700X、Windows 11 上，M 主干 32K 的 8 个 prompt，随机采样 `T=1,top_p=1`，对无草稿 +25.6%，对同调参原草稿 +10.4%，纯 DSpark 接受率 80.3% 对 82.0%。M 512K 六题对同调参 +9.2%，对默认 +13.9%，没有该项对无草稿结果。另一主干 GSQ-RCO IQ2_XS 在 32K 对同调参只 +2.8%。未公布用于迁移的绝对单流耗时、每轮宽度和各层冷专家轨迹。报告中的 4/4 采样检查没有拒绝零假设，不等于数学证明。卡片自己记录了异构舍入导致的贪婪分叉。
- 3.79 GB 的 IQ1_M 草稿据作者陈述因 CPU `pdep` 解包慢、KL 更高而未发布。较小的 3.994 GB 和 4.073 GB 是密集部分的设计对照，不能列作现货。`conf_proj` 保留原位也不能保证改量化后在 S、不同语料和不同验证成本下 .12/.50 最优。

### 与现有 InferSSD 的直接配对

在 [当前审阅主线 7da63328 的 speculative.cpp](https://github.com/wici-ai/inferssd/blob/7da63328aa6d46462cc29ca2a6101402dca167dc/engine/common/speculative.cpp#L704-L731) 第 712–713 行，`dspark && llama_model_dspark_has_markov_context(...)` 会抛出不支持异常。[2108–2129 行](https://github.com/wici-ai/inferssd/blob/7da63328aa6d46462cc29ca2a6101402dca167dc/engine/common/speculative.cpp#L2108-L2129) 还有对目标 `qwen4exp` 的配对限制。第 25 章审过的旧发布版也有阻碍。仅找到 draft-dspark 选项不能证明能装这个文件。显式去掉检查仍缺少合法 tap、Markov 采样、验证图与状态回滚支持。

## 独立候选查新与修订

[分组调查](agents/wave-08/catalog/report.md)、[来源](agents/wave-08/catalog/evidence.md) 与 [检索记录](agents/wave-08/catalog/search.md) 有各路线的证据边界。主研究随后通过另一条公开镜像 JSON 通道取到 10 次查询清单（本地记录 `speculation/catalog_index.json`）、候选摘要（本地记录 `speculation/more_cards.json`）、固定树和 manifest（本地记录 `speculation/extra_index.json`）。精确名查询 149 条，直接 base_model 过滤 182 条，quantized 过滤 132 条，集合重叠。两条宽查询达到页数上限，10 次查询去重 1241 个 ID，包括旧版和宽泛匹配。名称/关系/标签都会漏检，不能声称全网穷尽。以下按较新的证据修订分组报告。

1. **Maya 有更新。** [af3e71e8 的 Maya-XS 目录](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/af3e71e8120a88709a64417421ca52f06da39882/Maya-XS) 现在已列出五片，合计 278123497220 B，另有 XS2 `.bin` 4251725568 B 与 99146 B JSON。不过[同版作者说明](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/blob/af3e71e8120a88709a64417421ca52f06da39882/README.md) 仍标 work in progress。故不能继续说缺 02/03，也不能说已验收完备。即使单独从历史 D 盘 298391957504 B 空间起算，五片与二进制就只剩 14.92 GiB，低于研究预留。绝不可把这个历史余量当正在下载时的实况。
2. **另一套约 4.12 GB 的 1214 DSpark。** [LookAtMyQuant e7682228](https://huggingface.co/shinmegamiboson/DeepSeek-V4.1-Flash-1214-LookAtMyQuant-dspark/tree/e768222893fbe6346808c0c18289e1f2f870fb4d) 的 `dspark_rtr2.safetensors` 为 4118604992 B，需要自有 manifest；原始文件 7933133072 B。作者明确主干测速不带草稿。它比 MRE 小 20900736 B，差距不到 0.51%，不足以决定胜者。另有 [Unsloth d84dcdef](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f) 根目录 Q8_0 草稿 7976914912 B、dspark 子目录的 BF16。第一个验证对照宜先锁同版、同目标、同采样协议。Lucebox 两档约 4.923/7.966 GB，Abyss 等路径需看专用 ABI。ggml-org、Atomic、EXL3、MLX 的权重与端侧能力分列在附录。
3. **DFly2 有单独为 1017 微调的版本。** 附录未能取得的 [ElXreno 92843f89](https://huggingface.co/ElXreno/DS-V4.1-Flash-1017-DFly2-B6/blob/92843f890a9cedcc356e297dd6853e9a1ffd35b6/README.md) 明确从 AngelSlim 无日期版起步，对 1017 适配约 0.811B 非路由参数，保留 384 个专家。作者报告 28K 工具任务由 2.419 改至 4.656 tokens/pass，不能外推 1214。[配套转换树](https://huggingface.co/ElXreno/DS-V4.1-Flash-1017-DFly2-B6-GGUF/tree/7188a07c511f3e6a4247ac756717dba9b3122d85) 有 8089959360 B GGUF，另有 870512864 B dense 和 3330255616 B EXL3。DFly2 借用目标 28/32/36 层稀疏索引与 KV，与 DSpark 37/38/39 tap 不可替换。见 [AngelSpec](https://github.com/Tencent/AngelSpec)、[vLLM #70137](https://github.com/vllm-project/vllm/pull/70137)。保留为独立长文研究，不把 1017 当 1214 的已验证适配。
4. **ASpec 有一项需谨慎更新的线索。** [SubconsciousDev 15bcfa9a](https://huggingface.co/SubconsciousDev/deepseek-v4.1-flash-1017-dspark/tree/15bcfa9a069d3a833b0d55d446417e45d8da6a8b) 公开目录有 7933131680 B 权重和 `dspark_export.json`，训练字段含 attention 和 QAT。README 只有许可证。可以确认该发布者有 1017 训练导出，不能确认它就是论文那一套 ASpec，更没有 1214 配对证明。
5. **DFlash、DFlash2、EAGLE 与传统 MTP** 各自独立保留。DFlash 的块扩散、DFlash2 的卷积与 selector、EAGLE 的特征递推和树验证、传统 NextN 的跨步状态不能靠文件名兼容。查到无日期 V4.1 的 DFlash 研究基线，未查到这些架构可核验的原版 1214 专用公开权重加端侧实现组合。名称带 `mtp` 的常是 DeepSeek 自带 DSpark，或来自改过的目标。`num_nextn_predict_layers=3` 不能推出三个传统独立 MTP 头。详见 [DeepSpec](https://github.com/deepseek-ai/DeepSpec)、[DFlash](https://github.com/z-lab/dflash)、[DFlash2](https://inco.ai/blog/dflash2/)、[EAGLE](https://github.com/SafeAILab/EAGLE)。另设无专用权重的 n-gram、suffix、Prompt Lookup、确定性草稿与自投机基准，外部软件支持须各查验收器。

## Project Maya 的版本差异与可借鉴部分

[固定 v1.2.16 源码审计](agents/wave-08/maya/report.md) 和 [15 段原始证据](agents/wave-08/maya/source-evidence.md) 是本节依据。主干 1214、MRE 模块和上游打包器三者必须分别验证。

- [外部导入工具 48–99 行](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L48-L99) 只允许 F32/BF16/MXFP4，并再次要求 expert 为 MXFP4。MRE 的 IQ2_XXS、Q6_K、Q8_0 不在白名单。另一方面，内部 `drafter_pack.py` 能对原有 Maya 旁件进行其他格式的重编码，GPU 和 CPU 源码也有相应低位核。故发布者能在某个 pack 上测速、当前公开导入工具仍然拒收新 GGUF 两件事可以同时为真。发布者的实际打包脚本、manifest 生成路径、是否有未合并改动仍不确定。保护几何、tensor 名、分组切片、块长、offset、校验和、CPU/GPU 格式配对后才可扩展导入；只删除白名单无效。
- 当前 `pack_gguf.py` 的 drafter 参数指 JSON，且需同名二进制。安装清单指 1017。`--dspark on` 在缺少 mtp 的包上可只告警；`off` 保留加载的草稿，`none` 不载入，且纯无草稿对照还必须关掉后缀提案。官方默认、作者测试值和推导最优值分别看待。
- [设备加载](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4689-L4728) 的主干非路由、输出与草稿固定权重需要先容纳于设备，随后还有工作区和保留量。S 的非输入非路由有效字节已约 6.154 GiB（包括输出），面向约 5.7 GiB 可用显存的原布局有严重障碍；CPU lane 只能分担路由专家。除非证明相应运行表示明显缩小或可分层，不能承诺此版 Maya 在这台机器上原生装入。后文按层重新上传稠密权重属于拟议改造。
- 借鉴 `seed_drafter` 只用已提交的 tap，`draft_` 五槽一次过三层，`LAZY` 只晚算部分词表头。验证端按 `[anchor, proposals]` 求目标分布，首拒即截，恢复 raw 环和压缩器，单独保留新 anchor。当前多会话和单流采样能力不同。`top_k=0` 在所审 Maya 采样核限制为 64，不能从 `top_p=1` 推出全词表不截断；随机草稿模式与部分 penalty/lookup 组合互斥。脚本中的 `draft_ms+verify_ms` 不等于完整墙钟。后文多段算法与动态信号均非现版 CLI 功能。
- DS4 相关代码按该版本 MIT 条款保留版权和许可，Maya 内 Qwen4 和第三方目录另依各自许可证。模型、工具、量化发布三者也应分别核对。没有复制其生产实现。
