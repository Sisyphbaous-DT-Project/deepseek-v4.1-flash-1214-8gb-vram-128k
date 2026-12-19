# 24 · 把 DeepInfer 的计算裁剪移植到单盘笔记本

源码锚为 [deepseek-ai/DeepInfer 53934847](https://github.com/deepseek-ai/DeepInfer/tree/5393484725695547dbe5e84f28688ea5b11ea762)，保存 `references/DeepInfer`。深入审计见 [YOCO 与 SWA](agents/wave-04/yoco/YOCO与SWA审计.md)、[算子与许可证](agents/wave-04/operators/DeepInfer-算子与移植审查.md)、[DSpark 验证调度](agents/wave-04/dspark/附录-DSpark动态验证与SSD并集.md)。

## 1. 直接部署为何排在后面

[README](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/README.md#L3-L94) 给出 Linux、GCC ≥13、Python 3.12、NVIDIA CUDA ≥13.2、SM100 或 aarch64 昇腾 950。示例默认 1017，运行它可能自动下载模型。开源版提供离线执行，完整生产 KV 系统、分离服务编排和跨副本均衡未全交付。公开 SM100 图来自 prefill 4 卡、decode 64 卡。WSL 可以改变宿主 API，无法给 Ada SM89 加入 SM100 专用指令。FlashMLA 和 DeepSelect 固定构建、DeepGEMM FP4 索引、DeepEP 通信均有各自限制。应在 InferSSD 上独立实现可移植的算法和接口。发布时保留原始 LICENSE/NOTICE 与修改声明，各 vendor 逐项看许可，尤其不能推断昇腾依赖与主项目同许可。没有运行官方示例。

## 2. 哪些计算可以省

[官方部署问答](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/doc/inference_deployment_qa.md#L217-L245) 明确说短重放得到近似 SWA。当前 [decoder_layer.py](https://github.com/deepseek-ai/DeepInfer/blob/5393484725695547dbe5e84f28688ea5b11ea762/deepinfer/model_executor/models/decoder_layer.py#L134-L175) 在首个 consumer 同时保留 **full attention-norm hidden** 和 compact 视图。目标层号从 0 起。保留 0–19 层全部新输入计算，含两层 Engram。第 20 层的历史 KV 和 index K 针对所有新位置写入，已验证并命中的历史页只读。20–39 层 Q、raw SWA 和 FFN 只为尾部需求服务。主历史仍可见全长，不能把整个上下文裁到尾部。`compact` 改变 query 布局，`mask` 保持原形状但屏蔽窗外键，两者的相同结果不能证明相对 `off` 的无损性。`DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` 属于官方引擎，不能给 InferSSD 直接设置来启用。公开代码还有早期 chunk 留一行占位的实现细节，研究实现要显式处理空 query，而非盲目复制。

**从结果反推数据依赖。** 在后半共享投影已完成、层内只有滑窗跨 token、其他混合操作逐位置且严格因果的条件下，末位每往前过一层最多需要左侧 127 行。请求最后一个 logit、保留 6 个可撤销位置时，边界最长需求 `max(1+20×127,(128+6)+19×127)=2547`。向上按 128 对齐到 2560。一种保守实现是对后半各层执行这个矩形，在最左端算出的暖机行可能是错的，只能把安全闭包内的结果交给下一轮。先禁用 DSpark 和整段 prompt logprobs。若需更多回退或完整草稿 tap 窗口，按最早实际消费者重新推导闭包，不能拿物理环的余量当结果正确性证明。

**更细方案。** 让第 j 个后半层（j=0..19）只产生后层实际请求的输出，若 j<19，保留 `134+(18−j)×127` 个位置，j=19 只求末位。每层另把较宽的前沿用于写 raw K。这样 20 层合计 FFN/输出需求为 24,264 行，矩形为 51,200 行。该提案要单独处理 layer 20 候选块及跨层 top-k 继承、HC lazy mix、全长投影、压缩器、绝对位置、padding 和 commit。若部署使用不同位置依赖，必须禁用。即使少算一半行，几百个位置时唯一专家并集已接近饱和，因此预期收益没有按行数成正比。

`python -B prototypes/tail_check.py` 在深度 20、窗 128 的标量见证网络中构造原始窗最远边及全历史可寻址项，7 种长度、4 种策略共 28 项。128K 下矩形和收缩方案末位及各层最后 134 个 raw 位置完全相同。少一行时末位仍相同，某个 raw 槽差约 0.00975，能揭穿只看最后一个答案的验收。140 重放使末位出现约 0.01348 的差。该值只用于展示存在反例，不能外推真实模型质量。`agents/wave-04/yoco/yoco_logic.py` 有另一套 7 项独立逻辑验证。真实 1214 的量化批核、并列 top-k、掩码、logits、首分叉和回滚仍未验。

## 3. 和旧项目的结合点

- 把 Qwen4 的同层暂存管理改为按模型、量化、输入 token 前缀、序列分支、KV owner、位置、缓存精度和严格/近似模式寻址。每个 128 对齐页 pin 到最后一个读者释放。任一模板差异、适配器、工具事件、重排、回滚或设备切换使受影响后缀失效。原 Enc/Dec 状态要独立标记。生产 `L−134` 命中上限、缺 SWA 回退一块、压缩页不重写是服务器策略，不能当成本地已有功能。
- 将 512 的 attention 小块放进 8192 的专家复用组。前半部分专家权重每组扫描，后半 2560 的一次收尾只在整个请求的最后执行，不能每个 512 都重放 2560。每个前半组结束就生成共享主历史和索引，按完整序列位置向紧凑尾部环写入最后一段边界状态。由此避免保留从第 0 行开始的全部 HC 边界（128K×4×5120×4 = 10 GiB）。2560 行的 4 路 FP32 加每行 4 路 mix 约 200 MiB。这个环可在 RAM，另计往返。原型没有生产级 allocator。
- 生产侧按全局负载选择验证总行数、再按置信度给请求分配。笔记本单流另需估计候选激活的冷专家并集及实际草稿开销。用 `(新增期望输出)/(新增验证时间)` 与普通速率比较，并检查交互最长延迟。先用精确前缀查找的确定草稿和目标复核，未实现事务式 KV 回滚则关。公开环境变量 `DEEPINFER_ENABLE_MTP_VARLEN` 和 `DEEPINFER_USE_NEXTN_DECODE` 是两个开关。动态长度、固定随机种子和 batch invariant 不能任意组合并同时承诺逐字相等。合成六行验证中，一种联合分配让总吞吐提高 47.7%，第一流却下降 26.7%。所以单流实验只报告每个请求最终提交的 token 与实际秒数。
- `DeepSelect` 的价值在于按实际可见位置做稳定的分块筛选。对 layer 20 仍保持全域；其后 24/28/32/36 的候选限制若后端只在全扫后做 mask，则没有节省全部评分。要把候选块直接交给 gather 内核，仍须处理新可见块、相同分数、top-k 顺序和尾块边界。先做依赖裁剪，因为它还会削弱优化候选 gather 的边际收益。

## 4. 可核验的移植顺序

先采集原始同一量化的 off 路径。然后只拆分第 20 层 full 写和 Q 读但暂时保留所有 Q，确认没有漏写。再加 2560 尾段，做跨 chunk 与末位逆向闭包对照，比较所有未来能读的状态。第三步加分组和双基址，第四步加 pinned 环与按热度晋升，最后独立试近似重放、候选直接 gather 和动态验证。若任一依赖不成立就保留已有正确路径，每次只变一个变量；正式比较再做多变量交叉。最小拒绝条件为多流、未支持的视觉/embedding、全 prompt logits、未知共享结构、未对齐的压缩余组、无可靠回滚、图分配失败或需要跨前缀复用近似状态。
