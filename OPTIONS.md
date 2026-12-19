# DS1214 v28

[首页](README.md) · [构建与复现](BUILD.md) · [技术报告](实现与实机验证.md)

## 启动选项

每次只启动一个服务。普通对话选 `--task chat`，编程或计算选 `--task code`、`--task math`，重复原文选 `--task copy`。按任务的默认策略可用 `--decode plain|fixed|history|measured|cost_dp` 覆盖。固定或动态 DSpark 需要额外的 MRE 文件。复制默认上限为 31，`--history-width 41` 为扩展选项。加 `--slot-dir "$DS1214_LAB/slots"` 可启用本机槽位保存与恢复。详细参数以 `python3 -B serve-1214.py --help` 为准。

|可选配置|作用与适用条件|
|---|---|
|`--prefetch-depth 4`、`--prefetch-readers 2`|设置解码预读深度与读取线程数，默认 8 和 3。深度 0 关闭预读|
|`--prefetch-single 3`、`--prefetch-local`|限制单行的候选数，按层内历史修正预测|
|`--prefetch-calibrate --prefetch-budget-mb 320`|校准预测。每次遍历的需求读和预读总量超过按层分配的目标时，减少低收益预读。目标以十进制 MB 计，允许按需读超出|
|`--adapt-readers`|根据已观测读耗时和空闲窗口调整后台读取并发，紧急需求仍优先|
|`--prefill-hint-k 12`|放宽预填候选数，目标层仍按原 Top-6 决定实际计算|
|`--hint-consensus`|对多行草稿验证的下一层候选做排名融合|
|`--online-plan`|单槽文本预填在预算内选 2048、4096、8192 三档，考虑已测耗时、剩余长度与换档成本|
|`--pair-refit`|共享计算图内存不足时，重新评估按微批边界缩小后的图|
|`--draft-reset-cost`|在 measured、cost_dp 中每次重新估计硬件耗时。默认沿用同槽计时，每轮清空接受计数|
|`--engram-window`、`--cache-wait-cost`、`--last-cold`|分别启用空闲窗口预读、等待成本准入与淘汰、末个冷专家提前计算|
|`--group-limit 256 --group-wait-cost`、`--retain`|分别控制分组与跨阶段留存。低上限会增加专家读取次数|
|`--cpu-roles`、`--iq1s-multi`|分别启用物理核分工和多列低比特计算|

默认保留已验证的基本路径，上述实验项按需选用。启动器会过滤外部 `INFERSSD_*` 与 `LLAMA_SPEC_*`，实际命令、选项和设置在 `$DS1214_LAB/service-runs/local-*/`。使用 `--telemetry` 可保留逐层轨迹。
