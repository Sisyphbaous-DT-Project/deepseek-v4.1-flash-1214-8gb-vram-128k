# Wave 07｜Strata 自适应专家缓存与动态内存：源码状态机及同轨迹对照

## 1. 版本与证据

- **S77**：[Sisyphbaous-DT-Project/Strata 固定提交 `3f72fa282604d2405e00a73c928c5076bc0c0df0`](https://github.com/Sisyphbaous-DT-Project/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0)，tree `f54332af74f98ee1dd91d3c7f83d34c561a30430`，[engine 0.1.77](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/CMakeLists.txt#L12-L37)。该提交的 GitHub 关联作者是 Niko1221，提交只改发布清单测试。缓存逻辑属于这个快照，不能把 fork 所有者或配方作者等同于算法作者。
- **S73**：[配方声明的公开基座 `saatvik-viniak/Strata@18d4670a1a0bd08a683dfff98c446feaa86dc739`](https://github.com/saatvik-viniak/Strata/tree/18d4670a1a0bd08a683dfff98c446feaa86dc739)，[engine 0.1.73](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/CMakeLists.txt#L12-L37)。两快照的关键直晋函数在 `expert_source.cpp` 对应段落的行号和判定相同；S73 的周期候选过滤、RAM_ADAPT/2、KV grow 也已存在（对应锚见 §7）。不能仅凭历史日志的 `engine 0.1.73` 恢复每场补丁后源码哈希。
- **Q 日志与配方**：`references/qwen4` 本地 HEAD `188a91033d5aaee3b13879f412c2ca41c4e1a707`，固定基座见 README 的构建行（本地记录 `../../../references/qwen4/README.md`）。[wave-03 补丁核对](../../wave-03/qwen-patch/Qwen4补丁迁移评估.md)用于区分本地适配与引擎本身；[wave-03 日志复算](../../wave-03/qwen-logs/附录-Qwen日志复算.md)用于核对旧快照与统计分母。只读取公开源码、配置和既有日志；独立执行的是本目录的纯数学复算。范围是专家热度、驻留与内存容量。

| 档位 | 已确认 | 证据边界 |
|---|---|---|
| 512K K8V4 全池 | 配方 1100 槽、KV 保留 20480、显存预留 512 MiB、`--ram-keep-gib 2`；日志全池 16.25 GiB，整池锁页/注册失败，但 25 片共 10 GiB 注册成功；1100 个 profile 初始槽，覆盖 10.7422%；`FETCH=2`、门槛 1.00/0.50、延后同步分支，重叠分支关闭。 | `profiles/run-q4-sc117-512k-vision.json:14–38,45–57`（本地记录 `../../../references/qwen4/profiles/run-q4-sc117-512k-vision.json`） 未显式设置 `FETCH`、周期、衰减或 `RAM_ADAPT`。`STRATA_RESIDENT_PIN=0` 控制补集，不取消全池注册。`engine-512k-6tiers.log:9–20,27–36,49–56`（本地记录 `../../../references/qwen4/results/q4-512k-full-arena/engine-512k-6tiers.log`） 的 `PROFILE … no eviction` 是启动填充策略，后面的自适应日志才是在线配置。记录没有逐层锁页和换槽轨迹。 |
| 512K INT8 历史补集 | 配方 1000 槽、10.5 GiB RAM、`12/64/.90`（本地记录 `../../../references/qwen4/profiles/run-q4-512k-int8.json`）；正预算选择文件源和补集。成功的补集使启动 gate 拒绝直晋，周期换槽仍可开；若补集构建失败，`complement_ready` 这一拒绝条件消失，其他 gate 仍须满足。 | `q4-int8-fit-reference.log:43–53`（本地记录 `../../../references/qwen4/results/q4-512k/q4-int8-fit-reference.log`） 有 10.50 GiB 中 8.50 GiB 锁页的例子；另一个 `static-reference` 臂 `:44–64`（本地记录 `../../../references/qwen4/results/q4-512k/q4-int8-decode-cpu-static-reference.log`） 是 10.50 GiB pageable、直晋关闭原因为整个 adaptive tier off。不同试验名不可合并。省略预算与显式 `--resident-budget-gib 0` 也不同，后者选择文件/SSD 分支。 |
| 128K K8V4 弹性 | 独立配方 `auto` 槽、`--kv-grow`、384 MiB reserve（本地记录 `../../../references/qwen4/profiles/run-q4-sc117-128k-turbo.json`），无正值 `--kv-resident` 或补集预算。日志 `:24–42`（本地记录 `../../../references/qwen4/results/q4-512k-full-arena/engine-128k-turbo.log`） 定容初算 1643 槽，实测空闲 598 MiB 低于 806 MiB 目标后收至 1475 槽；弹性 KV 初始 16384 cells，`top=1068`。 | 启动行证明弹性池和借槽已受理，不能由此恢复逐窗实际让槽量。512K 预留 20480 的 streaming 主档则不具备 `--kv-grow` 入口条件。`--vram-elastic` 是单独的显式请求接口。 |

原配置去掉 `12/64/.90` 会恢复默认曲线；去掉正 RAM 预算解除全池入口障碍。源码没有“写了 `--adapt-every` 就禁直晋”的判定；`--adapt-every 0` 或 `--adapt-swaps 0` 才会使整个在线计数未分配。日志的 `GPU hit` 与另计 PCIe 有分母差异，合成对照统一用所有请求字节作分母。主档历史速度差异来自组合配置，不能分解成单独的晋升收益。

## 2. 设备热槽状态机

### 2.1 状态、时钟、初始化

对键 `i=(l,e)`，状态包括 `U_i`（单精度热度）、`R_i`（主机表的 slot 或 `−1`）、`D_i`（设备表）、`G_s`（slot 的物理内容）、`pin_i`（源数据能否直接读取）、`lock_i`（profile 防驱逐位）、`F_l`（本轮该层有没有实际直取）、`I_i`（飞行标记）、`P`（待提交的换槽及完成事件、年龄）、窗口计数 `w`。`pin_i` 与 `lock_i` 不是一回事。启动热谱按排位填槽，在线 `U=0`。只有 `every>0 ∧ swaps>0 ∧ 非全设备驻留 ∧ slots>0` 才为该服务路径分配计数。常态 `4/96/.70`；`0.15≤slots/(L·E)≤0.65` 且用 mid 规则时，把未在 CLI 单独给出的字段改成 `2/192/.92`。该范围是槽比例，不是字节或经验命中率；`#4870` 在 0.1.66 引入，0.2.21 起 HIP 默认关，CUDA 默认开，`STRATA_ADAPT_MID` 的精确 `"0"/"1"` 覆盖。`STRATA_TINY_CACHE=1` 的 serve 分支只在覆盖 `<15%` 时调用阻尼：无显式 swaps 时，覆盖 `<12.5%` 裁到 16，其他落在该分支的正覆盖裁到 32；helper 自身的第二阈是 `<25%`，不能用它覆盖调用方阈值。固定 profile 头须同时是 resident：默认 pin 份额 0.25 指 `<25%` 且已启用 tiny；显式 `CACHE_PIN_FRAC` 独立生效，裁在 `[0,.75]`，向下取整。`--adapt-decay` 有限且在 `[0,1]` 才接受，非法回 `.70` 且仍视为显式。`--adapt-min-gain` 直接转浮点，缺省 `1.5`。

设 `X_{w,l}` 是实际交给 multi-dispatch 的一层窗口中的有效路由 ID **多重集**。在查找直晋前 `U_{le}←fl32(U_{le}+1)` 对每一出现执行一次；同一专家出现多次全部计数，不乘 gate 权重，不事后按最终产生的 token 数倒扣。因而 `w` 是窗口，`U` 的增量是该回调看见的路由项，多行窗口和只按请求计数不等价。源代码的纯单行直达回调不是 native IQ pack 的入口；也不能从日志推定所有层每窗都回调。若满足启动阶段的 `STRATA_SPEC_ADAPT_EVERY/WARM` 条件，前缀窗口替换 `every`（显式 `--adapt-every` 优先）；历史主档的子过程计数和完整进程环境无法从日志恢复。

### 2.2 周期排名、发起、发布

服务单流阻塞路径在当前窗口路由已计数、窗口状态最终提交前，若 `(w+1) mod every(w)=0`、`P=∅` 且无异步 job：快照 `Q←U`，先把活的 `U←fl32(δU)`，按 **未衰减的 `Q`** 择对。即相邻被触发的周期有 `Q_j=δ Q_{j-1}+X_j`（逐次浮点取整；`X_j` 汇集两个触发间的计数）；未触发、如前轮仍在途，则这轮不衰减。无可换候选的触发仍衰减。`δ` 的半衰期以触发轮为 `ln(.5)/ln δ`，无跳轮时 `4/.70≈7.77` 窗、`2/.92≈16.63` 窗、`12/.90≈78.95` 窗。

1. 每层候选 `A_l={e:R<0,Q≥2}`；排除由 peer/helper/remote 持有者。模式 2 另排除 `F_l∧pin_e`（§2.3），读取后清掉该层的 `F_l`。牺牲者 `V_l={e:R≥0,¬lock}`。候选降序，牺牲者升序，逐对在 `Q[a]≥fl32(Q[b]+min_gain)` 时接受，到第一次不满足即止。周期路径不排除本窗刚路由、但已经服务完成的牺牲者。
2. 全层接受对按 `fl32(Q[a]−Q[b])` 降序，取前 `swaps`；无稳定 tie-key，等热和等差的顺序不由可移植源码保证。单层位额固定；一个层从未有 slot 时，即使其 `Q` 最大也没有牺牲者。
3. 排队拷入原 slot，同层尺寸不变。若有 RAM 补集且 `a∈H,b∉H`，须保存旧 slot 的 `b`，落地再交换补集位置；全池路径无需 RAM 换位。旧专家先从主机表撤销，槽由事务占住，新专家到 completion 后纳入；不重叠的主档路径在下一窗起点先按 `NOWAIT` 查询，否则把年龄累到 `lag` 才等待提交。默认 `lag=1`；两边 sm_89 默认表注入 `lag=2`（配置覆盖仍有效）。排队到 age=2 的中间窗中 `R[a]=R[b]=−1`；`EVICT_SYNC`／已启用直晋时 dirty 表可在下次开窗前上载。直晋的 `in_flight` 排除条件也在这段防止同一新键提前发布。资源或拷贝失败返回错误；不要将失败当命中。
4. 可选重叠：相同的换入对按层发，在窗口前可提前翻表、但该层必须等事件才能读新内容；补集软提交不能完成则回阻塞。`LAG!=1`/`NOWAIT` 会挡这条路。显式 `--adapt-async` 使用不同的 `Idle→Pick/CopyBack→SwapIn→RamFence→Commit→Idle`：每 `every` 窗且 idle 快照/衰减，比较式仍是 `2` 与 `min_gain`，候选只见 `helper_holds` 排除、牺牲者未检查上述 profile 锁位；拷前校验表的 slot 未变，按实际落地批次翻表，最后换 RAM 位置。全池 `a_cap=swaps`，补集 `min(swaps,192)` 且交换缓冲容量至少 `2a_cap`。自选异步需单卡 CUDA 服务、全池且排除 `FETCH>0` 等竞争模式；64 个有效窗热身，64 窗测 `Σwait/Σtime`，至少 5% 才切；忽略 4 个试用窗、再测 64 窗，`0.98×(trial_ms/trial_tokens)≤blocking_ms/blocking_tokens` 才保留。日志主档保留直晋，不能把异步试用计作其升级。

### 2.3 直晋：先确定这次取哪些，再决定取来的是否留下

`FETCH=0` 关闭；`1` 是直晋加周期；`2` 加一个**按层抑制**、并不关闭所有周期拷贝。启动除了必须有 `U`、GPU plan、正 share、适用 PCIe 模式之外，还拒绝 `complement_ready`、缺表/零槽、层切分/peer/helper、显式异步、窗口 pipeline、batch、重叠等组合。到某层仍需运行时 `plan.pcie_mode==2 ∧ dst2 ≠ nullptr ∧ src.pcie_layer(l) ∧ pcie_num>0`、无 peer/helper/交换通道冲突、计划尺寸合规。默认卡规则：已知显存的 12.x 不超过 16 GiB，8.6/8.9 不超过 **13 GiB** 可获自动 `FETCH=2`（受该架构默认开关影响）。8.9 的 banner 泛称 16 GiB，不是该卡实际判断式。

先求去重 miss 数 `M`，通常 `p8=clamp(round(256 f),0,256)`、`m=floor(M p8/256)`；可选 `pcie_model.pick` 替换数目，`PCIE_MIN1` 在可用且 `M≥2` 时把零抬到一。路由更新 `U` 后，将**当前确实需要、未驻留、源锁页、未被路由过滤**的键按 `U` 降序取前 `m`，选取等热按首次路由顺序；实际取件再受有效指针、staging capacity 和 64 上限限制。计划对选中集合以原路由顺序排入 fetch；候选再按热度稳定降序。`F_l=1` 的触发是 `fetch_on ∧ fetches>0`，即使一个都没晋升仍会置位。

直晋候选仅从已取件里取 `U[a]≥fetch_min=1` 且 `¬I[a]`。可淘汰 `R[b]≥0 ∧ b∉X_{w,l} ∧ ¬lock[b]`，以 `(U[b],ID[b])` 低者优先；按对要求 `U[a]≥fl32(U[b]+fetch_margin=.5)`，不够即停。阈值环境参数读浮点；两条阈值均含等号。直接把同一笔已要求的数据的第二目的地址指向旧 slot，改主机表并标 dirty，当前层这次仍按 miss/直取分支服务，不能追记为命中。下一窗口上传/完成语义成立后才能按驻留命中。**模式 2 的准确边界**：自上个周期选择起若某层 `F_l=1`，只排除该层所有**源锁页**的周期候选；不要求候选本身是被取过的那个键。源未锁页、该层没取得数据或预算量化到零，则周期仍可拷入符合 `2/1.5` 的候选。故“本次有 PCIe share、因此周期复制全关”与源码不符。

## 3. 动态内存是独立状态层

把总状态扩展为 `(source, A,H,R,D,P,L_v,lo,top,c,VMM,queue)`：`A` 为 RAM 全池，`H` 为补集偏移表，`L_v` 为设备 cache 的字节映射，`c` 为已映射 KV cells；盘/页缓存/全池/补集是不同命中层。预算以物理分配及保留区计；直接换入不改变分配，只有重新选源、扩缩段或 KV 借让才改变容量。`B_A` 含额外一个 blob，必要时以实际 padding/对齐后的容量计。

**启动：**省略正数补集预算时允许全池尝试。正常可用 RAM 判式 `available≥B_A+keep`；硬限判式为 `hard_limit≥B_A+[fallback? max(keep,H_res):keep]`。`H_res` 取显式 `STRATA_RESIDENT_HEADROOM_GIB`，否则取 `max(keep, 4 GiB)`（Windows 自动回退 8 GiB）。全池缺额时，默认最多等 20 秒，并可释放自动锁的文件页后重采；Linux 特例见源码（预留巨页、确实可回收文件缓存、硬限条件），共享映射另行判断。仍不足，允许回退则切文件源；有 profile 且未禁自动补集时预算 `available−H_res`，仅在 **`available>H_res+1 GiB`** 可得正值。禁止自动回退时硬限不够拒绝、单纯 available 不够可告警继续。正 `resident-budget` 显式选补集且默认 4 GiB headroom；令 `room=max(0,min(physical,commit)−headroom)`：请求 `≤room` 原样留，超过才裁到 `max(0,room−256 MiB)`；Windows 锁页另受共享段空间约束。按 profile 扫未被设备持有的键，放得下才取，太大可跳过；注意需要额外备份的槽占去补集预算，失败可退文件源。文件载荷的实际读路径先由 `set_unbuffered` 决定，建好后以实际持有大小重新判断；文件源中的 miss 并不必然是物理盘读。全池锁页失败的分片回退改变 `pin_i`，未取消整个驻留池。

**运行期 RAM 置换（补集才有）：**`STRATA_RAM_ADAPT=n>0`、当前不是首窗、有 `U`、GPU 周期无在途且异步 idle（如有）、单设备、无 peer/helper 优化、无 batch。窗口开始在上轮 GPU pending 处理之后，正值 `n` 本身不改变补集容量。两分支：

- 基本：忽略设备 resident。每层 `U[a]≥2 ∧ a∉H` 对 `U[b]<.5 ∧ b∈H`；最多各取 4 个高/低热者配对，全局按热差排序。能用上一窗 staging 的提升不消耗 `n`，其余只允许 `n` 次文件读尝试（扣额度在调用前，失败也扣）。所以旧注释的“一层一对，每窗最多 n 个晋升”不准确。
- `RAM_ADAPT2`：在同一 gate 下先装已完成、且没有被 GPU 抢占端点的读任务；同层目标槽/索引已变也拒装。Prompt seed 每回调对每个有效路由加 `prompt_w·20·K/n_ids`（默认 `.25`，每次回调归一），每个合格更新窗 `seed←.95seed`；以 `v=U+seed`，候选 `v≥2`，从合格候选中按 **U** 排除至多 `skip_top=2`（阈值同分时取扫描先遇到的键）。先取最高 `2P` 个候选、最低 `P` 个补集受害者（`P=2` 默认），随后给页缓存里完整软命中的候选乘 `cached_w=.15`，冷读权重 `1`，已排队候选分数 `−1`；牺牲者热值不乘缓存权重。重排后跳过已排队的牺牲者，`score[a]>0 ∧ score[a]−v[b]≥1` 才配，以 `2²⁰(score[a]−v[b])/blob_B(l)` 全局排序；每窗至多 `n` 个**成功提交**。队列默认 64 个，每层任一端点冲突则拒；成功落地在窗边界执行补集等字节换位，过时的读已耗流量仍可丢弃。全池不满足补集 gate；只设 `RAM_ADAPT2=1` 不设 `n` 不会读入晋升。历史主档日志未给补集晋升运行证据。

**设备容量三条路径：**

1. `--expert-cache auto` 是启动定容。通用 helper 用 `floor((free−priced−256 MiB)/slot_B)`，仅当仍达到启动最少槽且正数才留 256 MiB 的后续分配，否则用去掉该项的正部；另有按 profile 可变 stride 的预算路径，剩余字节按选中 slot 真实步幅扣。显式 1100 以固定档解释；512 MiB reserve 是规划余量而非运行时硬保证。覆盖曲线用初始化表和槽数决策；不会因一次换槽重新调周期。
2. `--kv-grow`：初始 gate 为请求允许、单设备、`kv_resident≤0`、有 profile、非 RAM 补集、非零槽、无屏蔽分支、VMM 可用，同时排斥 `--vram-elastic`。弹性集初始默认 `16384` cells；`target=min(context,ceil(c_need/step)step)`，`step=8192` 默认。KV 可以运行于 `grow-from-fresh-only`，只有专家区为 VMM、双侧驻留表和可访问的源都存在且 `top>128`（默认 floor）才可借。扩容先排空在途；向下移 `lo` 找映射完整落在 `[offset(lo),offset(top))` 的 VMM 粒度块，每次最多让到 floor。对让槽的专家按 `h=fl32(2²⁰U−profile_rank)`，若比可保留区最冷者严格更热且其 slot 足够、复制成功，则搬入并撤销低热者，否则撤销原让槽专家；字节完成后才解除映射和上传表。先用完整归还块，不足申请新显存，失败可让停车区再试。缩回 `T=max(step,ceil(max(need,hold)/step)step)`，只有 `c≥T+2step ∧ lo<top` 且 `from_cache` 才缩；退回的整体块映回，按 profile 找未驻留且能放得下的键，落地后重新发布。`STRATA_KV_GROW_FLOOR` 的覆盖读于 `from_cache` 初始资格判断之后；在这之前的启动判定仍见 128。`HOLD=1` 才把停放会话的需求列入 `hold`。
3. `--vram-elastic` 是服务命令触发的分段重映射，不自主循环。先等提交并排空换入；单卡或每卡独立计算，目标空闲 `r`（字节）。短缺时从尾端收至请求量 `max(floor_B,mapped_B−(r−free))`，floor 默认 128 槽加最小必要缓冲；记录超出新槽范围的旧 `(键,slot)`，使其失效。否则若未全映射，映射请求量 `mapped_B+free−r`；仍未回来的槽继续排队，映回的槽优先补回原键，原键已在别的槽则取**同层最热的非驻留键**（并列扫描先到），齐备才发布。默认段 512 MiB，最低 64 MiB；无法达到目标时允许带实际剩余值的部分成功。主档没有此命令的运行证据。

容量守恒可写为：`Σ mapped expert bytes + mapped KV bytes + other committed + separately reserved staging ≤ B`，不计两个逻辑地址重复映射的同一物理块两次；一笔待换期间新旧键不是两个可命中槽。借让的块数 `max(0, floor(offset(top)/G)−ceil(offset(lo)/G))` 只是可整体覆盖块上界，还需每块可解除映射。RAM 补集仅同层替换保持大小，但队列和 staging 的 **额外**峰值需单独计费；这也是合成常驻预算与实际总内存的分界。

## 4. 严格同轨迹、同字节上限的合成对照

**工作负载**：精确复用 [wave-05 的生成器、尺寸和纯数学缓存类](../../wave-05/cache/sim.py#L21-L73)，40 层×384 专家、每次各 6 个不同键，层尺寸为 6,912,000 / 7,649,280 / 9,123,840 B，窗口 96 热身+224 计分，种子 41/173/389；线路为 IID、稳定 Zipf、单漂移、4 窗翻转、Markov `.60` 回访共五类。每行保存同一输入的 SHA-256；旧层路由顺序保留，所有策略在当层揭晓时先以快照判缺失。每窗全冷需求 `1,800,437,760 B`。在 2/8/16 GiB 内统一保留 `54,743,040 B` 层暂存；另做 8→2→8 GiB，在评估窗索引 `[80,152)` 压减（0 起点），重新增长发生在 152。总上限是当前事件预算，不把缓存前后容量拼在一起计；未独立模拟整池 RAM、物理盘、映射开销和其它设备内存。

- **旧策略投影**：`periodic`（仅周期）、`fetch1`、`fetch2`，默认 share `51/256 ≈ 0.20`；8 GiB 加 `fetch2_hi` 的 `95/256 ≈ 0.37`。三种 seed 各自用同一个与路由独立的随机初始 profile，各层轮流给物理槽，按真实层尺寸从预算扣，再将同一组启动缓存给所有政策；锁页键对各层独立固定取 5/8，**不是**从历史日志恢复的 pin 分布。`lag=2`，周期启用门槛和单精度次序按源码，模拟对不确定排序以 ID 升序决胜。一路请求只揭晓一层、一个窗只含一个 token；源未锁页仍可能走周期；无需实现引擎，异步、额外设备、热启动进程环境均未进入数值对照。动态缩小时各层槽按公共 profile 前缀比例裁，旧策略按 `U` 最低逐出，扩张时按 profile 补入并**实扣搬运**；这是统一字节压力下对旧策略容量控制的投影，源码中的 VMM 粒度、备用 chunk 和 D2D 换位另由 §3 界定。
- **对照与新方案**：`lru` 和 `switch_b` 是 wave-05 的按字节 LRU、双窗见证准入。`witness` 在同一缓存上多一个**有证据才切换的回访分支**：每层以上窗的 top6 作为候选集合，对集合内每键预测 `r_l`，集合外每键预测 `6(1−r_l)/(384−6)`，总概率质量严格 6。每次用更新前预测在揭晓后算 Brier，跨层均值差 `d=.75d+.25 mean_l(L_switch−L_return)`；回访率用本次交集 `r_l←.75r_l+.25 |S_t∩S_{t−1}|/6`。至少 16 步后 `d>.12` 下窗切 LRU，`d≤.03` 下窗回双窗。双窗状态始终推进，转换不重置驻留；选 LRU 时交替使用同一有序表，换回可沿用最近访问次序解决并列。缩容时按当前分支逐出（频率密度或最近性），恢复容量按需填充。它将 wave-05 已发现的一步回访优势转成**驻留规则**，没有运行提前预取。
- **计量**：`D=Σ miss_B` 是旧槽未能服务的需求，所有由这一需求引起的读取包括直取已在 `D` 中；独立周期换入和扩容重填记 `X`，统一比较 `D+X`。初始化放置等量、单列 `start_B`；96 窗热身不计分。LRU/双窗准入被抽象为复用已经为当层到达的数据，因此 `X=0`；真实系统若必须另拷一份，应给这些策略同样加费。`mean_ticks/p95_ticks` 沿用 wave-05 的串行层权，仅统计需求路径；没有给 `X` 假设并发或延迟，因此比较端到端时延应另建模型。

## 5. 结果

三种子等权。**8 GiB 固定档，字节命中率 %**：

| 轨迹 | 周期 | 直晋 1 | 直晋 2 | 直晋 2，较高 share | LRU | wave-05 双窗 | 新见证 |
|---|---:|---:|---:|---:|---:|---:|---:|
| IID | 7.41 | 7.44 | 7.47 | 7.35 | 6.10 | 7.31 | 6.10 |
| 稳定 | 59.65 | 59.65 | 59.62 | 57.38 | 49.23 | 59.84 | 59.84 |
| 漂移 | 53.16 | 53.91 | 53.60 | 54.46 | 48.73 | 56.13 | 56.73 |
| Markov | 25.71 | 27.19 | 26.99 | 40.49 | 66.35 | 51.20 | 66.35 |
| 四窗翻转 | 50.04 | 49.84 | 49.83 | 46.51 | 31.07 | 50.15 | 50.15 |

**8→2→8 GiB，同样路由的 `D+X`（每个完整评估段 GiB）**：

| 轨迹 | 周期 | 直晋 2 | 直晋 2，较高 share | LRU | wave-05 双窗 | 新见证 |
|---|---:|---:|---:|---:|---:|---:|
| IID | 371.21 | 363.70 | 363.91 | 358.35 | 355.23 | 358.35 |
| 稳定 | 200.89 | 200.16 | 197.06 | 224.04 | 176.96 | 176.96 |
| 漂移 | 211.08 | 208.92 | 203.53 | 224.41 | 185.22 | 184.74 |
| Markov | 339.64 | 327.49 | 272.31 | 133.33 | 215.76 | 133.33 |
| 四窗翻转 | 241.34 | 240.26 | 239.26 | 276.04 | 214.42 | 214.42 |

- **直晋的因果收益依赖路由。** 固定 8 GiB 稳定轨迹，高 share 从 `113.33` 次已取件变成 `4,427` 次，额外拷由 4.90 降到 3.40 GiB，但 `D+X` 从 **156.56 增至 163.50 GiB**；热度较低的当窗请求能以较小差值逐出旧热点。Markov 的较高 share 把 `D+X` 从 **311.82 降到 243.86 GiB**，仍高于 LRU 的 **126.38 GiB**。同一 8 GiB 稳定档 `FETCH=2` 仍有 **701 次**独立周期拷（`FETCH=1` 为 720），和源码的部分抑制相符。上述数值是同轨迹合成，不能用来归因历史速度。
- **漂移与回访要分开。** 固定 8 GiB 的漂移首 16 窗：旧周期 **21.21%**、直晋 2 **24.32%**、较高 share **31.84%**、双窗 **30.64%**、新见证 **37.20%**、LRU **42.72%**。新分支平均只在 8/224 窗启用，收敛后回到双窗；Markov 启用 224/224，达到 LRU，在 2/8/16 GiB 均成立；Stable、Flicker 这三档均留双窗。容量压力下 stable 恢复首 16 窗的命中是直晋 2 **46.39%**、高 share **47.95%**、双窗/新见证 **51.85%**。
- **新方案自身的反例。** IID 中平滑回访模板比噪声较大的频数模型更易赢 Brier，但这不证明存在可利用回访信号，于是 224/224 窗切 LRU；固定 8 GiB 相比双窗丢 **1.21 个百分点**（7.31→6.10%），动态多读 **3.12 GiB**。因此适合与 `switch_b` 和 LRU 并列；若改进，另测 `r−6/384` 的显著正余量或把均匀预测列为零假设，再决定是否启用回访分支。这轮未把修正计入成绩。
- **与 wave-05 的严格校准。** 空启动、8 GiB、同种子下 `lru` 与 `switch_b` 的 30 个场景/种子组合，`hit_byte_pct` 和 `stall_ticks` 均匹配原 `cache.csv`；主表中的 `start_B` 副本让各臂起始驻留相同，与旧表的空启动口径不同。wave-05 表 §7 还显示加权停顿与字节目标可反向，故没有用其 `switch_t` 的合成 ticks 替代本报告字节目标。IID 期望上界仍是 `C/115,228,016,640`（8 GiB 档 7.4072%）；单样本可略超，额外搬运不会提高这个无预测信息上界。

## 6. 可复算反例与迁移结论

1. **门槛和时序**：一槽初始 `A`，持续只来 `B`，`U_A=0`；`every=4,lag=2`，第 4 窗末驱逐 A 并复制，B 在第 6 窗前才登记，前七窗命中 2 次，LRU 首窗装入后命中 6 次。对于 `U_B=2,U_A=.5` 恰能定时换；`U_A=.50001` 则拒；当前窗同时路由 B 和 A 时直晋不可赶走 A。即使热差达标，某层零槽也不能向其他层借，形成层间容量固定的结构性反例。
2. **份额量化**：在 `p8=51` 时 5 个缺失给 `floor(255/256)=0`，6 个才给 1；即使唯一急热候选锁页且达标也可能完全没有直晋。由样本从 0.20 提至 0.37 的变化不能用线性插值预测。
3. **相同名义释放字节不一定能映射**：粒度 8 B 时 `[6,14)` 有 8 B 但全块 0；`[7,17)` 只有 `[8,16)` 一整块。冷热点搬位之外还须账计可解除映射块。RAM 回退 `available=headroom+1 GiB` 返回零预算，超出 1 B 才返回 `1 GiB+1 B`，不能假定线性平滑。
4. **信息限制**：每窗在不相交的两个 top6 热集间以独立公平币选择，只能留六个且无侧信息，`E hits≤3`。若某算法对这类轨迹宣称立即适应到全命中，检查有无读取未来、把当次取件记成已命中、或把两组数据放到了未计费 staging。`sim.py --self-test` 检查上述边界中的可执行数学断言。

**带走什么**：优先复用三项可独立核验的机制：一是准入时只比较已揭晓热度、当前活跃受害者不能直晋驱逐；二是换槽、可见表、动态调容量之间有完成事件和字节账；三是常态的双窗准入与回访型 LRU 保留独立基线。依照 wave-03 已核实的 1214 路由空间，光路由专家就约 107.31 GiB，Qwen 的 16.25 GiB 全池本身不具备直接缩放前提；切换到部分补集后，应该使用不同的准入、读取和停用条件。建议把“预算压力下可回退”和“旧启发式的效益”作为两个独立指标。

## 7. 源码定位与复算入口

以下均为精确提交，行号可直接定位；表中的 S73 与 S77 是 §1 所列两棵源码树。

| 项 | 主要位置 |
|---|---|
| 计数、实际取件、候选/受害者、写表 | [S77 `expert_source.cpp:5343–5347`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/expert_source.cpp#L5343-L5347)、[`:5542–5546`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/expert_source.cpp#L5542-L5546)、[`:5615–5751`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/expert_source.cpp#L5615-L5751)；[S73 同段](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/core/expert_source.cpp#L5542-L5751)。 |
| 启动 gate/coverage/卡默认 | [S77 `generate.cpp:15903–16055`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L15903-L16055)；[S73 `:15115–15261`](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L15115-L15261)；`engine/src/core/nv_defaults.cpp:30–35,99–127`、`engine/include/strata/core/{nv_defaults,adapt_coverage_rules,low_vram_rules}.hpp`；`adapt_decay.hpp:11–20`。 |
| 阻塞、延期发布、异步状态 | [S77 `generate.cpp:16168–16224`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L16168-L16224)、[`:16304–16439`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L16304-L16439)、`:16539–16634,16755–16895,24399–24422,24669–24676`；S73 周期 `:15513–15551`、触发 `:23232–23236`；`adapt_async_default.hpp:19–107`、`adaptive_range.hpp:18–44`。 |
| RAM 判限、预算裁剪、锁页和回退 | S77 `engine/include/strata/core/ple_residency.hpp:58–74,142–192`；`expert_source.cpp:129–139,4070–4203,4244–4271,6611–6745,7092–7110`；`generate.cpp:4470–4523,9414–9428,9613–9682,13025–13065`。 |
| RAM 置换 | [S77 `generate.cpp:24423–24544`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L24423-L24544)，参数 `:13160–13176`，seed `:17031–17043`；`expert_source.cpp:5028–5165,5180–5189`；[S73 `generate.cpp:23008` 起](https://github.com/saatvik-viniak/Strata/blob/18d4670a1a0bd08a683dfff98c446feaa86dc739/engine/src/program/generate.cpp#L23008-L23135)。 |
| 启动定容、显存弹性 | S77 `engine/include/strata/core/auto_cache.hpp:22–44`、`kv_grow_rules.hpp:26–37`；[S77 `generate.cpp:12355–12565`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L12355-L12565)，入口 `:8371–8388`；S73 `:7873–7881,11700–11895`；分段 `generate.cpp:17650–17730,19825`、`expert_cache.cpp:415–579`、[S77 `docs/VRAM_ELASTIC.md:8–62`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/VRAM_ELASTIC.md#L8-L62)。 |

在 `agents/wave-07/legacy-cache/` 执行：

```sh
python -B sim.py --self-test
python -B sim.py --check
```

- [`sim.py`](sim.py)：标准库，可读现有 wave-05 数学生成器与聚合表，运行边界断言/对照；`--write` 仅重新生成本目录结果。`--check` 从输入重新计算并逐字节比较。
- [`results.json`](results.json)：420 条逐种子结果（390 条公共初始 profile、30 条 wave-05 空启动校准），含路由哈希、字节、时钟及快路事件计数；有容量边界和合成反例。
- 运行边界：未访问任何权重或模型资产、未启动引擎、未运行硬件/推理实验、未开发运行时或委派。待补证据是历史补丁二进制的精确 build-id、逐层 pin 与实际路由槽轨迹；现有证据足以区分启用、未生效和数值未观测三类情况。
