# 核级异构分工与低比特融合：旧 Strata 策略的可迁移边界

## 1. 结论与证据等级

**末个冷专家先交付 gate/up，再交付 down，有利于隐藏末尾的 CPU 工作；把 down 转交 GPU 则可能吃掉这个窗口。** 在同一合成输入（1214 `u` 第 0 层、6 路由中 3 冷、SSD 2.85 GB/s、CPU 模型折扣 0.79）中，两段交付留在 CPU 省 **343.54 µs/层**。将末个 down 转交 GPU，相对整包 CPU 在 PCIe 无额外排队时省 **314.93 µs**，排队 400 µs 时反而慢 **61.07 µs**；零点为 **338.93 µs**。即使 PCIe 无排队，这一档组合也比两段全 CPU 慢 **28.61 µs**。这把“比旧基线快”和“值得再做一次跨设备切分”区分开了。

证据分三层：**固定提交源码**用于确认分派和依赖；**本地补丁与旧日志**用于确认历史配置、成功与失败；**本目录合成数学**用于比较同条件的反事实。公开 [Strata 提交 `3f72fa282…`](https://github.com/Sisyphbaous-DT-Project/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0) 本身只改安装器测试，本文核对的是该提交的源码树。`Q:` = `references/qwen4/`，`S:` = 上述提交。只读源码、日志和形状/速率元数据；本轮只执行标量复算，无权重下载、硬件测试或推理。

## 2. 源码如何映射成分工模型

| 源码与旧补丁 | 抽象和适用边界 |
|---|---|
| **提交线程、备料、专家算池。** [S:prefill.cpp:1203–1325](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L1203-L1325)：`Stager` 默认 16 个宿主槽，按代认领，等待该槽最后一次 DMA 完成，再 `memcpy` 或 `copy_blobs`，最后发布 ready；锁页分配失败可用 pageable。固定提交这里仍走 `STRATA_AUX_STAGER` / 通用辅助线程亲和。`Q:patches/qwen4-stager-cpus.patch:8–20,33–75` 另加 Linux `STRATA_STAGER_CPUS`，排除提交线程物理核和算池已占的逻辑 CPU，失败保留默认。 | 宿主备料、H2D 和 GPU 有各自服务资源；槽的所有权受事件约束。显存命中跳过备料/上传；宿主已锁页可跳过宿主复制，pageable 不能沿用 pinned 的时间。改亲和同时改变提交等待和备料服务率；`3,7,9,13` 是旧实验的 SMT 兄弟，仍与专家算池共享物理核。固定编号、Linux 拓扑 API 和实际 OS 调度不能直接移到 Windows。 |
| **整专家分工。** [S:prefill.cpp:6429–6514](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L6429-L6514)、[6564–6606](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L6564-L6606)、[8244–8263](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L8244-L8263)：从非显存驻留且有稳定宿主 blob 的候选中按 `(行数, expert_id)` 取少行专家，D2H 激活，CPU 算整专家，结果 H2D 后归并；自动分配估计 `g/(c+g)`，并对比开关 share 的墙时。旧解码日志 本地日志（本地记录 `../../../references/qwen4/results/q4-512k-full-arena/engine-512k-6tiers.log`） 记录 GPU resident/R4、RAM miss CPU、部分 routed miss 经 PCIe；公开 [S:generate.cpp:15964–16054](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/program/generate.cpp#L15964-L16054) 对应 PCIe 校准和入池门控。 | 旧方式在**专家之间**分工；share 的投入产出要算提交等待、传输与归并，还要检查候选稳定性、锁页和余量。后文 GPU-down 是把这套“显存侧吃一部分工作”的原则拓展到**同一个末个冷专家内部**；它是新假设，旧实现按整 blob 派发、组装和传输。Qwen4 q4_lite 为 2048/512、top-8；1214 的 5120/2304、top-6 另算。 |
| **GPU 低位融合。** [S:moe_fused_iq.cu:15–21,130–175](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/moe_fused_iq.cu#L130-L175)：压缩权重在共享内存/寄存器中解码，带尺度的整数 MMA，GU 尾部 SwiGLU 并量化 H，随后 D 读 H。旧 `Q:patches/qwen4-512k-optimization.patch:378–461` 限 2048/512、CUDA、指定 3 个 IQ2/3 配对与开关；`qwen4-iq4-512k.patch:294–419` 用 `H_SUM` 给 `IQ4_XS→Q4_K` 写每 32 码的和。旧 `qwen4-iq2-down-support.patch:4–35` 只是普通 CUDA 下投影格式实例及对照。 | 两段计算、一个量化 H 边界；融合主要减少中间读写、发射或权重解码，**同压缩格式下不省 SSD 权重字节**。固定提交的 [IQ2/3 形式](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/moe_fused_iq.cu#L3652-L3657) 已扩到 `iq_down_format` 的五种下投影，受 `kKqDownGeo`、门格式、每设备 setup/共享内存/占用率、全局开关与默认设备策略约束；[`IQ4_XS→Q4_K`](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/moe_fused_iq.cu#L4262-L4270) 用 `d.kq/d.kqd4` 机制，排除该配对的 t75/256 线程/WS 变体。旧两个 `STRATA_QWEN4_*_PREFILL` 开关不等同于该 SHA 的分派。1214 的 2304 恰好可被 256 整除；仍须有 IQ1_S 专用解码/算术契约，不能据整除条件继承旧核。 |
| **CPU 向量快路。** `Q:patches/qwen4-iq4-512k.patch:443–469` 的 Q4_K down 要 `IQ4_XS→Q4_K`、`ff=512`、`nt≥2`、完整 ISA/算术模式门与参考逐位检查；[S:native_expert.cpp:288–384](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/kernels/cpu/native_expert.cpp#L288-L384)、[856–907](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/kernels/cpu/native_expert.cpp#L856-L907) 已改用 default/direct 分档、按格式校验，Q4_K direct down 条件在 RDNA23 CPU 路径。 | 保留“本构建相同点积语义、适合的多行重用、失败回退”三个条件。AVX2/AVX-512 VNNI 或 CUDA MMA/`dp4a` 各自有特化，线程数、位宽和设备能力不是提速的充分条件。逐位快路门失败意味着回退；本地归档未见 `kq512_ok` 拒绝行，不能把旧速度下降归因为逐位校验失败。 |

固定提交的 [layer-major](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L9624-L9655) 等待旧消费者释放设备槽，备料完成后才上传；[融合组](https://github.com/Sisyphbaous-DT-Project/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp#L9720-L9774) 要等组尾才发射两段产品。用 `ready_group=max(组内各 blob 就绪)` 表示关键依赖，不能用各 expert 的最快就绪时间。本文下节的合成组从各 arm 的相同数据就绪状态开始；候选组若受槽上限阻塞，须把阻塞加进实际 `ready_group`。

### 历史失败、反转及实际运行路径

- **内存路径失败：** `Q:results/q4-512k/q4-int8-baseline-fill-local-strata.log:62,74` 锁页只到 8.92/10.92 GiB，随后的 mapped staging 因 `pinned-memory-exhausted` 退出。`Q:results/q4-512k-full-arena/engine-512k-6tiers.log:19–42,77–80` 的 16.25 GiB 全池整段锁页/注册失败，分片仅成功 10 GiB；预填充 CPU share 因余量门**未武装**，该档 40/40 层 FP16、融合组为 0，备料确实用 `3,7,9,13`。该档不能作为预填充 CPU 分工或融合提速的证据。
- **速度方向反转：** `Q:results/optimization-512k/hybrid-fused-fit-{fp16,fused}-layer-major.jsonl:2` 的 64067→256、2066 槽、同 13.3 GB/s 探针、无专家文件读，IQ2 预填充 **1333.85→1520.46 tok/s (+14.0%)**，解码 **53.01→46.01 (−13.2%)**；输出哈希与验证窗口通过数均变。`Q:results/q4-512k/q4-int8-controlled-{reuse-kv,reuse-kv-fused}.jsonl` 的 Q4 筛选为 **686.4→621.4 / 33.1→24.6 tok/s**，两项融合同时开，且对应 RAM 锁页 8 GiB→0；这是组合配置负例，不能归因给单个核。
- **更多线程与 AVX-512 的反例：** `Q:results/optimization-512k/deployment-choices-more-cpu-workers.log:20` 明记 12 worker 超过 8 物理核；旧复算的 12-worker/默认解码是 **44.55/52.40 tok/s**。`Q:results/q4-512k/q4-int8-decode-cpu.jsonl:1–6` 的 `STRATA_QWEN4_Q4K_CPU_DOWN` 开关组，16K 冷 prefill **522.04→814.70**，首次 decode **38.92→40.95**，两轮前缀命中 decode **48.37/49.87→40.55/44.31**，对应文件读 **3077/3030→3510/3510**；因路由/草稿和读取同时变，只能证明配置整体不稳定提速。旧七核备料 ABBA 的 64K TTFT **46.89→41.52 s**、decode **44.19→43.31 tok/s**；四核是另一批，证据见 [wave-03 复算](../../wave-03/qwen-logs/附录-Qwen日志复算.md#4-cpu-亲和报告的四核和-abba-七核是两组证据)。
- **怎么算旧硬件附录：** [CPU 附录](../../wave-02/cpu/report.zh-CN.md#结果) 的同台 WSL、IQ1_S×Q8_K AVX2 在 4/8/16 线程为 **34.40/29.51/24.96 Gelem/s**（输入可进缓存），同 4 线程 VNNI 为 33.69。[GPU 拷贝附录](../../wave-01/gpu/解读.md#单向有效载荷速率) 的 1 MiB pinned async 是 H2D/D2H **12.868/12.712 GB/s**，4 KiB 墙钟约 8.2–13.6 µs；这些只作模型锚点。[IQ1_S 旧 GPU 附录](../../wave-03/iq-gpu/解读.md#实测结果) 的 M=1 单下投影 H2D+点积中位数 **266.60 µs**、CUDA 事件 **17.28 µs**，用合成压缩块和尺度为 1 的 INT8 输入；旧重叠附录的 **71/72** 次是独立批次，不能给同一冷专家的读→算边减时间。本文不把 Qwen 的 **46 µs/漏专家** 或旧单投影峰值代入 1214 整专家时间。

## 3. 低比特融合：可复用的算术与分组反例

令 $a_i$ 是同一次量化得到的有符号激活码，$x_i=d_xa_i$。对 Q4_K 的 32 元素子组，$w_i=d_w q_i+m_w$，其中 $m_w$ 含负号（由 minimum 量化参数给出）。于是

$$ w^Tx=d_x\left(d_w\sum_i q_ia_i+m_w\sum_i a_i\right). $$

`sum(a)` 可与 H 一起生成，不能凭权重位宽省略。例：$\sum a=20,\sum qa=78,d_x=1/8,d_w=1/4,m_w=-3/16$，正确值 $63/32$，漏 correction 则 $39/16$，差 $-15/32$。对 IQ1_S 的合成 32 元素子组，三值码 $g_i$ 乘局部尺度 $D=d(2s+1)$ 并有偏移 $\epsilon/8$（$\epsilon\in\{-1,1\}$）：

$$ w^Tx=d_xD\left(\sum_i g_ia_i+\frac{\epsilon}{8}\sum_i a_i\right)=\frac{d_xD}{8}\sum_i(8g_i+\epsilon)a_i. $$

第二种形式的权重码在 $[-9,9]$，可用旧 GPU `dp4a` 压缩表思路；前一种可用与激活同源的组和，不等同于直接搬用 Q4_K 的 32-code H 布局。32 个完整 int8 码的和在 $[-4096,4064]$，int16 足够。脚本对每种式子各验证 256 个确定种子的有理数子组，对照逐元素展开，使用合成码而非 2048 项真实码表采样。逐位等价还需同一 H 格式、每个子组的 scale/舍入/夹紧、累加顺序及 s_gate/s_up/s_down；ties-to-even 下，`round(1/2)=0` 但 `round(1/2+1/1024)=1`，所以即使前置浮点只差少量，搬量化边界也可改码。旧 `gpu-fused-iq-parity.log:1–14` 的三组 fused 对同舍入 INT8 模型相对 RMS `5.016e-5…1.686e-4`，对 FP32 参考约 `1.48e-2`，无 MMQ 对照；两条尺分开使用。

**同量化格式的分组对照。** 假设 Qwen4 形状 $E=4$ 个专家、每个 $n$ 行、$f=512,d=2048$，两臂都读 `IQ4_XS→Q4_K` 共 $W=6,815,744$ B；每路由行有 $3df$ 个乘加。分阶段基线同码但显式读写 FP32 H 及紧凑 H（简化为每元素 10 B 交通）；融合只计紧凑 H 与元数据读写（2.5 B）。在同一 155 GB/s 下，合成参考为 100 GMAC/s 和 14 µs 固定开销；融合满 tile 为 250 GMAC/s 和 9 µs，但每专家按 8 行填到下一 tile（8 是合成参数）。令 $N=3Edf$：

$$ G_0=14+\max[(W+10Efn)/155000,Nn/100000],\qquad G_1=9+\max[(W+2.5Efn)/155000,8N\lceil n/8\rceil/250000]. $$

同一个可并行的独立路径长 $J$，组带来的墙时收益为 $\max(J,G_0)-\max(J,G_1)$。$J=0$ 时第一 tile 内连续阈值 **3.16 行**（整数 **4 行**起转正）：$n=1,3,4,8,9$ 的省时为 **−271.82、−20.17、+105.66、+608.98、+332.16 µs**。$J=1200$ 时这些组的收益全为 **0**；$n=16$ 才在此例显出 **827.27 µs**。这个反例把“压缩流量”“每 tile 吃满的峰值”“落在关键路径上的收益”分开，未用跨量化格式比较冒充同条件提速。

## 4. 旧整专家分工的门槛

把低宽、宿主有稳定 blob 的合资格专家归一成一份同质工作，整份给 CPU / GPU 分别花 $C,G$，给 CPU 比例 $f$，两路可重叠，额外提交、激活往返和归并的不可隐藏部分为 $\tau$。旧比率模型即 $T(f)=\max(fC,(1-f)G)+\tau$（$0<f<1$）。从全 GPU 的 $G$ 出发，固定 $f$ 有利 iff $\tau<\min(fG,G-fC)$。平衡点 $f_*=G/(C+G)$；即使重调最优，$\tau\ge G^2/(C+G)$ 时也不值得分工。真实源码按短专家数排序、顶格截断，非同质工作量，因此以实际候选成本和折返费用替换同质假设才可评估。

- **旧比例叠加融合可翻负。** 同一合成任务 $C=550,G_0=800,G_1=360,\tau=85$ µs。原比例 59.26%，可把原核从 800 降到 410.93；融合核独跑 360，套用旧比例却仍是 **410.93**，倒退 **50.93 µs**；按融合核重算 39.56% 可降到 **302.58 µs**。融合后可接受的额外开销上限从 **474.07** 降到 **142.42 µs**。
- **隔离提交线程的收益会被 SMT 备料反噬。** 在一个批的简化式 $T=L+\max(S,G)$ 中，$L$ 为可观察的不可隐藏提交等待，$S$ 为备料链，$G$ 为独立 GPU 工作。仿造“限制备料位置”的作用，$L:200→107$、$S:700→820$ µs；要加速必须有 $\max(820,G)-\max(700,G)<93$，本例即 **$G>727$ µs**。同样的绑核代价，$G=380$ 时 **慢 27**，$G=800$ 时 **快 73** µs。数字是合成压力条件；旧日志累计 runqueue 等待不能直接当这里的 $L$。

## 5. 接入 `theory/decode.py` 的末尾释放条件

保留 `theory/decode.py:39–65` 的单路串行 SSD 服务、单个 CPU 工作池、cache hits 先跑；以合成层内固定的 miss 数 $m$ 比较四个 arm。设 `A=gate/up+SwiGLU`、`B=down`，$a,b$ 为 CPU 时间，$r_A,r_B$ 为两段有效盘服务，$w=r_A+r_B$，$R=mw$。前序 CPU 完成点 $F$ 从 $(6-m)(a+b)$ 开始，依次对 $j=1…m-1$ 做 $F\gets\max(F,jw)+a+b$。`m=0` 无末个冷专家。

- **整包 CPU：** $C_W=\max(F,R)+a+b$。
- **两段 CPU：** 末个 A/B 到达为 $R_A=R-r_B+\delta_A$、$R_B=R+\delta_A+\delta_B$。$F_A=\max(F,R_A)+a$，$C_L=\max(F_A,R_B)+b+\tau$。$\delta$ 表示落在 SSD 服务上的额外花费，$\tau$ 表示独立记账、不可隐藏的额外发布成本；若实测是同一开销，不得两次计。无额外花费时，$C_W-C_L=\min(a,r_B,[R-F]_+)$，所以 CPU 已忙到 $R$ 时不能隐藏 A；有 $\delta$ 时，正收益阈值为 $\tau<C_W-(C_L-\tau)$。
- **CPU GU、GPU down：** D 权重就绪 $F_W=\max(R_B,P)+u$，其中 $P$ 是 H2D 链路可用点，$u$ 是 D 权重传输；合成顺序固定为同一 H2D 队列**先发权重，再发 H**，耗时 $v$。GPU 队列可用点 $G$，核时间 $g$，结果返回与汇合 $j$，得 $C_{LG}=\max(G,\max(F_A,F_W)+v)+g+j+\tau$。整包 GPU-down 令 $R_A=R_B=R,\tau=0$，其余完全相同。为打败参照 $T_\mathrm{ref}$，令 $L=T_\mathrm{ref}-g-j-\tau$，必须同时满足 $G<L$、$F_A<L-v$、$\max(R_B,P)<L-v-u$。如果结果归并在 GPU，最后的 D2H 应移除并重算；当前假设结果在宿主合流。跨设备的算术一致性单独检查：这里按 FP32 H 传输，然后按共同的约定量化，时间计入合成 GPU 服务。

**复算参数。** `u` 第 0 层下投影 2,304,000 B，整个专家 6,912,000 B；每个投影 `5120×2304` 个乘加。盘时间沿用 `decode.py` 的 `1.002` 放大；CPU 用 `simulations/profile.json:5` 的既有假设（IQ1_S 73.28 Gelem/s×`eff`，和旧 CPU 局部微基准分别报告）；同 `decode.py`，以点积时间近似 CPU 阶段成本，未另加 SwiGLU。第 0 层在 2.85 GB/s、`eff=.79` 时 $r_A=1620.08,r_B=810.04,a=407.54,b=203.77$ µs。两段时 $\delta_A=\delta_B=12$、$\tau=40$ µs；GPU 的 `u=187.05`、`v=9.72`（2304×4 B）、`g=25`、`j=10.61`（5120×4 B）µs，含旧拷贝锚点和显式假设。令 $P=R+\lambda,G=R$，$\lambda$ 是相对整包释放参考点的独立 PCIe 队尾。四格严格同形状、命中与压缩字节，时间是首段路由后**每层**末尾完成时刻，单位 µs：

| 冷数与条件 | 整包 CPU | 末个两段 CPU | 整包 GPU-down | 末个两段 GPU-down | 组合相对整包 CPU 省时 |
|---|---:|---:|---:|---:|---:|
| `m=1, eff=.79, λ=0` | 3667.86 | 3707.86 | 3509.41 | 3549.41 | +118.44 |
| `m=3, eff=.79, λ=0` | 7901.65 | 7558.11 | 7743.21 | 7586.72 | +314.93 |
| `m=3, eff=.79, λ=120` | 7901.65 | 7558.11 | 7743.21 | 7682.72 | +218.93 |
| `m=3, eff=.79, λ=400` | 7901.65 | 7558.11 | 7922.72 | 7962.72 | −61.07 |
| `m=3, eff=.64, λ=0` | 8044.93 | 7605.87 | 7838.72 | 7586.72 | +458.21 |

在 `m=3, eff=.79, λ=0`，原整包下 D 权重上传藏在 CPU GU 下；两段后 A 先结束，B 链路延迟露在外面，交互量为 **−187.05 µs**（GPU-down 的两段收益 156.49 − 全 CPU 的两段收益 343.54）。`λ=338.93` 刚好打平整包 CPU；同条件下即使无排队，转交 GPU 也打不赢两段 CPU。`eff=.64` 则因 CPU-down 变长，GPU 组合比两段 CPU 再省 **19.15 µs**。`m=1, eff=.79` 的 5 个 hit 把 CPU 忙到 SSD 尾部之后；两段本身亏 40 µs，GPU 的整包臂更快。

**联动方式。** 仍按每层、每 $m$ 产生候选成本：先套用语义、就绪、确有槽和预算四个门，再在合法 arm 中选 `min`；任何测不到的资源状态应保留旧 arm 的成本。`theory/decode.py:64` 已做 CPU 的整包/两段二选一；本式在 $\delta_A=\delta_B=0$、无 GPU 时还原该分支的 per-layer cost，脚本对 `u/m × 3` SSD 档、4 个发布成本和 $m=0…6$ 逐项核对。以 `eff=.79`、2.85 GB/s、额外读服务各 12 µs、发布 40 µs，`u` 在 `m=1` 只有 **6/40** 层值得切，`m≥2` 为 **40/40**；`m≥2` 的发布阈值是 **271.48–383.54 µs**，`m` 布局为 **271.48–435.45 µs**。不要固定加每层一次收益；逐层对当前 $m$ 应用，或把 conditional cost 交给 `decode.py:28–36` 的 miss 数分布/包络。此处保持了理想可分开的物理布局、相同 payload 和串行服务率；若真实布局无法独立交付、对齐/请求数让 QD 或有效吞吐改变，就用独立的释放点 $R_A,R_B$ 重算，不能保留 $R-r_B$ 的节省。跨设备分工的权重和 H 必须持有到消费者完成，硬件驻留、OS 出队延迟等用实证更新参数后方可外推。

### 复算入口

在 `/workspace/research` 运行 `python -B agents/wave-07/legacy-core/core_math.py --check`。使用标准库，读取已归档形状与模型参数，并调用既有 `decode.cost` **纯数学函数**作差分；对照字节级结果快照 `results.json`。快照含 216 个四格对照、108 个发布阈值汇总、32 个分组对照，以及算术和绑核例子。内部校验含 7776 组整数时序恒等式、336 项与 `decode.cost` 的边际耗时比对、338.93 µs 阈值的下方/等点/上方检查、两类点积各 256 组精确恒等式。
