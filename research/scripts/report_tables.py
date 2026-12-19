from pathlib import Path
import csv,json,math
root=Path(__file__).resolve().parents[1];out=root/'simulations/results'
def rows(k):
 with ((out/(k+'.csv')) if k!='long' else root/'prototypes/long.csv').open(encoding='utf-8-sig') as f:
  for row in csv.DictReader(f):
   for key,v in row.items():
    try:row[key]=float(v)
    except ValueError:pass
   yield row
md=[]
def text(x):md.append(x+'\n')
def table(header,rs):
 text('|'+header+'|\n|'+'---|'*(len(header.split('|')))+'\n'+'\n'.join('|'+r+'|' for r in rs))
def timefmt(v):return ('%.1f 秒'%v if v<100 else ('%.1f 分'%(v/60) if v<3600 else '%.2f 时'%(v/3600)))
text('# 19 · 性能表与多目标搜索\n\n**本章均为数学情景，未运行 1214。** 所有速率为单流 tok/s，RAM 和显存为运行进程预算 GiB，不含桌面，磁盘容量按文件字节。B 用同一份五片 UD-IQ1_S、完整 top-6、8 GiB 专家 RAM、GPU 尾 20 层和输出、专家由 CPU 计算。热启动重复计算输入，保留专家热集，没有前缀命中。冷启动另计暂设的 6 秒和普通权重顺读。')
R={r['case']:r for r in rows('compare')}
text('## 各方案 · 4096 输入，分配 8192 上下文')
labels={'A':'原配 CPU 128','B':'原配混合 512','B-slow':'B 低情景','B-fast':'B 高情景','B-M':'换 IQ1_M','B-Atomic':'换 GSQ IQ2_XS','B-PLE':'外部 Q2_K','B-9P':'换 9P 盘速','B-ext4':'换 ext4 盘速','B-no-cache':'禁专家缓存','B-onlyIO':'层内不重叠','B-layer':'仅改逐层 4K','B-GPU':'仅改 PP 上卡与热槽','G':'混合专家 1024','X':'专用 RAM 23，跨批','C':'自制 1.125 位 top4'}
table('方案|配置|磁盘 GiB|RAM|显存|输入|冷生成|热生成|盘降速后|容量筛选 K', [f"{k}|{v}|{r['disk_GiB']:.2f}|{r['ram_GiB']:.2f}|{r['vram_GiB']:.2f}|{r['pp_tps']:.2f}|{r['decode_cold']:.2f}|{r['decode_hot']:.2f}|{r['decode_sustained']:.2f}|{r['max_ctx_grid']/1024:.0f}" for k,v in labels.items() if (r:=R[k])['fit']=='True'])
text('A/B 采用发布版路径的假设。G 目标是启用 GPU 专家层级，GPU 份额只是模型旋钮。X 与 C 需开发，C 是自制 GGUF 稠密层 + 固定槽专家 + 84 B PLE 的理论混合包，不是 OhRats 成品。K 为 1024。容量筛选为通过显存与主存预算的最高 2 的幂，不代表后端支持。降速情景将大小块 SSD 服务率都乘 0.8 后重算。')
text('## 上下文与整段重新填充')
ctx=list(rows('context'));pick=[]
for i in range(11,21):
 x=next(r for r in ctx if r['ctx']==2**i and r['case']=='B');pick.append(x if x['fit']=='True' else next(r for r in ctx if r['ctx']==2**i and r['case']=='fallback'))
table('K|策略|KV MiB|GPU 上 KV MiB|RAM|显存|RAM 专家|输入|末端生成|填满|冷首字估算|实际建议',[f"{r['ctx']/1024:.0f}|{r['case']}|{r['kv_MiB']:.1f}|{r['gpu_kv_MiB']:.1f}|{r['ram_GiB']:.2f}|{r['vram_GiB']:.2f}|{r['ram_cache_GiB']:.2f}|{r['pp_tps']:.2f}|{r['decode_hot']:.2f}|{timefmt(r['pp_s'])}|{timefmt(r['ttft_cold_s'])}|{note}" for r,note in zip(pick,['首测','日常试用','日常试用','保留前缀','批处理','长任务验证','压力目标','仅筛选','仅筛选','高风险'])])
text('fallback 为 ngl 12、微批 128，原 B 在 256K 起超显存预算。仅列容量通过的计算情景，未验证稀疏/融合路径、共享兼容、分配器及任务持续性能。末端速率指该位置附近，填满配置后没有额外生成空间。应给输出和模板另留位置。TTFT 计最后一次 logits 并假设可取首个采样；1M 只是填充试算。')
text('## 端到端任务 · B')
T=[r for r in rows('tasks') if r['case']=='B'];table('输入|输出|Prefill|冷首字|热首字|冷总时长|热总时长|输入累计盘读 GB',[f"{r['n']:.0f}|{r['y']:.0f}|{r['pp_tps']:.2f}|{timefmt(r['ttft_cold_s'])}|{timefmt(r['ttft_hot_s'])}|{timefmt(r['task_cold_s'])}|{timefmt(r['task_hot_s'])}|{r['pp_GB']:.1f}" for r in T])
text('首字由最后一行 prompt logits 得到，总耗时另加输出数减一的生成步骤，使用中点上下文长度，未计 UI、联网、工具等待或输入模板构造。固定前缀已在会话里时不要重复算其 prefill。')
text('## 复用已有 4K 前缀，追加新位置 · B')
table('追加|输入速率|新增等待|重算全部输入',[f"{r['n']:.0f}|{r['pp_tps']:.2f}|{timefmt(r['pp_s'])}|{timefmt(r['full_s'])}" for r in rows('incremental')])
text('## 批内唯一专家和调度')
table('B|均匀唯一数|中档唯一数|中档复用次数|单趟中档 GB|专用 3 GB/s 上界|双 HC MiB|512 微批累计 GB|512 微批速率',[f"{v['B']:.0f}|{u['unique']:.2f}|{v['unique']:.2f}|{v['reuse']:.2f}|{v['GB']:.2f}|{v['ceiling_ssd3']:.2f}|{v['hc2_MiB']:.0f}|{v['ub512_GB']:.1f}|{v['ub512_tps']:.2f}" for u,v in zip(*[[a for a in rows('prefill') if a['z']==z] for z in [0,.6]])])
text('## 静态缓存曲线 · 有效容量系数 0.93')
cap=list(rows('capacity'));table('GiB|均匀 %|α=.4|α=.6|α=.8|α=1|α=1.2|α=.6 每 GiB 增加百分点',[str(g)+'|'+'|'.join(f"{r['hit']*100:.2f}" for r in cap if r['GiB']==g)+'|'+str(round(next(r['marginal_pp_GiB'] for r in cap if r['GiB']==g and r['alpha']==.6),3)) for g in range(2,25,2)])
text('固定分层、80% 热排名 + 20% 随机，理想容量单独扫描。为避免预算截断，曲线临时增大内存上限，不能由此判定 24 GiB 缓存可部署。在线策略与多任务迁移见独立缓存附录。')
text('## 单变量与非支配解')
sens=list(rows('sensitivity'));table('参数|输入值|热生成|输入速度', [k+'|'+' / '.join('%g'%r['value'] for r in a)+'|'+' / '.join('%.2f'%r['decode_hot'] for r in a)+'|'+' / '.join('%.2f'%r['pp_tps'] for r in a) for k in dict.fromkeys(x['key'] for x in sens) if (a:=[r for r in sens if r['key']==k and r['fit']=='True'])])
text('命中覆盖为外部假设，不能用它证明容量足够。专家位宽只改存储并使用统一 other 点积代理。CPU 核数按经验缩放，GPU 份额列另设 0.35 GiB tier。以下为 17.5 GiB 可用 RAM、8K 窗口、4096 输入的两类非支配档。优化方向为同时提高两段吞吐，按 RAM 和是否启用 GPU tier 分组。`task_s` 以冷 prefill + 1023 个固定位置的热步估算。')
table('ngl|微批|RAM 专家|GPU 专家|GPU 生成/输入份额|输入|生成|合计秒',[f"{r['ngl']:.0f}|{r['ubatch']:.0f}|{r['ram_cache']:.2f}|{r['gpu_cache']:.2f}|{r['share']:.2f}/{r['pp_share']:.2f}|{r['pp']:.2f}|{r['decode']:.2f}|{r['task_s']:.0f}" for r in rows('pareto') if r['free']==17.5])
text('## 专用 GPU 逐层流式预测 · 完整 top-6，固定组宽 8192')
table('输入|核假设|单盘服务秒|PCIe 服务秒|GPU 服务秒|显存 GiB|输入速度|整段时间',[f"{r['N']:.0f}|{r['case']}|{r['ssd_s']:.0f}|{r['pcie_s']:.0f}|{r['gpu_s']:.0f}|{r['vram']:.2f}|{r['tps']:.2f}|{timefmt(r['seconds'])}" for r in rows('long') if r['mode']=='gpu' and r['B']==8192 and r['fit']=='True'])
text('三种核假设定义见第 17 章。必须重新实现逐层执行、跨块 KV 和精确路由聚合，不属于发布版选项。')
(root/'19-预测表与配置搜索.md').write_text('\n'.join(md),encoding='utf-8')
