#!/usr/bin/env python3
"""Offline Qwen log accounting. Run with --write or --check; default prints JSON."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
QWEN = ROOT / 'references/qwen4'
GIB = 2**30
MIB = 2**20
SOURCE_SHA256 = {}
ARENA = 'results/q4-512k-full-arena/'
AFF = 'results/daily-cpu-affinity/'
CROSS = 'results/cross-chunk-kv-residency/artifact/'
OPT = 'results/optimization-512k/'
Q4 = 'results/q4-512k/'
CTX = 'results/context-sweep/'


def text(path, root=QWEN):
    file = root / path
    contents = file.read_bytes()
    SOURCE_SHA256[file.relative_to(ROOT).as_posix()] = hashlib.sha256(contents).hexdigest()
    return contents.decode('utf-8-sig')


def obj(path, root=QWEN):
    return json.loads(text(path, root))


def lines(path):
    return [(f'{path}:{i}', json.loads(s)) for i, s in enumerate(text(path).splitlines(), 1) if s.strip()]


def ratio(n, d):
    return n / d if d else None


def pct(after, before):
    return 100 * (after / before - 1)


def request(source, r):
    get = lambda *keys: next((r[k] for k in keys if k in r), None)
    cached = get('cached_tokens', 'reused', 'cached', 'reused_tokens')
    new = get('new_tokens', 'new', 'read_tokens')
    n = get('input_tokens', 'prompt_tokens', 'prompt', 'actual')
    out = get('output_tokens', 'out', 'generated_tokens')
    prefill_ms = get('prefill_ms', 'prompt_ms')
    decode_ms = r.get('decode_ms')
    wall = get('wall_s', 'total_s')
    acc = get('draft_accepted', 'accepted', 'drafts_accepted')
    off = get('draft_offered', 'offered', 'drafts_offered')
    t = get('token_s', 'stream_token_times_s')
    if t:
        assert len(t) == out and t == sorted(t)
    if n is not None and new is not None and cached is not None:
        assert n == new + cached, source
    data = dict(source=source, case=get('case', 'context', 'target'), arm=get('arm', 'profile'),
                pair=r.get('pair'), input_tokens=n, new_tokens=new, cached_tokens=cached,
                output_tokens=out, finish=r.get('finish'), prefill_ms=prefill_ms, decode_ms=decode_ms,
                ttft_s=get('first_token_s', 'first_s', 'ttft_s'), wall_s=wall,
                decode_tps=ratio(out*1000, decode_ms) if out is not None else None,
                reported_decode_tps=r.get('decode_tps'),
                prefill_tps=ratio(new*1000, prefill_ms) if new is not None else None,
                output_per_wall_s=ratio(out, wall) if out is not None else None,
                draft_accepted=acc, draft_offered=off, accept_fraction=ratio(acc, off),
                quality_pass=get('quality_passed', 'retrieval_correct'),
                quality_count=get('quality_n', 'retrieval_total'),
                prompt_hash=r.get('prompt_sha256'), output_hash=get('output_sha256', 'token_hash'),
                subchunk=get('sub_chunk', 'chunk'), slots=r.get('expert_slots'), vram_free_mib=r.get('free_vram_mib'),
                pcie_gbs=get('pcie', 'pcie_gbs'), gpu_before=r.get('gpu_before_request'),
                gpu_after=r.get('gpu_after_request'), engine_pid=r.get('engine_pid'), affinity=r.get('affinity'),
                expert_file_reads=get('expert_file_reads', 'file_reads'), storage_read_mb=r.get('storage_read_mb'),
                schedule=r.get('schedule'), phase=r.get('phase'), round=r.get('round'),
                error=get('error', 'err'))
    if t and len(t) >= 512:
        diffs = sorted(b-a for a, b in zip(t, t[1:]))
        data.update(stream_tps=(len(t)-1)/(t[-1]-t[0]), first64_stream_tps=63/(t[63]-t[0]),
                    last512_stream_tps=511/(t[-1]-t[-512]),
                    p95_intertoken_ms=1000*diffs[math.ceil(.95*len(diffs))-1],
                    max_intertoken_ms=1000*diffs[-1])
    return {k:v for k,v in data.items() if v is not None}


def requests(path):
    return [request(source, r) for source,r in lines(path)]


def engine_decode(path, rows):
    log = text(path)
    matches = list(re.finditer(r'prompt (\d+) tokens = (\d+) reused \+ \d+ read in \d+(?:\.\d+)? ms .*?, (\d+) generated in \d+(?:\.\d+)? ms .*?, drafts accepted (\d+) of (\d+)', log))
    cursor = 0
    for i, m in enumerate(matches):
        if cursor == len(rows):
            break
        row = rows[cursor]
        if tuple(map(int,m.groups())) != tuple(row[k] for k in ('input_tokens','cached_tokens','output_tokens','draft_accepted','draft_offered')):
            continue
        cursor += 1
        end = matches[i+1].start() if i+1 < len(matches) else len(log)
        segment = log[m.end():end]
        hit = re.search(r'(\d+(?:\.\d+)?)% \((\d+) hits / (\d+) lookups\); (\d+) more .*?of all (\d+) routed', segment)
        suffix = re.search(r'suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted', segment)
        kv = re.search(r'KV streaming: (\d+(?:\.\d+)?)% of (\d+) block reads hit VRAM, (\d+(?:\.\d+)?) MiB read from RAM', segment)
        row['engine_log'] = f'{path}:{log.count(chr(10), 0, m.start())+1}'
        if hit:
            _, h, l, p, all_r = map(float, hit.groups())
            row.update(gpu_hit_pct=100*h/l, pcie_pct_all=100*p/all_r, gpu_pct_all=100*h/all_r,
                       routed=int(all_r), gpu_hits=int(h), gpu_lookups=int(l), pcie_routed=int(p))
        if suffix:
            row['suffix'] = dict(zip(('windows','accepted','offered'), map(int,suffix.groups())))
        if kv:
            row['decode_kv_ram_mib'] = float(kv[3])
            row['decode_kv_hit_pct'] = float(kv[1])
    assert cursor == len(rows), (path, cursor, len(rows))


def headline():
    peak = requests(ARENA+'peak-bench.jsonl')
    for arm, log in [('peak_512k_daily','engine-512k-peak.log'),('peak_128k_turbo','engine-128k-turbo.log')]:
        engine_decode(ARENA+log, [r for r in peak if r['arm']==arm])
    old = requests(AFF+'daily-affinity-ablation.jsonl')
    k8 = requests('results/q4-k8v4-512k/k8v4-6tiers.jsonl')
    new = requests(ARENA+'6tiers.jsonl')
    engine_decode(ARENA+'engine-512k-6tiers.log', new)
    tier = []
    for r in new:
        a, = [x for x in old if x['case']==r['case'] and x['pair'].startswith('B')]
        b, = [x for x in k8 if x['case']==r['case']]
        assert len({x['prompt_hash'] for x in (a,b,r)})==1
        assert {(x['cached_tokens'], x['output_tokens']) for x in (a,b,r)}=={(0,1024)}
        metrics = ('decode_tps','prefill_tps','ttft_s','wall_s')
        tiers = {'int8':a, 'k8v4_partial':b, 'k8v4_arena':r}
        changes = {k: {m:pct(tiers[v][m],tiers[u][m]) for m in metrics} for k,u,v in
                   [('precision_partial','int8','k8v4_partial'),('arena_bundle','k8v4_partial','k8v4_arena'),
                    ('combined','int8','k8v4_arena')]}
        tier.append(dict(case=r['case'], **tiers, change_pct=changes))
    fmt = {fmt:dict(B_per_position_layer=b, host_full_mirror_gib=524288*10*b/GIB,
                    gpu_resident_mib=20480*10*b/MIB, gpu_128k_full_gib=131072*10*b/GIB)
           for fmt,b in [('int8',1056),('k8v4',816),('q4_0',576)]}
    assert sum(x['quality_pass'] for x in new)==sum(x['quality_count'] for x in new)==18
    assert len({x['engine_pid'] for x in new})==1
    assert round(next(r['decode_tps'] for r in peak if r['case']=='seq_peak'),1)==146.4
    assert round(new[-1]['decode_tps'],1)==51.0
    return dict(peak=peak, long_tiers=tier, kv_format=fmt)


def cross_chunk():
    meta = obj(CROSS+'metadata.json')
    rows = []
    for src,r in lines(CROSS+'ablation.jsonl'):
        x = request(src,r)
        prof, = r['prefix']
        sch, = r['schedule']
        qsa, pg, b = (meta[k] for k in ('qsa_layers','kv_page_tokens','kv_bytes_per_token_per_qsa_layer'))
        assert prof['page_size']==pg and prof['layer_major_tokens']==sch['tokens']
        step = sch['super_chunk_cap'] if r['reuse'] else x['subchunk']
        positions = range(step,sch['tokens'],step)
        modeled_pages = sum(p//pg for p in positions)*qsa
        assert (modeled_pages, modeled_pages*pg*b, len(positions)*qsa)==(prof['pages'],prof['payload_bytes'],prof['stages'])
        x.update(reuse=r['reuse'], page_count=prof['pages'], staging_calls=prof['stages'],
                 reuse_calls=prof['reuses'], payload_B=prof['payload_bytes'], payload_GiB=prof['payload_bytes']/GIB,
                 modeled_pages=modeled_pages, gpu_before_engine=r['gpu_before_engine'])
        rows.append(x)
    comparisons = []
    raw_summary = obj(CROSS+'summary.json')
    for tier in meta['prompt_tiers']:
        rr=[r for r in rows if r['case']==str(tier)]
        assert len({r['prompt_hash'] for r in rr})==1
        assert len(rr)==4 and sum(r['quality_pass'] for r in rr)==12
        for pair in meta['pair_orders']:
            a,b=sorted([x for x in rr if x['pair']==pair], key=lambda x:x['reuse'])
            red=-pct(b['payload_B'],a['payload_B'])
            assert math.isclose(red,raw_summary[str(tier)]['payload_reduction'])
            comparisons.append(dict(tier=tier,pair=pair,payload_reduction_pct=red,
                  bytes_saved=a['payload_B']-b['payload_B'], ttft_delta_pct=pct(b['ttft_s'],a['ttft_s']),
                  prefill_rate_delta_pct=pct(b['prefill_tps'],a['prefill_tps']),
                  decode_rate_delta_pct=pct(b['decode_tps'],a['decode_tps']),
                  pcie_gbs=[a['pcie_gbs'],b['pcie_gbs']], equal_output_hash=a['output_hash']==b['output_hash']))
    parity = re.search(r'INT8 staging comparison: (\d+) valid bytes, (\d+) failed array checks',text(CROSS+'stage-parity.log'))
    return dict(metadata=meta, requests=rows, paired=comparisons,
                parity=dict(valid_bytes=int(parity[1]), failures=int(parity[2])))


def affinity():
    early = obj(AFF+'daily-sc117-16k-64k-cpu-affinity.json')['runs']
    abba = obj(AFF+'daily-sc117-64k-decode-1024.json')['runs']
    tuned = obj(AFF+'daily-sc117-cpu-tuning.json')['results']
    summary = {}
    for n in (1,2,4,7):
        a = [r for r in tuned if r['tier']==64 and r['phase'] in ('phase2','phase3') and len(r['cores'])==n]
        summary[str(n)] = dict(n=len(a), prefill_s_median=median(r['prefill_s'] for r in a),
                              decode_tps_median=median(r['output_tokens']/r['decode_s'] for r in a),
                              prefill_range_s=[min(r['prefill_s'] for r in a),max(r['prefill_s'] for r in a)])
    # The 4-core final references in the README combine two later probes with the original arms of the older ABBA.
    chosen = [r for r in tuned if r['tier']==64 and r['run'] in ('First1','First2')]
    selected = {'original_abba': [r for r in abba if not r['multicore']],
                'seven_core_abba': [r for r in abba if r['multicore']], 'four_core_tuning_phase4': chosen}
    med = {k:dict(n=len(v), ttft_s=median(r['ttft_s'] for r in v), wall_s=median(r['wall_s'] for r in v),
                  prefill_s=median(r['prefill_s'] for r in v),
                  prefill_tps=median(r['input_tokens']/r['prefill_s'] for r in v),
                  decode_tps=median(r['output_tokens']/r['decode_s'] for r in v)) for k,v in selected.items()}
    return dict(stage_sweep_64k=summary, selected_64k_medians=med, early_runs=early,
                separate_abba_runs=[{k:v for k,v in r.items() if k!='stream_token_times_s'} for r in abba],
                tuning_runs=tuned, historical_refs=obj(AFF+'daily-affinity-history.json'))


def speculative_and_screens():
    historical = {}
    for arm in ('no-drafter','dflash2','dflash2-lookup'):
        file=f'results/bench-{arm}/results.json'
        r=obj(file)['results']
        chat = [request(f'{file}#results.chat.requests[{i}]',x) for i,x in enumerate(r['chat']['requests'])]
        turns = [request(f'{file}#results.agent.sessions[0][{i}]',x) for i,x in enumerate(r['agent']['sessions'][0])]
        historical[arm] = dict(chat=chat, chat_median_decode_tps=median(x['decode_tps'] for x in chat),
            prompts={k:[request(f'{file}#results.prompts.{k}.requests[{i}]',x) for i,x in enumerate(v['requests'])]
                     for k,v in r['prompts'].items()}, tool_turns=turns, failures=r['failures'])
    specs={p.stem:requests(p.relative_to(QWEN).as_posix()) for p in sorted((QWEN/OPT).glob('decode-controlled-*.jsonl'))}
    summary = {}
    for series, keys in [('spec6-conf55-reference',['spec6-conf55-a','spec6-conf55-b']),
                         ('spec6-conf35',['spec6-conf35']),('spec8-conf55',['spec8-conf55']),
                         ('spec6-lookup-skip',['spec6-lookup-skip'])]:
        summary[series]={case: mean(r['decode_tps'] for k in keys for r in specs['decode-controlled-'+k]
                                   if r['case']==case) for case in ('chat','code','copy','quality')}
    control = {}
    for d,pat in [(Q4,'*controlled-*.jsonl'),(Q4,'*fit-*.jsonl'),(Q4,'*combinations.jsonl'),(Q4,'*decode*.jsonl'),
                  (Q4,'*official-mtp.jsonl'),(Q4,'*screen-*reuse.jsonl'),(OPT,'fused-controlled-*.jsonl'),
                  (OPT,'hybrid-fused-fit-*.jsonl'),(OPT,'deployment-choices-*.jsonl'),(OPT,'mtp-slim-screen-*.jsonl')]:
        for p in sorted((QWEN/d).glob(pat)):
            control[p.stem]=requests(p.relative_to(QWEN).as_posix())
    return dict(historical=historical, controlled_specs=specs, controlled_spec_decode_tps_means=summary,
                controlled_screens=control,
                mtp_observation=obj('results/mtp-observation.json'))


def failures():
    ctx={}
    for f in sorted((QWEN/CTX).glob('*.jsonl')):
        ctx[f.name]=[dict(source=src,**r) for src,r in lines(f.relative_to(QWEN).as_posix())]
    selected = [ARENA+'engine-512k-6tiers.log',ARENA+'engine-512k-peak.log',ARENA+'engine-128k-turbo.log']
    selected += [f.relative_to(QWEN).as_posix() for f in sorted((QWEN/'results/engine-logs/context-sweep').glob('*.log'))]
    selected += [f.relative_to(QWEN).as_posix() for f in sorted((QWEN/Q4).glob('*.log'))]
    pattern=re.compile(r'RuntimeError|pinned-memory-exhausted|cudaHostRegister of the whole arena FAILED|VRAM free with everything loaded - LOW|could not grow|Segmentation fault|SIG(?:SEGV|ABRT)|page-locking refused|failed to open|cannot open|not armed by default|cache off: not enough|prefill-head-alias is unavailable|needs --draft-model PACK',re.I)
    matches=[dict(source=f'{path}:{i}',text=line) for path in selected
             for i,line in enumerate(text(path).splitlines(),1) if pattern.search(line)]
    return dict(context_sweep=ctx, selected_log_evidence=matches)


def deepseek():
    b=obj('data/u-layout.json',ROOT)['bytes']
    routed=b['experts']
    logical_step=routed//64
    dense=sum(b[k] for k in ('attention','dense','output','shared','router'))
    ssd=obj('benchmarks/ssd.json',ROOT)['tests']
    trials=[dict(name=x['name'], B=x['bytes'], s=x['seconds'], GB_s=x['GBs']) for x in ssd if x['name'].startswith('layer-')]
    assert all(math.isclose(x['B']/x['s']/1e9,x['GB_s']) for x in trials)
    bd=next(x['GBs'] for x in ssd if x['name']=='random-2306048' and x['qd']==8)
    bh=13.19
    ssd_bounds={str(r):dict(max_ssd_MB_token=bd*1000/r,min_baseline_bytes_avoided_pct=100*(1-bd*1e9/r/logical_step))
                for r in (3,5,8,10,51,146.4)}
    prefill_uniform=[dict(chunk=c,avg_unique_per_layer=384*(1-(1-6/384)**c),
                     expected_miss_GiB_no_residency=routed*(1-(1-6/384)**c)/GIB) for c in (64,256,512,2048,6144)]
    capacities = {str(c):dict(inferssd_f16_history_gib=5120*c/GIB,
                    inferssd_f16_raw_window_mib=40*768*1024/MIB,
                    inferssd_f16_logical_mib=(5120*c+40*768*1024+36864)/MIB) for c in (4096,16384,65536,131072,524288,1048576)}
    return dict(routed_B=routed,route_B_step=logical_step,noninput_dense_B=dense,available_gib=17.5,
                qwen_arena_plus_host_k8v4_gib=16.25+524288*10*816/GIB,
                max_route_resident_bytes_pct=100*17.5*GIB/routed,
                routed_cache_options=[dict(gib=g,resident_routed_bytes_pct=100*g*GIB/routed) for g in (8,12,17.5)],
                all_cold_trials=trials, pcie_gbs=bh, all_steps_pcie_ms=logical_step/bh/1e6,
                cpu_sequential_8t_gbs=46.82, all_steps_cpu_ram_ms=logical_step/46.82/1e6,
                ssd_qd8_microbench_gbs=bd, optimistic_ssd_bounds=ssd_bounds,
                full_512k_weight_transfer_GiB_per_superchunk=routed/GIB,
                prefill_uniform_independent=prefill_uniform, cache_capacity=capacities)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--write',action='store_true')
    g.add_argument('--check',action='store_true')
    args=p.parse_args()
    data=dict(qwen_clone_commit='188a91033d5aaee3b13879f412c2ca41c4e1a707',
              headline=headline(),cross_chunk=cross_chunk(),affinity=affinity(),
              speculative=speculative_and_screens(),failures=failures(),deepseek=deepseek(),
              input_sha256=SOURCE_SHA256)
    body=(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
    path=OUT/'recomputed.json'
    if args.write:
        path.write_bytes(body)
        print(f'wrote {len(body):,} bytes; {len(SOURCE_SHA256)} inputs')
    elif args.check:
        if path.read_bytes()!=body:
            raise SystemExit('recomputed.json differs from offline replay')
        print(f'OK: byte-identical replay; {len(SOURCE_SHA256)} inputs; 2 headline checks; 18 retrievals; 12 cross-chunk counter reconstructions')
    else:
        print(body.decode('utf8'),end='')


if __name__=='__main__':
    main()
