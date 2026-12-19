import argparse
import json
import re
from pathlib import Path


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception:
        return None


def parse_spec_stats(log_path):
    stats = []
    try:
        text = Path(log_path).read_text(encoding='utf-8', errors='replace')
    except Exception:
        return stats
    pat = re.compile(
        r'statistics (\S+): #calls\(b,g,a\) = (\d+) (\d+) (\d+), '
        r'#gen drafts = (\d+), #acc drafts = (\d+), #gen tokens = (\d+), #acc tokens = (\d+)'
    )
    for m in pat.finditer(text):
        stats.append(dict(
            type=m.group(1),
            calls_begin=int(m.group(2)), calls_draft=int(m.group(3)), calls_accept=int(m.group(4)),
            gen_drafts=int(m.group(5)), acc_drafts=int(m.group(6)),
            gen_tokens=int(m.group(7)), acc_tokens=int(m.group(8)),
        ))
    return stats


def summarize(run: Path):
    out = dict(run=str(run))
    score = load_json(run / 'spec-score.json') or {}
    completion = load_json(run / 'completion.json') or {}
    timings = completion.get('timings') or score.get('engine') or {}
    out['task'] = score.get('task')
    for key in ('correct', 'format_ok', 'requested_size', 'actual_size', 'first_value_ok'):
        if key in score:
            out[key] = score[key]
    out['content_correct'] = score.get('content_correct')
    out['total'] = score.get('total')
    out['stop_type'] = score.get('stop_type')
    out['text_preview'] = (score.get('text') or '')[:180]
    out['prompt_n'] = timings.get('prompt_n')
    out['predicted_n'] = timings.get('predicted_n')
    out['prompt_ms'] = timings.get('prompt_ms')
    out['predicted_ms'] = timings.get('predicted_ms')
    out['prompt_per_second'] = timings.get('prompt_per_second')
    out['predicted_per_second'] = timings.get('predicted_per_second')
    out['draft_n'] = timings.get('draft_n')
    out['draft_n_accepted'] = timings.get('draft_n_accepted')
    out['wall_s'] = score.get('wall_s')
    out['first_token_s'] = score.get('first_token_s')
    out['spec_stats'] = parse_spec_stats(run / 'server.log')
    cmd = ''
    try:
        cmd = (run / 'command.sh').read_text(encoding='utf-8', errors='replace')
    except Exception:
        pass
    out['command'] = cmd.strip()
    m = re.search(r'--spec-type (\S+)', cmd)
    out['spec_type'] = m.group(1) if m else None

    prefill_bytes = 0
    prefill_events = 0
    decode_bytes = 0
    decode_events = 0
    decode_demand = 0
    decode_vram_hits = 0
    decode_cache_hits = 0
    decode_wait_io_us = 0.0
    other_place = 0
    decode_tokens = set()
    for line in open(run / 'telemetry.jsonl', encoding='utf-8', errors='replace') if (run / 'telemetry.jsonl').exists() else []:
        try:
            ev = json.loads(line)
        except Exception:
            continue
        kind = ev.get('ev')
        if kind == 'ssd.prefill.layer':
            prefill_bytes += int(ev.get('read_bytes', 0))
            prefill_events += 1
        elif kind == 'ssd.place.layer':
            if ev.get('decode'):
                decode_bytes += int(ev.get('read_bytes', 0))
                decode_demand += int(ev.get('demand_bytes', 0))
                decode_vram_hits += int(ev.get('vram_hits', 0))
                decode_cache_hits += int(ev.get('cache_hits', 0))
                decode_wait_io_us += float(ev.get('wait_io_us', 0))
                decode_events += 1
                if ev.get('token') is not None:
                    decode_tokens.add(int(ev['token']))
            else:
                other_place += 1
    out['prefill_read_bytes'] = prefill_bytes
    out['prefill_events'] = prefill_events
    out['decode_read_bytes'] = decode_bytes
    out['decode_events'] = decode_events
    out['decode_demand_bytes'] = decode_demand
    out['decode_vram_hits'] = decode_vram_hits
    out['decode_cache_hits'] = decode_cache_hits
    out['other_place_events'] = other_place
    out['decode_tokens_seen'] = len(decode_tokens)
    if decode_bytes and out['predicted_n']:
        out['decode_gb_per_token'] = round(decode_bytes / 1e9 / out['predicted_n'], 4)
    if decode_bytes and timings.get('predicted_ms'):
        out['decode_effective_gbps'] = round(decode_bytes / 1e9 / (timings['predicted_ms'] / 1000), 3)
    # prefetch accounting: ssd.place.layer read_bytes is demand only; the prefetch reader threads
    # keep their own reader_bytes in [ssd_cpu_sink_prefetch]. total = demand + prefetch.
    log_text = ''
    try:
        log_text = (run / 'server.log').read_text(encoding='utf-8', errors='replace')
    except Exception:
        pass
    def _kv_line(marker, contains=''):
        lines = [l for l in log_text.splitlines() if marker in l and contains in l]
        if not lines:
            return {}
        data = {}
        for k, v in re.findall(r'(\w+)=([^\s]+)', lines[-1]):
            try:
                data[k] = int(v)
            except ValueError:
                try:
                    data[k] = float(v)
                except ValueError:
                    data[k] = v
        return data
    pref = _kv_line('[ssd_cpu_sink_prefetch]', 'reason=destroy') or _kv_line('[ssd_cpu_sink_prefetch]')
    cache = _kv_line('[ssd_cpu_sink_cache]', 'before_destroy')
    pref_bytes = int(pref.get('reader_bytes', 0))
    issued = int(pref.get('issued', 0))
    predicted = int(pref.get('predicted', 0))
    ready = int(pref.get('ready', 0))
    out['prefetch_present'] = bool(pref)
    out['prefetch_topk'] = pref.get('topk')
    out['prefetch_predicted'] = predicted if pref else 0
    out['prefetch_skip_vram'] = pref.get('skip_vram')
    out['prefetch_skip_cached'] = pref.get('skip_cached')
    out['prefetch_no_slot'] = pref.get('no_slot')
    out['prefetch_issued'] = issued
    out['prefetch_ready'] = ready
    out['prefetch_cancelled'] = pref.get('cancelled')
    out['prefetch_failed'] = pref.get('failed')
    out['prefetch_carried'] = pref.get('carried')
    out['prefetch_activated'] = pref.get('activated')
    out['prefetch_hits'] = pref.get('hits')
    out['prefetch_unused'] = pref.get('unused')
    out['prefetch_declined'] = pref.get('declined')
    out['prefetch_reader_bytes'] = pref_bytes
    # Earlier logs report completed jobs, not whether a selected expert had
    # finished before its router ran. Leave timing and missing read totals unknown.
    timely, useful = pref.get('timely'), pref.get('useful')
    out['prefetch_useful'] = useful
    out['prefetch_timely'] = timely
    out['prefetch_timely_share'] = round(timely / useful, 5) if timely is not None and useful else None
    out['prefetch_useful_per_issue'] = round(useful / issued, 5) if useful is not None and issued else None
    ahead = _kv_line('[ssd_cpu_prefill_lookahead]', 'reason=destroy ')
    settings = (run / 'settings.ssd').read_text() if (run / 'settings.ssd').is_file() else ''
    disabled = re.search(r'^prefill\.lookahead\s*=\s*0\s*$', settings, re.M)
    ahead_bytes = ahead.get('reader_bytes', 0 if disabled and not ahead else None)
    out['lookahead_reader_bytes'] = ahead_bytes
    out['lookahead_used_bytes'] = ahead.get('used_bytes')
    out['lookahead_used'] = ahead.get('used')
    out['lookahead_landed'] = ahead.get('read')
    out['prefill_total_read_bytes'] = prefill_bytes + ahead_bytes if ahead_bytes is not None else None
    pref_closed = _kv_line('[ssd_cpu_sink_prefetch]', 'reason=destroy ')
    if ahead_bytes is not None and ('reader_bytes' in pref_closed or
                                    re.search(r'^prefetch\.depth\s*=\s*0\s*$', settings, re.M)):
        out['expert_total_read_bytes'] = prefill_bytes + ahead_bytes + decode_bytes + pref_bytes
    out['prefetch_ready_rate'] = round(ready / issued, 4) if issued else None
    out['prefetch_hit_rate_issued'] = round(int(pref.get('hits', 0)) / issued, 4) if issued else None
    out['prefetch_no_slot_rate'] = round(int(pref.get('no_slot', 0)) / predicted, 4) if predicted else None
    out['prefetch_reader_busy_s'] = round(float(pref.get('reader_busy_us', 0)) / 1e6, 2) if pref else 0.0
    out['prefetch_spill_s'] = round(float(pref.get('spill_us', 0)) / 1e6, 3) if pref else 0.0
    out['prefetch_window_p50_ms'] = round(float(pref.get('window_us_p50', 0)) / 1e3, 2) if pref else None
    out['decode_total_read_bytes'] = decode_bytes + pref_bytes
    out['decode_total_gb_per_token'] = round((decode_bytes + pref_bytes) / 1e9 / out['predicted_n'], 4) if out['predicted_n'] else None
    out['prefetch_amplification'] = round((decode_bytes + pref_bytes) / decode_bytes, 3) if decode_bytes else None
    out['decode_wait_io_s'] = round(decode_wait_io_us / 1e6, 2)
    out['decode_wait_io_ms_per_token'] = round(decode_wait_io_us / 1e3 / out['predicted_n'], 1) if out['predicted_n'] else None
    if cache:
        out['ram_cache_hits'] = cache.get('hits')
        out['ram_cache_misses'] = cache.get('misses')
        out['ram_cache_admitted_gb'] = round(int(cache.get('admitted_bytes', 0)) / 1e9, 2)
        out['ram_cache_evictions'] = cache.get('evictions')
        out['ram_cache_pressure_stops'] = cache.get('pressure_stops')
        out['ram_cache_prefill_hits'] = cache.get('prefill_hits')
        out['ram_cache_prefill_hit_gb'] = round(int(cache.get('prefill_hit_bytes', 0)) / 1e9, 2)
    # memory / gpu summary
    try:
        ts = [l.split() for l in open(run / 'resources.tsv') if l.strip()]
        if ts:
            out['mem_available_min_gib'] = round(min(int(r[1]) for r in ts) / 1024 / 1024, 2)
            out['vmhwm_max_gib'] = round(max(int(r[4]) for r in ts) / 1024 / 1024, 2)
            io_vals = [int(r[6]) for r in ts if len(r) >= 7 and r[6].isdigit()]
            if io_vals:
                out['proc_io_read_gb'] = round((max(io_vals) - min(io_vals)) / 1e9, 2)
                if 'expert_total_read_bytes' in out:
                    out['proc_io_minus_expert_gb'] = round((max(io_vals) - min(io_vals) - out['expert_total_read_bytes']) / 1e9, 3)
                # Retain the legacy gap (before adding prefill lookahead) for old reports.
                out['proc_io_minus_telemetry_gb'] = round(((max(io_vals) - min(io_vals)) -
                        (prefill_bytes + decode_bytes + pref_bytes)) / 1e9, 2)
    except Exception:
        pass
    try:
        rows = []
        for line in (run / 'gpu.csv').read_text(encoding='utf-8', errors='replace').splitlines()[1:]:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                used = parts[1].removesuffix(' MiB').strip()
                if used.isdigit():
                    rows.append(int(used))
        if rows:
            out['gpu_used_peak_mib'] = max(rows)
    except Exception:
        pass
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = summarize(args.run)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.out:
        args.out.write_text(text, encoding='utf-8')
    print(text)
