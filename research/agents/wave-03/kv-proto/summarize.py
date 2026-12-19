import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
groups = defaultdict(list)
fields = ('prepare_us', 'attention_us', 'e2e_us')
bytes_fields = ('copy_read_B', 'copy_write_B', 'kv_attention_logical_read_B', 'row_map_B', 'prebuilt_copy_B_per_direction')
cases = {'sparse64k': (256, 65536, 64, 24), 'sparse128k': (256, 131072, 64, 24), 'dense640_h1': (128, 512, 1, 48)}
paths = ('concat', 'direct', 'gather')
expected = {(case, path) for case in cases for path in paths}|{('dense640_h1', 'reused_concat')}
with (root/'samples.csv').open(newline='') as f:
    for row in csv.DictReader(f):
        raw, comp, heads, _ = cases[row['scenario']]
        assert tuple(int(row[k]) for k in ('raw_view_rows', 'comp_view_rows', 'heads', 'live')) == (raw, comp, heads, 640)
        p = row['path']
        copy = {'concat': (raw+comp)*1024, 'gather': 640*1024}.get(p, 0)
        assert tuple(int(row[k]) for k in bytes_fields) == (copy, copy, 2*640*1024, 640*8, (raw+comp)*1024 if p == 'reused_concat' else 0)
        assert all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in fields)
        assert abs(float(row['e2e_us']) - sum(float(row[k]) for k in fields[:2])) < 0.002
        groups[row['scenario'], p].append(row)
assert set(groups) == expected
validated = set()
usage = None
for line in (root/'validation.tsv').read_text().splitlines():
    data = line.split('\t')
    if data[0] == 'validate':
        _, case, path, live, l, v, c_l, c_v, bits = data
        assert int(live) == 640 and 0 <= float(l) <= 2e-5 and 0 <= float(v) <= 2e-6
        assert float(c_l) == 0 and float(c_v) == 0 and bits == '1' and (case, path) not in validated
        validated.add((case, path))
    if data[0] == 'usage':
        usage = dict(zip(data[1::2], data[2::2]))
assert validated == expected
assert usage and 0 < float(usage['cpu_s']) < 20 and 0 < int(usage['maxrss_KiB']) < 512*1024

with (root/'summary.csv').open('w', newline='') as f:
    out = csv.writer(f, lineterminator='\n')
    out.writerow(['scenario', 'path', 'n', *bytes_fields, *[f'{k[:-3]}_{p}_us' for k in fields for p in ('min', 'p50', 'p95', 'max')]])
    for case, path in sorted(groups):
        rows = groups[case, path]
        n = cases[case][3]
        assert sorted(int(r['rep']) for r in rows) == list(range(n))
        ns = 4 if case == 'dense640_h1' else 3
        assert sorted(int(r['slot']) for r in rows) == [i for i in range(ns) for _ in range(n//ns)]
        fmt = []
        for k in fields:
            a = sorted(float(r[k]) for r in rows)
            fmt.extend(f'{v:.3f}' for v in (a[0], median(a), a[math.ceil(n*0.95)-1], a[-1]))
        out.writerow([case, path, n, *[rows[0][k] for k in bytes_fields], *fmt])
print(f'PASS {sum(map(len, groups.values()))} timing samples, {len(validated)} parity checks; bench CPU={usage["cpu_s"]} s RSS={usage["maxrss_KiB"]} KiB')
