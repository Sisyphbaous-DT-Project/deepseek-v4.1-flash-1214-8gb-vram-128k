import csv
import math
import statistics
import sys
from collections import defaultdict

KEYS = {"IQ1_S": 50, "IQ2_XXS": 66, "Q5_K": 176, "Q6_K": 210, "Q8_0": 272}
THREADS = (1, 4, 8, 16)
ROWS, COLS = 65536, 4096


def verify(stream):
    grouped = defaultdict(list)
    sums = {}
    for r in csv.DictReader(stream):
        kernel, n, batch, sample = r['format'], int(r['threads']), int(r['batch']), int(r['sample'])
        assert n in THREADS and batch in (1, 4)
        assert int(r['rows']) == ROWS and int(r['cols']) == COLS
        size = int(r['weight_bytes'])
        assert size == ROWS * (COLS // 256) * KEYS[kernel] and size > 32 * 1024**2
        wall, rate, service = [float(r[key]) for key in ('wall_s', 'gelem_s', 'vectors_s')]
        assert wall > 0 and math.isclose(rate, ROWS * COLS * batch / wall / 1e9, rel_tol=1e-5)
        assert math.isclose(service, batch / wall, rel_tol=1e-5)
        assert math.isclose(float(r['weight_gb_s']), size / wall / 1e9, rel_tol=1e-5)
        checks = [int(s, 16) for s in r['checksums'].split(':')]
        assert len(checks) == batch and len(set(checks)) == batch
        for i, check in enumerate(checks):
            k = kernel, i
            assert sums.setdefault(k, check) == check, 'checksum changed across batches, samples, or thread counts'
        grouped[kernel, n, batch].append((sample, rate, service, wall))
    assert set(grouped) == {(k, n, b) for k in KEYS for n in THREADS for b in (1, 4)}, 'missing benchmark groups'
    print('format threads batch median_Gelem/s [min,max]  vectors/s  sweep_ms')
    for k in KEYS:
        for n in THREADS:
            for b in (1, 4):
                g = grouped[k, n, b]
                assert sorted(i for i, *_ in g) == [1, 2, 3]
                _, rates, service, times = zip(*g)
                print(f'{k:8s} {n:2d} {b:d} {statistics.median(rates):7.3f} [{min(rates):.3f},{max(rates):.3f}] '
                      f'{statistics.median(service):8.2f} {1000*statistics.median(times):7.3f}')


if __name__ == '__main__':
    with (sys.stdin if sys.argv[1] == '-' else open(sys.argv[1], newline='', encoding='utf-8')) as f:
        verify(f)
