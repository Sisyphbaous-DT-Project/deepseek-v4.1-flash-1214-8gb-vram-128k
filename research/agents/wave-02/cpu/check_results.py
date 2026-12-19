import csv
import math
import statistics
import sys
from collections import defaultdict

COUNTS = (1, 4, 8, 16)
WORK = {"read_avx2": (192 * 1024**2, "GB/s"),
        **{key: (2048 * 16 * 256, "Gelem/s") for key in
           ("iq1_avx2", "iq1_vnni512", "iq2_avx2", "iq2_vnni512")}}


def verify(path):
    groups = defaultdict(list)
    with (sys.stdin if path == "-" else open(path, newline="", encoding="utf-8")) as file:
        for row in csv.DictReader(file):
            name, threads = row["kernel"], int(row["threads"])
            work, unit = WORK[name]
            repetitions, wall, rate = int(row["sweeps"]), float(row["wall_s"]), float(row["rate"])
            assert row["unit"] == unit and 1 <= repetitions <= 128 and wall >= 0.020
            assert math.isclose(rate, work * repetitions / wall / 1e9, rel_tol=2e-5)
            groups[name, threads].append((int(row["sample"]), rate))
    assert set(groups) == {(name, n) for name in WORK for n in COUNTS}, "missing benchmark rows or extra thread counts"
    for name in WORK:
        for n in COUNTS:
            rows = groups[name, n]
            assert sorted(i for i, _ in rows) == [1, 2, 3], "expected exactly three samples"
            rates = [r for _, r in rows]
            print(f"{name:14s} {n:2d} {statistics.median(rates):8.3f} [{min(rates):.3f}, {max(rates):.3f}] {WORK[name][1]}")


if __name__ == "__main__":
    verify(sys.argv[1])
