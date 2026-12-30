"""Recompute the published walk/stop statistics without hardware or MuJoCo."""

import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
STARTS = set(product(range(1, 9), (-1, 0, 1)))


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def start(row):
    return int(row["seed_group"]), int(row["preload"])


def close(row, key, computed, decimals=2):
    tolerance = 0.5 * 10 ** (-decimals) + 1e-6
    assert abs(float(row[key]) - computed) <= tolerance, (row.get("cell"), key, computed)


def benchmark():
    cells = read("gait.csv")
    trials = defaultdict(list)
    for trial in read("trials.csv"):
        trials[trial["cell"]].append(trial)
    expected = {"".join(key) for key in product("FC", "ABO", "VWNLMXHU")}
    assert len(cells) == 48 and set(trials) == {g["cell"] for g in cells} == expected
    totals = Counter()
    for g in cells:
        key = g["cell"]
        runs = trials[key]
        assert set(map(start, runs)) == STARTS and len(runs) == int(g["total"]) == 24
        walk = [r for r in runs if r["walk_pass"] == "1"]
        stop = [r for r in runs if r["walk_stop_pass"] == "1"]
        assert all(r in walk and not r["flags"] for r in stop)
        assert all(bool(r["flags"]) == (r not in stop) for r in runs)
        assert all(float(r["walk_s"]) == 20.0 for r in walk)
        for prefix, passed in (("walk", walk), ("walk_stop", stop)):
            assert len(passed) == int(g[prefix + "_n"])
            close(g, prefix + "_median_cm_s", median(float(r["dx_cm"]) / 20 for r in passed))
        close(g, "walk_peak_Nm", max(float(r["walk_peak_Nm"]) for r in runs), 3)
        close(g, "max_window_rms_pass_Nm", max(float(r["max_window_rms_Nm"]) for r in stop), 3)
        for name in ("steps_per_s", "left_stride_mm", "right_stride_mm"):
            close(g, name, median(float(r[name]) for r in stop), 2 if name == "steps_per_s" else 1)
        if g["limit_Nm"] == "unclipped":
            assert not g["longest_clip_ms"] and not any(r["clip_ms"] for r in runs)
        else:
            close(g, "longest_clip_ms", max(float(r["clip_ms"]) for r in runs))
        full = len(stop) == 24
        clear = full and g["development_pass"] == g["development_total"] and g["extra_failure"] == "0"
        assert int(g["all_checks_pass"]) == int(clear)
        totals.update(walk=len(walk), stop=len(stop), full=full, clear=clear)
    assert totals == dict(walk=1144, stop=1135, full=34, clear=29)
    print("1,152 trials:", dict(totals))
    speeds = {}
    for cell in ("FAN", "FBN", "FON"):
        speeds[cell] = {start(r): float(r["dx_cm"]) / 20 for r in trials[cell]}
        print(cell, "cm/s:", round(median(speeds[cell].values()), 2))
    delta = median(speeds["FON"][k] - speeds["FBN"][k] for k in STARTS)
    assert round(delta, 2) == 4.16
    print("Paired long minus short, cm/s:", round(delta, 2))


def timing():
    pairs = read("transfer.csv")
    expected = {
        "tailless": (0, 0, 23, 0),
        "short": (0, 2, 21, 21),
        "long": (28, 19, 13, 41),
    }
    assert len(pairs) == 288
    for model, counts in expected.items():
        rows = [r for r in pairs if r["tail"] == model]
        assert len(rows) == 96
        assert {(int(r["timing_profile"]), start(r)) for r in rows} == set(product(range(1, 5), STARTS))
        passed = []
        for variant in ("baseline", "retuned"):
            speeds = []
            hits = 0
            ids = set()
            for index, r in enumerate(rows):
                ok = r[variant + "_pass"] == "1"
                speed = r[variant + "_pass_cm_s"]
                assert ok == bool(speed) == (not r[variant + "_flags"])
                hit = ok and 7.2 <= float(speed) <= 10.8
                assert int(hit) == int(r[variant + "_hit"])
                hits += hit
                if ok:
                    speeds.append(float(speed))
                    ids.add(index)
            passed.append(ids)
            print(model, variant, "passed:", len(ids), "on target:", hits,
                  "cm/s:", round(median(speeds), 2) if speeds else None)
        old, new = passed
        assert (len(old & new), len(old - new), len(new - old), hits) == counts


def prototype():
    samples = read("braking.csv")
    times = [float(r["from_zero_s"]) for r in samples]
    assert len(times) == 66 and all(b > a for a, b in zip(times, times[1:]))
    for target, pitch, rate in [(0, -3.63, 2.87), (0.24, -3.97, -32.71), (0.9, -24.13, -85.02)]:
        i = min(range(len(times)), key=lambda n: abs(times[n] - target))
        assert abs(times[i] - target) < 0.001
        close(samples[i], "pitch_deg", pitch)
        close(samples[i], "pitch_rate_deg_s", rate)
        print("Prototype t, pitch, rate:", times[i], pitch, rate)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks.")
    benchmark()
    timing()
    prototype()
