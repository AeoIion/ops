"""Aggregate Ascend profile CSVs to find fusion targets.

Usage:
    python3 analyze_profile.py <prof_dir>
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path


def topk_by_total(rows, key, value, k=30):
    agg = defaultdict(lambda: [0, 0.0])  # [count, total_us]
    for r in rows:
        v = r.get(value, "").strip()
        if not v:
            continue
        try:
            t = float(v)
        except ValueError:
            continue
        agg[r[key]][0] += 1
        agg[r[key]][1] += t
    items = sorted(agg.items(), key=lambda x: -x[1][1])[:k]
    total = sum(t for _, t in agg.values())
    return items, total


def fmt(items, total, label):
    print(f"\n=== {label} (total={total/1000:.1f} ms across {len(items)} top entries) ===")
    print(f"{'#':<3} {'name':<55} {'count':>7} {'avg(us)':>10} {'total(ms)':>11} {'%':>6}")
    cum = 0.0
    for i, (name, (cnt, ttl)) in enumerate(items, 1):
        pct = ttl / total * 100 if total else 0
        cum += pct
        avg = ttl / cnt if cnt else 0
        print(f"{i:<3} {name[:55]:<55} {cnt:>7} {avg:>10.1f} {ttl/1000:>11.2f} {pct:>5.1f}%")
    print(f"  cumulative top-{len(items)}: {cum:.1f}%")


def main():
    prof = Path(sys.argv[1])
    op_csv = prof / "operator_details.csv"
    kn_csv = prof / "kernel_details.csv"

    with op_csv.open() as f:
        ops = list(csv.DictReader(f))
    items, total = topk_by_total(ops, "Name", "Device Self Duration(us)", k=25)
    fmt(items, total, "TOP 25 aten ops by Device Self Duration")

    with kn_csv.open() as f:
        kns = list(csv.DictReader(f))
    items, total = topk_by_total(kns, "Name", "Duration(us)", k=25)
    fmt(items, total, "TOP 25 NPU kernels by Duration")

    items, total = topk_by_total(kns, "Type", "Duration(us)", k=15)
    fmt(items, total, "TOP 15 kernel TYPES by Duration")


if __name__ == "__main__":
    main()
