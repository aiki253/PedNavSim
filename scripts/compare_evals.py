"""Compare two evaluation runs exactly, from their metrics.json.

Usage:
    uv run python scripts/compare_evals.py <run_a> <run_b> [--tol 1e-9]

<run_*> is an outputs/<timestamp>_evaluate/ directory or a metrics.json path.
Exit codes: 0 identical (within --tol), 1 different, 2 not comparable
(different episode counts — an unequal-condition comparison is refused).
"""

import argparse
import json
import sys
from pathlib import Path

SUMMARY_KEYS = (
    "success_rate", "collision_rate", "timeout_rate",
    "nav_time_mean", "path_len_mean", "intrusion_ratio_mean",
    "min_dist_mean", "reward_mean",
)
EXACT_KEYS = ("success", "collision", "timeout", "collision_cases", "timeout_cases")
FLOAT_LIST_KEYS = ("nav_times", "rewards", "path_lens", "intrusion_ratios", "min_dists")


def load(path):
    p = Path(path)
    if p.is_dir():
        p = p / "metrics.json"
    return json.loads(p.read_text()), p


def diff_float_list(a, b, tol):
    if len(a) != len(b):
        return f"length {len(a)} vs {len(b)}"
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b, strict=True)) if abs(x - y) > tol]
    if bad:
        i, x, y = bad[0]
        return f"{len(bad)} value(s) differ, first at [{i}]: {x} vs {y}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--tol", type=float, default=1e-9, help="absolute tolerance for floats")
    args = ap.parse_args()

    a, path_a = load(args.run_a)
    b, path_b = load(args.run_b)
    print(f"A: {path_a}\nB: {path_b}\n")

    if a["episodes"] != b["episodes"]:
        print(f"NOT COMPARABLE: episode counts differ ({a['episodes']} vs {b['episodes']}); "
              "rerun with equal conditions.")
        sys.exit(2)

    print(f"{'metric':<22}{'A':>12}{'B':>12}")
    for key in SUMMARY_KEYS:
        print(f"{key:<22}{a[key]:>12.4f}{b[key]:>12.4f}")

    diffs = []
    for key in EXACT_KEYS:
        if a[key] != b[key]:
            diffs.append(f"{key}: {a[key]} vs {b[key]}")
    for key in FLOAT_LIST_KEYS:
        d = diff_float_list(a[key], b[key], args.tol)
        if d:
            diffs.append(f"{key}: {d}")

    if diffs:
        print(f"\nDIFFERENT ({len(diffs)} field(s), tol={args.tol}):")
        for d in diffs:
            print(f"  - {d}")
        sys.exit(1)
    print(f"\nIDENTICAL over {a['episodes']} episodes (tol={args.tol})")


if __name__ == "__main__":
    main()
