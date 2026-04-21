"""Consolidate determinism shards + compute determinism statistics.

Produces two reports:
  - determinism_results.json: all runs (DPM large + DPM/Summ-only small)
  - determinism_stats.json: per (case, condition) uniqueness + edit-distance stats

We compute edit distance on the surface_preview (200 chars) since full surfaces
aren't stored, and separately report chars_mean for context.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARD_DIR = ROOT / "pilot" / "stage6" / "det_shards"
RESULTS = ROOT / "pilot" / "stage6" / "determinism_results.json"
STATS = ROOT / "pilot" / "stage6" / "determinism_stats.json"


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(cur[j-1] + 1, prev[j] + 1,
                         prev[j-1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


def main():
    # Load existing DPM-large runs
    existing = {"meta": {}, "runs": []}
    if RESULTS.exists():
        existing = json.load(open(RESULTS))

    # Keep only DPM large-case runs from existing (avoid duplicates)
    base_runs = [r for r in existing.get("runs", [])
                 if r.get("case_set") in ("large", None) and r["condition"] == "DPM"
                 and r["case_id"] in ("loan_L01", "claim_C01", "loan_L04")]
    for r in base_runs:
        r.setdefault("case_set", "large")

    # Load shard records (small-case DPM + Summ-only)
    shard_runs = []
    for p in sorted(SHARD_DIR.glob("*.json")):
        shard_runs.append(json.load(open(p)))

    all_runs = base_runs + shard_runs

    # Group by (case_id, condition, case_set)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in all_runs:
        key = (r["case_id"], r["condition"], r.get("case_set", "large"))
        groups[key].append(r)

    summary = []
    for (cid, cond, cs), group in sorted(groups.items()):
        if not group:
            continue
        hashes = [r["sha256"] for r in group]
        surfaces = [r["surface_preview"] for r in group]
        unique = len(set(hashes))
        n = len(group)
        dists = []
        for i in range(len(surfaces)):
            for j in range(i + 1, len(surfaces)):
                d = edit_distance(surfaces[i], surfaces[j])
                denom = max(1, max(len(surfaces[i]), len(surfaces[j])))
                dists.append(d / denom)
        chars_mean = sum(r["chars"] for r in group) / n
        summary.append({
            "case_id": cid,
            "condition": cond,
            "case_set": cs,
            "n_replays": n,
            "unique_hashes": unique,
            "unique_hash_fraction": unique / n,
            "mean_normalized_edit_distance_preview": sum(dists) / len(dists) if dists else 0.0,
            "max_normalized_edit_distance_preview": max(dists) if dists else 0.0,
            "chars_mean": chars_mean,
        })

    # Write consolidated results
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump({
            "meta": {
                "note": "DPM runs on large cases (loan_L01, claim_C01, loan_L04) and "
                        "DPM+Summ-only runs on small cases (loan_001, claim_001). "
                        "Small cases use Stage-1 budget (1600 chars); large cases use "
                        "Stage-2 moderate budget (5352 chars).",
                "model": "claude-haiku-4-5-20251001",
                "temperature": 0.0,
            },
            "runs": all_runs,
        }, f, indent=2)

    # Write summary
    with open(STATS, "w") as f:
        json.dump({"summary": summary}, f, indent=2)

    # Pretty print
    print(f"{'case':<12} {'cond':<10} {'set':<6} {'n':>3} "
          f"{'unique':>8} {'mean_ed':>9} {'max_ed':>8} {'chars':>8}")
    print("-" * 72)
    for s in summary:
        print(f"{s['case_id']:<12} {s['condition']:<10} {s['case_set']:<6} "
              f"{s['n_replays']:>3} {s['unique_hashes']:>3}/{s['n_replays']:<2}   "
              f"{s['mean_normalized_edit_distance_preview']:>8.4f}  "
              f"{s['max_normalized_edit_distance_preview']:>7.4f} "
              f"{s['chars_mean']:>8.0f}")


if __name__ == "__main__":
    main()
