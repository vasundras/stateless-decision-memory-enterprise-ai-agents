"""Generate the four figures for Paper 2.

Outputs (PNG, 300 dpi) into pilot/stage6/figures/:
  fig1_dpm_vs_summ_budgets.png   - FRP/RCS/EDA/CRR by budget, DPM vs Summ-only
  fig2_determinism_drift.png      - Byte-level drift: DPM large, DPM small, Summ small
  fig3_compression_scaling.png    - DPM advantage (ΔFRP, ΔRCS) vs compression ratio
  fig4_enterprise_properties.png  - Qualitative table: four enterprise properties

All figures use matplotlib defaults + muted seaborn palette; no emoji, no em-dash
text inside figures.
"""
from __future__ import annotations
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE6 = ROOT / "pilot" / "stage6"
FIGDIR = STAGE6 / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

COLORS = {"DPM": "#3b6aa0", "Summ-only": "#c97a4a"}


def load_dpm_full():
    return json.load(open(STAGE6 / "dpm_full_results.json"))["results"]


def load_dpm_stats():
    return json.load(open(STAGE6 / "dpm_full_stats.json"))["comparisons"]


def load_det_stats():
    return json.load(open(STAGE6 / "determinism_stats.json"))["summary"]


def fig1():
    """Four-axis bar chart, DPM vs Summ-only, grouped by budget."""
    stats = load_dpm_stats()
    budgets = ["tight", "moderate", "loose"]
    metrics = ["FRP", "RCS", "EDA", "CRR"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    x = np.arange(len(budgets))
    width = 0.36

    for ax, metric in zip(axes, metrics):
        dpm_m, summ_m, ci = [], [], []
        for b in budgets:
            rec = next(r for r in stats if r["budget"] == b and r["metric"] == metric)
            dpm_m.append(rec["mean_dpm"])
            summ_m.append(rec["mean_summ"])
            ci.append(rec["ci95"])
        b1 = ax.bar(x - width/2, dpm_m, width, label="DPM", color=COLORS["DPM"])
        b2 = ax.bar(x + width/2, summ_m, width, label="Summ-only", color=COLORS["Summ-only"])
        # Annotate with p-value if significant
        for i, b in enumerate(budgets):
            rec = next(r for r in stats if r["budget"] == b and r["metric"] == metric)
            p = rec["perm_p"]
            mark = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            if mark:
                top = max(dpm_m[i], summ_m[i]) + 0.05
                ax.text(x[i], top, mark, ha="center", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(budgets, rotation=0)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric, fontsize=11)
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("score (0-1)")
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle("DPM vs Summ-only across four axes, three memory budgets (n=10 cases)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_dpm_vs_summ_budgets.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("fig1 saved")


def fig2():
    """Hash uniqueness + mean edit distance grid."""
    det = load_det_stats()
    # Build two subgroups: large-case DPM; small-case (DPM + Summ)
    large = [r for r in det if r["case_set"] == "large"]
    small = [r for r in det if r["case_set"] == "small"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Left: unique hash fraction
    ax = axes[0]
    labels, vals, colors = [], [], []
    for r in large:
        labels.append(f"{r['case_id']}\n(DPM·large)")
        vals.append(r["unique_hash_fraction"])
        colors.append(COLORS["DPM"])
    for r in small:
        labels.append(f"{r['case_id']}\n({r['condition']}·small)")
        vals.append(r["unique_hash_fraction"])
        colors.append(COLORS[r["condition"]])
    xs = np.arange(len(labels))
    ax.bar(xs, vals, color=colors)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("unique-hash fraction (10 replays)")
    ax.set_title("Byte-hash uniqueness: no replay collapses to identical bytes")
    ax.grid(axis="y", alpha=0.3)

    # Right: mean normalized edit distance on 200-char preview
    ax = axes[1]
    labels, vals, colors = [], [], []
    for r in large:
        labels.append(f"{r['case_id']}\n(DPM·large)")
        vals.append(r["mean_normalized_edit_distance_preview"])
        colors.append(COLORS["DPM"])
    for r in small:
        labels.append(f"{r['case_id']}\n({r['condition']}·small)")
        vals.append(r["mean_normalized_edit_distance_preview"])
        colors.append(COLORS[r["condition"]])
    xs = np.arange(len(labels))
    ax.bar(xs, vals, color=colors)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("mean normalized edit distance (preview, 200 chars)")
    ax.set_title("Semantic drift on 200-char preview: small-case DPM and Summ diverge")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Experiment 2: API-level nondeterminism at temperature=0 (all conditions)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_determinism_drift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("fig2 saved")


def fig3():
    """Compression-ratio scaling: DPM advantage grows as budget binds."""
    # Compression ratio = trajectory_chars / budget_chars (approx)
    dpm_full = load_dpm_full()
    # All trajectories are ~27k chars for large cases
    # Compute compression ratio per budget using mean trajectory length
    traj_lens = [r["trajectory_chars"] for r in dpm_full if r.get("trajectory_chars")]
    if not traj_lens:
        # fallback
        traj_mean = 27000
    else:
        traj_mean = sum(traj_lens) / len(traj_lens)

    budgets = {"tight": 1338, "moderate": 5352, "loose": 13381}
    ratios = {b: traj_mean / budgets[b] for b in budgets}

    stats = load_dpm_stats()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    metrics = ["FRP", "RCS", "EDA", "CRR"]
    markers = {"FRP": "o", "RCS": "s", "EDA": "^", "CRR": "D"}

    for m in metrics:
        xs, ys, lows, highs = [], [], [], []
        for b in ("tight", "moderate", "loose"):
            rec = next(r for r in stats if r["budget"] == b and r["metric"] == m)
            xs.append(ratios[b])
            ys.append(rec["mean_delta"])
            lows.append(rec["mean_delta"] - rec["ci95"][0])
            highs.append(rec["ci95"][1] - rec["mean_delta"])
        ax.errorbar(xs, ys, yerr=[lows, highs], marker=markers[m], capsize=3,
                    label=m, linewidth=1.5, markersize=6)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("compression ratio (trajectory chars / memory budget)")
    ax.set_ylabel("mean delta (DPM minus Summ-only)")
    ax.set_title("DPM advantage scales with compression ratio (95% paired-bootstrap CI)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_compression_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("fig3 saved")


def fig4():
    """Qualitative table of four enterprise properties, DPM vs Summ-only vs SAM vs VM."""
    rows = [
        ("property", "DPM", "Summ-only", "SAM", "VM"),
        ("Append-only event log",       "yes", "no",  "no",  "partial"),
        ("Stateless projection",        "yes", "no",  "no",  "no"),
        ("Audit-ready rationale trail", "yes", "no",  "partial", "partial"),
        ("Replay from log alone",       "yes", "no",  "no",  "no"),
        ("Multi-tenant isolation",      "yes", "shared-state", "shared-state", "shared-state"),
        ("Per-event provenance",        "yes", "lossy", "lossy", "lossy"),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.axis("off")
    tbl = ax.table(cellText=rows, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)
    # header row styling
    for j in range(len(rows[0])):
        tbl[(0, j)].set_text_props(weight="bold")
        tbl[(0, j)].set_facecolor("#eaeaea")
    # color yes cells
    for i, row in enumerate(rows[1:], start=1):
        for j, cell_text in enumerate(row):
            if j == 0:
                continue
            if cell_text == "yes":
                tbl[(i, j)].set_facecolor("#d9ead9")
            elif cell_text in ("no", "shared-state"):
                tbl[(i, j)].set_facecolor("#f6d7d7")
            elif cell_text in ("partial", "lossy"):
                tbl[(i, j)].set_facecolor("#fdf2cf")
    ax.set_title("Enterprise properties supported by each memory architecture", fontsize=11)
    fig.savefig(FIGDIR / "fig4_enterprise_properties.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("fig4 saved")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
