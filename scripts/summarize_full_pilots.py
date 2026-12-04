#!/usr/bin/env python
"""Summarize the full-finetuning pilot sweep (slurm/run_full_pilot_sweep.sh).

    python scripts/summarize_full_pilots.py <models>/full_pilot_sweep

Reads <sweep>/<pilot>/epoch_log.csv (one row per 25-step pilot "epoch", validated on
the same fixed val subset for every pilot) and writes:
  summary.tsv  per pilot x checkpoint: optimizer step, val loss and its parts, train loss
  summary.png  val loss / val BCE / val trajectory r against optimizer step
Also prints the per-micro-batch time from each pilot's training_log.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

STEPS_PER_EPOCH = 25
# Fixed colour + marker per pilot (never by rank), so a partial sweep keeps its colours.
STYLE = {
    "full_lr2e-5":        ("#257de0", "o", "full 2e-5"),
    "lora_ref":           ("#f47230", "s", "LoRA 1e-4"),
    "full_lr5e-5":        ("#00b894", "^", "full 5e-5"),
    "full_lr2e-5_head10": ("#f2a600", "D", "full 2e-5, heads x10"),
    "full_lr1e-5":        ("#ee7fac", "v", "full 1e-5"),
    "full_lr5e-5_head4":  ("#008a17", "P", "full 5e-5, heads x4"),
}
COLS = ["val_loss", "val_bce_loss", "val_trajectory_corr", "val_tissue_contrast_loss",
        "val_delta_loss", "train_loss", "learning_rate"]
PANELS = [("val_loss", "Val loss"), ("val_bce_loss", "Val BCE"),
          ("val_trajectory_corr", "Val traj. r")]


def main(sweep: Path) -> None:
    rows = []
    for name in STYLE:
        f = sweep / name / "epoch_log.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f).drop_duplicates("epoch", keep="last").sort_values("epoch")
        df = df[[c for c in ["epoch", *COLS] if c in df.columns]].copy()
        df.insert(0, "pilot", name)
        df.insert(2, "step", df["epoch"] * STEPS_PER_EPOCH)
        rows.append(df)
        tl = sweep / name / "training_log.csv"
        if tl.exists():
            t = pd.read_csv(tl)
            if "avg_batch_time_s" in t and len(t) > 2:
                print(f"{name:20s} median batch_time {t['avg_batch_time_s'].iloc[2:].median():.2f} s")
    if not rows:
        print("no pilot results yet")
        return
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(sweep / "summary.tsv", sep="\t", index=False, float_format="%.5g")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(res.drop(columns=["learning_rate"], errors="ignore").to_string(index=False))

    plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(9.5, 3.0), constrained_layout=True)
    for ax, (col, label) in zip(axes, PANELS):
        for name, (color, marker, _) in STYLE.items():
            d = res[res["pilot"] == name]
            if col in d and d[col].notna().any():
                ax.plot(d["step"], d[col], color=color, marker=marker, lw=2, ms=6,
                        markeredgecolor="white", markeredgewidth=1)
        ax.set_title(label)
        ax.set_xlabel("Step")
        ax.set_xticks([25, 50, 75, 100])
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    present = [n for n in STYLE if n in set(res["pilot"])]
    handles = [plt.Line2D([], [], color=STYLE[n][0], marker=STYLE[n][1], lw=2, ms=6,
                          markeredgecolor="white") for n in present]
    fig.legend(handles, [STYLE[n][2] for n in present], loc="outside right center", frameon=False)
    fig.savefig(sweep / "summary.png", dpi=200)
    print(f"wrote {sweep / 'summary.tsv'} and {sweep / 'summary.png'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
