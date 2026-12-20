"""AP@0.5, recall and precision against the ViT window size, one panel per imgsz, from research/window/patch_size.csv (the window sweep (patch 14,
shipped box patches). Lines: raw RoPE positions with pad masking (window 24 = the trained window with masking). Markers: window 24 plain pad, window
24 sliding (results removed, skipped), window H/3 with interpolated positions. Band: +-0.015 around the AP of window 24 plain pad.

    python research/window/window_sweep_plot.py"""
import argparse, csv, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=os.path.join(ROOT, "research", "window", "patch_size.csv"))
ap.add_argument("--out", default=os.path.join(ROOT, "research", "window", "window_sweep.png"))
a = ap.parse_args()

METRICS = [("ap50", "AP@0.5", "#257de0"), ("recall", "Recall", "#f47230"), ("precision", "Precision", "#00b894")]
REFS = [("", "w24, plain pad", "s"), ("_slide", "w24, sliding windows", "^"), (None, "H/3, interpolated RoPE", "X")]
INK, MUTED = "#1f1f1f", "#6b6b6b"


def num(v):
    try:
        return float(v)
    except ValueError:
        return v


RUNS = {row["run"]: {k: num(v) for k, v in row.items()} for row in csv.DictReader(open(a.csv))}


def load(size, suf):
    return RUNS.get(f"{size}_p14_-_shipped{suf}")


fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
YLIM = {420: (0.15, 0.9), 588: (0.66, 0.86)}
for ax, size in zip(axes, (420, 588)):
    H = size // 14
    line = []
    for w in range(8, H + 1):
        r = load(size, "_mask") if w == 24 else (load(size, f"_w{w}_raw_mask") or load(size, f"_w{w}_raw"))
        if r: line.append((w, r))
    base = load(size, "")
    ax.axhspan(base["ap50"] - 0.015, base["ap50"] + 0.015, color="#257de0", alpha=0.10, lw=0)
    if size == 420: ax.text(line[0][0], base["ap50"] + 0.017, "w24 pad AP ± 0.015", color=MUTED, fontsize=8, va="bottom")
    else: ax.text(H, base["ap50"] - 0.017, "w24 pad AP ± 0.015 ", color=MUTED, fontsize=8, va="top", ha="right")
    ax.set_ylim(*YLIM[size]); gap = 0.045 * (YLIM[size][1] - YLIM[size][0])
    ends = sorted(((line[-1][1][key], name) for key, name, _ in METRICS), reverse=True); placed = []
    for y, name in ends:
        placed.append((min(y, placed[-1][0] - gap) if placed else y, name))
    ypos = {n: y for y, n in placed}
    for key, name, col in METRICS:
        xs = [w for w, _ in line]; ys = [r[key] for _, r in line]
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=4, zorder=3)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(xs[-1] + 0.6, ypos[name]), textcoords="data", color=INK, fontsize=9, va="center")
        for suf, _, mk in REFS:
            r = load(size, suf if suf is not None else f"_w{H // 3}")
            w = 24 if suf is not None else H // 3
            if r is None: continue
            ax.scatter([w], [r[key]], marker=mk, s=70, facecolor="white", edgecolor=col, linewidth=1.6, zorder=4)
    ax.axvline(H, color=MUTED, lw=1, ls=":")
    ax.text(H, YLIM[size][0] + 0.02 * (YLIM[size][1] - YLIM[size][0]), f" global\n (w = H = {H})", color=MUTED, fontsize=8, ha="right" if H > 40 else "left")
    ax.set_title(f"imgsz {size} (H = {H})", color=INK, fontsize=11, loc="left")
    ax.set_xlabel("window size (tokens per side)", color=INK)
    ax.set_xticks([w for w, _ in line])
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xlim(line[0][0] - 1, H + 4)
axes[0].set_ylabel("COCO val2017, 300 images, person, score 0.5", color=INK)
handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=4, label=f"{n}: raw RoPE, pad masked") for _, n, c in METRICS]
handles += [plt.Line2D([], [], ls="", marker=mk, ms=8, mfc="white", mec=MUTED, mew=1.6, label=n) for _, n, mk in REFS]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.suptitle("SAM3 ViT window size, eager FP16, patch 14, shipped box patches", x=0.06, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0.1, 0.97, 0.95))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
fig.savefig(a.out, dpi=150, facecolor="white")
print(a.out)
