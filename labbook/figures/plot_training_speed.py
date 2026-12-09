import sys

import matplotlib.pyplot as plt

runs = [  # label, s/step, steps per epoch, GPU GB
    ("a  grad checkpointing, 4 users", 6.04, 15787, 7.45),
    ("b  no checkpointing, 4 users", 4.44, 15787, 23.07),
    ("c  no checkpointing, 8 users", 7.61, 15787, 44.26),
    ("tok  no checkpointing, 4,096 tokens", 4.53, 10513, 22.79),
]
hours = [s * n / 3600 for _, s, n, _ in runs]
mem = [m for *_, m in runs]
labels = [r[0] for r in runs][::-1]
hours, mem = hours[::-1], mem[::-1]
blue, ink, ink2, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": grid,
        "text.color": ink,
        "xtick.color": ink2,
        "ytick.color": ink,
    }
)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
for a, vals, title, fmt in [
    (ax[0], hours, "Time for one epoch (h)", "{:.1f} h"),
    (ax[1], mem, "GPU memory (GB)", "{:.1f} GB"),
]:
    bars = a.barh(labels, vals, color=blue, height=0.55)
    for b, v in zip(bars, vals, strict=True):
        a.text(
            v + max(vals) * 0.02,
            b.get_y() + b.get_height() / 2,
            fmt.format(v),
            va="center",
            color=ink,
            fontsize=9,
        )
    a.set_title(title, loc="left", fontsize=10, color=ink)
    a.set_xlim(0, max(vals) * 1.22)
    a.grid(axis="x", color=grid, lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.tick_params(axis="y", length=0)
fig.suptitle(
    "SmolLM2-135M on M4 Pro (MPS), 1024 tokens, 252,585 histories; 30-step benchmark, 2026-12-09",
    x=0.01,
    y=1.08,
    ha="left",
    fontsize=9,
    color=ink2,
)
fig.savefig(sys.argv[1], dpi=160, bbox_inches="tight", facecolor="white")
