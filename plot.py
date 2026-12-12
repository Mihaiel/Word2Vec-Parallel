# Draws the figures of the report with matplotlib.
#   pip install matplotlib
#   python3 plot.py          ->  figures/blazingtext.svg, figures/tradeoff.svg,
#                                figures/roofline.svg
#
# The numbers are typed in by hand from out/results.txt (median time and mean
# quality of the runs, the same as in the results table of the report)
# and from Figure 1 of the BlazingText paper (Gupta and Khare, 2017).

import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# same font as the report (Palatino), if it is installed
PALATINO = "/System/Library/Fonts/Palatino.ttc"
if os.path.exists(PALATINO):
    font_manager.fontManager.addfont(PALATINO)
    matplotlib.rcParams["font.family"] = "Palatino"
else:
    matplotlib.rcParams["font.family"] = "serif"

matplotlib.rcParams.update({
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "svg.fonttype": "path",      # text as outlines, so it looks the same everywhere
})

BLUE = "#0071E3"     # quality of B0
ORANGE = "#C2570C"   # lower quality than B0
GRAY = "#8E8E93"     # BlazingText

os.makedirs("figures", exist_ok=True)

# ---------------------------------------------------------------- BlazingText
# Million words per second of the median run on the server (out/results.txt):
# 9,386,508 words after subsampling x 5 epochs = 46.93 M words / training time.
# name, M words/s, word analogy (%), color
mine = [
    ("V3, 5 shared neg.", 68.01, 26.1, ORANGE),
    ("V4, small table", 33.03, 36.6, BLUE),
    ("V2", 26.03, 30.7, ORANGE),
    ("V1", 2.06, 34.3, ORANGE),
]

# skip-gram on 1 to 8 NVIDIA K80 GPUs, read from Figure 1 of the paper
gpus = [1, 2, 3, 4, 5, 6, 7, 8]
blazingtext = [2.1, 3.9, 5.85, 7.5, 9.2, 10.5, 11.7, 13.2]

fig, ax = plt.subplots(figsize=(7.0, 2.5))

ax.plot(gpus, blazingtext, color=GRAY, linewidth=1.6, marker="o", markersize=4, zorder=3)
ax.text(8.12, blazingtext[-1], f"BlazingText, 8 GPUs: {blazingtext[-1]:.1f}  (29.5 %)",
        color="#636366", va="center")
ax.text(1.08, blazingtext[0] + 7, f"BlazingText, 1 GPU: {blazingtext[0]:.1f}  (32.7 %)",
        color="#636366", va="bottom")

for name, speed, analogy, color in mine:
    ax.axhline(speed, color=color, linewidth=1.1, linestyle=(0, (3, 2)), zorder=2)
    ax.text(8.12, speed, f"{name}: {speed:.1f}  ({analogy:.1f} %)", color=color, va="center")

ax.set_xlim(1, 8)
ax.set_ylim(0, 75)
ax.set_xticks(gpus)
ax.set_xlabel("number of GPUs")
ax.set_ylabel("million words per second")
ax.grid(axis="y", color="#E5E5EA", linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("figures/blazingtext.svg", bbox_inches="tight")
print("saved figures/blazingtext.svg")


# ---------------------------------------------------------------- speed against quality
# name, speedup over B0 on the server, word analogy (%), color, label offset (points)
versions = [
    ("B0", 1.0, 36.96, "#636366", (5, 4)),
    ("V1", 21.2, 34.3, ORANGE, (-6, 0)),
    ("V2", 269, 30.7, ORANGE, (6, 0)),
    ("V2 + atomics", 233, 36.8, BLUE, (-4, 5)),
    ("V3, 15 neg.", 169, 34.4, ORANGE, (-6, 0)),
    ("V3, 10 neg.", 241, 32.7, ORANGE, (-6, 0)),
    ("V3, 5 neg.", 702, 26.1, ORANGE, (-6, 0)),
    ("V4", 309, 37.25, BLUE, (4, 4)),
    ("V4, small table", 341, 36.61, BLUE, (4, -4)),
]

fig, ax = plt.subplots(figsize=(3.45, 2.5))

# the quality of B0
ax.axhline(36.96, color="#8E8E93", linewidth=0.8, linestyle=(0, (4, 2)), zorder=1)
ax.text(4, 36.7, "quality of B0", color="#8E8E93", va="top")

# V3 with 15, 10 and 5 shared negatives, connected
v3 = [v for v in versions if v[0].startswith("V3")]
ax.plot([v[1] for v in v3], [v[2] for v in v3], color=ORANGE, linewidth=0.8,
        linestyle=":", zorder=2)

for name, speedup, analogy, color, (dx, dy) in versions:
    ax.plot(speedup, analogy, "o", color=color, markersize=4.5, zorder=3)
    ax.annotate(name, (speedup, analogy), xytext=(dx, dy), textcoords="offset points",
                color=color, ha="left" if dx > 0 else "right",
                va="center" if dy == 0 else "bottom" if dy > 0 else "top")

ax.set_xscale("log")
ax.set_xlim(0.7, 1500)
ax.set_ylim(24, 39.5)
ax.set_xticks([1, 10, 100, 1000])
ax.set_xticklabels(["1\u00d7", "10\u00d7", "100\u00d7", "1000\u00d7"])
ax.set_xlabel("speedup over B0 (log scale)")
ax.set_ylabel("word analogy (%)")
ax.grid(color="#E5E5EA", linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("figures/tradeoff.svg", bbox_inches="tight")
print("saved figures/tradeoff.svg")


# ---------------------------------------------------------------- roofline
# TITAN RTX: 4,608 FP32 cores x 2 FLOP (FMA) x 1.77 GHz boost, 672 GB/s DRAM
PEAK = 16.3e12      # FLOP/s
BANDWIDTH = 672e9   # byte/s
RIDGE = PEAK / BANDWIDTH

# One epoch (one kernel launch) measured with Nsight Compute at normal clocks:
#   ncu -k train_kernel --launch-count 1 --clock-control none --metrics
#   gpu__time_duration.sum, dram__bytes.sum, and the fadd, fmul, ffma instructions
# FLOPs = fadd + fmul + 2 x ffma
# name, fadd, fmul, ffma, DRAM bytes, time (s), color, label offset (points, None = no label)
profiles = [
    ("V2 + atomics", 86793861504, 44898575712, 144756689472, 141.76e9, 0.41416, BLUE, (6, -2)),
    ("V4, big table", 86793861504, 44898575712, 163677141120, 129.87e9, 0.32546, BLUE, None),
    ("V4", 86793856128, 44898572940, 163677131040, 125.29e9, 0.31184, BLUE, (6, 0)),
    ("V3, 5 shared neg.", 101214927072, 11112056672, 242959690112, 25.48e9, 0.13522, ORANGE, (6, 0)),
]

fig, ax = plt.subplots(figsize=(3.45, 2.6))

x = [0.5, RIDGE, 200]
roof = [min(PEAK, BANDWIDTH * i) / 1e12 for i in x]
ax.plot(x, roof, color="#1D1D1F", linewidth=1.2, zorder=2)
ax.text(180, PEAK / 1e12 * 0.8, "FP32 peak\n16.3 TFLOP/s", color="#1D1D1F", ha="right", va="top")
ax.axvline(RIDGE, color="#8E8E93", linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
ax.text(RIDGE * 1.08, 0.13, f"ridge {RIDGE:.0f} FLOP/byte", color="#8E8E93")

for name, fadd, fmul, ffma, dram, time, color, offset in profiles:
    flops = fadd + fmul + 2 * ffma
    intensity = flops / dram
    perf = flops / time / 1e12
    print(f"{name:18s} {intensity:5.2f} FLOP/byte  {perf:5.2f} TFLOP/s  {dram / time / 1e9:4.0f} GB/s")
    ax.plot(intensity, perf, "o", color=color, markersize=4.5, zorder=3)
    if offset is None:
        continue
    dx, dy = offset
    ax.annotate(name, (intensity, perf), xytext=(dx, dy), textcoords="offset points",
                color=color, ha="left" if dx > 0 else "right",
                va="center" if dy == 0 else "bottom" if dy > 0 else "top")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.5, 200)
ax.set_ylim(0.1, 40)
ax.set_xticks([1, 10, 100])
ax.set_xticklabels(["1", "10", "100"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel("operational intensity (FLOP per DRAM byte)")
ax.set_ylabel("performance (TFLOP/s)")
ax.grid(color="#E5E5EA", linewidth=0.6, which="major")
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.tight_layout()
# label along the memory roof, turned to the slope of the line on the page
import math
(x1, y1), (x2, y2) = ax.transData.transform([(1, BANDWIDTH / 1e12), (10, 10 * BANDWIDTH / 1e12)])
angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
ax.text(0.8, 0.8 * BANDWIDTH / 1e12 * 1.35, "DRAM 672 GB/s", rotation=angle,
        rotation_mode="anchor", color="#1D1D1F")
fig.savefig("figures/roofline.svg", bbox_inches="tight")
print("saved figures/roofline.svg")
