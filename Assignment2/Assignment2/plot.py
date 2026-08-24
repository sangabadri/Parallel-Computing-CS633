#!/usr/bin/env python3

import sys
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

csv_file = sys.argv[1] if len(sys.argv) > 1 else "timing_data.csv"

if not os.path.exists(csv_file):
    print("CSV not found")
    sys.exit(1)

df = pd.read_csv(csv_file)

P_VALUES = [32, 48, 64, 96]
NX_VALUES = [120, 240]

colors = {120: "#4e79a7", 240: "#e15759"}

fig, ax = plt.subplots(figsize=(10, 5))

for i, nx in enumerate(NX_VALUES):
    data = []

    for P in P_VALUES:
        vals = df[(df["P"] == P) & (df["nx"] == nx)]["time"].values
        data.append(vals)

    pos = [p + i * 0.3 for p in range(len(P_VALUES))]

    bp = ax.boxplot(
        data, positions=pos, widths=0.25, patch_artist=True, manage_ticks=False
    )

    for box in bp["boxes"]:
        box.set_facecolor(colors[nx])
        box.set_alpha(0.7)

    for x, vals in zip(pos, data):
        ax.scatter([x] * len(vals), vals, alpha=0.6, s=20)

ax.set_xticks([p + 0.15 for p in range(len(P_VALUES))])
ax.set_xticklabels([f"P={p}" for p in P_VALUES])

ax.set_xlabel("Processes (P)")
ax.set_ylabel("Time (s)")
ax.set_title("MPI Scaling Plot")

legend = [mpatches.Patch(color=colors[nx], label=f"nx={nx}") for nx in NX_VALUES]
ax.legend(handles=legend)

ax.grid(True, axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()
plt.savefig("plot.pdf", dpi=200)
print("Saved plot.pdf")
