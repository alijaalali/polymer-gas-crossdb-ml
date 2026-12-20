"""
Bar chart visualizing the multi-task vs. single-task external-holdout R2
comparison already computed by dnn_ensemble_and_multitask.py and saved in
data/multitask_vs_singletask.json. This result was previously reported
only in prose; this is its first figure.
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10})

with open("data/multitask_vs_singletask.json") as f:
    d = json.load(f)

gases = ["He", "H2", "O2", "N2", "CO2", "CH4"]
single = [d[g]["singletask_R2"] for g in gases]
multi = [d[g]["multitask_R2"] for g in gases]

x = np.arange(len(gases))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 4.5))
b1 = ax.bar(x - width / 2, single, width, label="Single-task", color="#1f5fa8")
b2 = ax.bar(x + width / 2, multi, width, label="Multi-task", color="#c0392b")
for bars in (b1, b2):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

gas_labels = ["He", "H$_2$", "O$_2$", "N$_2$", "CO$_2$", "CH$_4$"]
ax.set_xticks(x)
ax.set_xticklabels(gas_labels)
ax.set_ylabel("External-holdout R$^2$")
ax.set_title("Single-task vs. multi-task MLP, complete-case subset ($n$=175)")
ax.axhline(0, color="black", lw=0.8)
ax.legend(frameon=True, edgecolor="black")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/multitask_vs_singletask.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("wrote figures/multitask_vs_singletask.png")
for g in gases:
    print(f"{g}: single={d[g]['singletask_R2']:.3f}, multi={d[g]['multitask_R2']:.3f}")
