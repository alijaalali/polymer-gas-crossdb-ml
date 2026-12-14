import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path

fig, ax = plt.subplots(figsize=(13, 9), dpi=300)
ax.set_xlim(0, 13)
ax.set_ylim(0, 9)
ax.axis("off")

BLUE = "#2b6cb0"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"
GRAY = "#4a5568"


def box(xy, w, h, text, fc, ec="black", fontsize=11, fontweight="bold", textcolor="white", lw=1.6, boxstyle="round,pad=0.25,rounding_size=0.15"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.35)
    return (x, y, w, h)


def arrow(p0, p1, color=GRAY, lw=2.2, style="-|>", connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=18,
                         linewidth=lw, color=color, zorder=2,
                         connectionstyle=connectionstyle, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# Row 1: data source
b_data = box((0.4, 7.3), 3.6, 1.3,
             "Dataset A (training)\n778 rows, 202 sources\n6 gases, 1946–2018",
             BLUE, fontsize=10.5)

b_models = box((4.6, 7.3), 3.8, 1.3,
               "18 ML model families\n(fingerprint + descriptor\nfeatures)",
               GRAY, fontsize=10.5)

b_holdout = box((9.0, 7.3), 3.6, 1.3,
                "External literature holdout\n194 rows, 22 papers\n2019–2025, overlap-screened",
                RED, fontsize=10.5)

arrow((4.0, 7.95), (4.6, 7.95))
arrow((11.2, 7.3), (8.5, 6.5), connectionstyle="arc3,rad=-0.15")

# Row 2: two validation routes
b_cv = box((0.6, 5.3), 5.2, 1.1,
           "5-fold cross-validation\nwithin Dataset A",
           "#718096", fontsize=10.5)
b_ext = box((7.2, 5.3), 5.2, 1.1,
            "Evaluate on the\nreal external holdout",
            "#718096", fontsize=10.5)

arrow((6.0, 7.3), (3.2, 6.4), connectionstyle="arc3,rad=0.2")
arrow((6.0, 7.3), (9.8, 6.4), connectionstyle="arc3,rad=-0.2")

# Row 3: results
b_cv_r2 = box((0.6, 3.6), 5.2, 1.1,
              "R² = 0.73–0.84\n(looks like it works)",
              GREEN, fontsize=12)
b_ext_r2 = box((7.2, 3.6), 5.2, 1.1,
               "R² = 0.26–0.80\n(several models go negative)",
               RED, fontsize=12)

arrow((3.2, 5.3), (3.2, 4.7))
arrow((9.8, 5.3), (9.8, 4.7))

# Converge to gap box
b_gap = box((3.4, 2.0), 6.2, 1.1,
            "A real, gas-dependent generalization gap\n(confirmed by 3 independent within-Dataset-A splits)",
            GOLD, fontsize=11.5)

arrow((3.2, 3.6), (5.5, 3.1), connectionstyle="arc3,rad=0.15")
arrow((9.8, 3.6), (7.9, 3.1), connectionstyle="arc3,rad=-0.15")

# Bottom row: mechanisms, three boxes
b_m1 = box((0.3, 0.2), 3.9, 1.3,
           "CANAL fails: TPSA\nextrapolates outside\nDataset A's range",
           "#2c5282", fontsize=9.5, fontweight="normal")
b_m2 = box((4.55, 0.2), 3.9, 1.3,
           "Tröger's-base fails:\ncrosslinked network\ninvisible to 2D descriptors",
           "#2c5282", fontsize=9.5, fontweight="normal")
b_m3 = box((8.8, 0.2), 3.9, 1.3,
           "Uncertainty miscalibrated:\nRF ensemble overconfident,\nGPR conservative but safe",
           "#2c5282", fontsize=9.5, fontweight="normal")

arrow((5.0, 2.0), (2.3, 1.5), connectionstyle="arc3,rad=0.1")
arrow((6.3, 2.0), (6.5, 1.5))
arrow((7.6, 2.0), (10.75, 1.5), connectionstyle="arc3,rad=-0.1")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=300, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
