import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14.8, 12.2))
ax.set_xlim(-0.4, 14.4)
ax.set_ylim(-0.4, 11.8)
ax.axis("off")

BLUE = "#2b6cb0"
GREEN = "#2f855a"
RED = "#c53030"
GOLD = "#b7791f"
GRAY = "#4a5568"
GRAY2 = "#718096"
DARKBLUE = "#2c5282"


def box(xy, w, h, text, fc, ec="black", fontsize=11, fontweight="bold", textcolor="white", lw=1.8, boxstyle="round,pad=0.3,rounding_size=0.18"):
    x, y = xy
    p = FancyBboxPatch((x, y), w, h, boxstyle=boxstyle, linewidth=lw,
                        edgecolor=ec, facecolor=fc, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, color=textcolor, zorder=4,
            linespacing=1.4)
    return (x, y, w, h, x + w / 2, y + h / 2)


# FancyBboxPatch's own pad=0.3 inflates each box's VISIBLE rendered edge by
# 0.3 data units beyond the nominal (x, y, w, h) rectangle. Earlier attempts
# tried to compensate for this purely with FancyArrowPatch's shrinkA/shrinkB
# (a fixed pullback in POINTS along the rendered path), but for a curved
# ("arc3,rad=...") connection that pullback is along the curve's tangent at
# the endpoint, not straight toward/away from the box -- so a shrink tuned
# for a straight vertical arrow either undershoots (arrow doesn't reach the
# box) or overshoots (arrow enters the box) once curvature is involved. The
# robust fix is to never rely on shrink for this: every endpoint below that
# touches a box edge is offset by exactly PAD in the correct axis-aligned
# direction (+PAD above a top edge, -PAD below a bottom edge) so the point
# itself already sits on the box's true visible surface; shrinkA/shrinkB are
# then just a small, fixed cosmetic gap (a few points), not load-bearing.
PAD = 0.3


def arrow(p0, p1, color=GRAY, lw=2.4, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=22,
                         linewidth=lw, color=color, zorder=5,
                         connectionstyle=connectionstyle,
                         shrinkA=3, shrinkB=3)
    ax.add_patch(a)


# Note: FancyBboxPatch's "pad=0.3" inflates the VISIBLE, rendered box by 0.3
# data units beyond the nominal (x, y, w, h) rectangle on every side -- so two
# vertically stacked boxes only have a visible gap if their nominal y-gap
# exceeds 0.6 (0.3 from each box's own pad). All row heights/gaps below are
# chosen with that inflation already accounted for (nominal gap >= 1.0 target).

# ---- Row 1 (top): three independent setup boxes ----
y_row1 = 9.65
h1 = 1.5
_, _, w1, h1, cx1, cy1 = box((0.3, y_row1), 3.8, h1,
             "Dataset A (training)\n778 rows, 202 sources\n6 gases, 1946–2018",
             BLUE, fontsize=14)
_, _, w2, h2, cx2, cy2 = box((5.1, y_row1), 3.8, h1,
               "18 ML model families\n(fingerprint + descriptor\nfeatures)",
               GRAY, fontsize=14)
_, _, w3, h3, cx3, cy3 = box((9.9, y_row1), 3.8, h1,
                "External literature holdout\n194 rows, 22 papers\n2019–2025, overlap-screened",
                RED, fontsize=14)

# ---- Row 2: the two validation routes ----
y_row2 = 7.35
h2b = 1.3
_, _, w4, h4, cx4, cy4 = box((0.5, y_row2), 5.6, h2b,
           "5-fold cross-validation\nwithin Dataset A",
           GRAY2, fontsize=15)
_, _, w5, h5, cx5, cy5 = box((7.9, y_row2), 5.6, h2b,
            "Evaluate on the\nreal external holdout",
            GRAY2, fontsize=15)

arrow((cx2, cy1 - h1 / 2 - PAD), (cx4 + 0.5, cy4 + h4 / 2 + PAD), connectionstyle="arc3,rad=0.12")
arrow((cx2, cy1 - h1 / 2 - PAD), (cx5 - 0.5, cy5 + h5 / 2 + PAD), connectionstyle="arc3,rad=-0.12")

# ---- Row 3: results ----
y_row3 = 5.05
h3b = 1.3
_, _, w6, h6, cx6, cy6 = box((0.5, y_row3), 5.6, h3b,
              "R² = 0.73–0.84\n(looks like it works)",
              GREEN, fontsize=16)
_, _, w7, h7, cx7, cy7 = box((7.9, y_row3), 5.6, h3b,
               "R² = 0.26–0.80\n(several models go negative)",
               RED, fontsize=16)

arrow((cx4, cy4 - h4 / 2 - PAD), (cx6, cy6 + h6 / 2 + PAD))
arrow((cx5, cy5 - h5 / 2 - PAD), (cx7, cy7 + h7 / 2 + PAD))

# ---- Converge to gap box ----
y_gold = 2.65
h8b = 1.4
_, _, w8, h8, cx8, cy8 = box((3.5, y_gold), 7.0, h8b,
            "A real, gas-dependent generalization gap\n(confirmed by 3 independent within-Dataset-A splits)",
            GOLD, fontsize=15)

arrow((cx6, cy6 - h6 / 2 - PAD), (cx8 - 1.3, cy8 + h8 / 2 + PAD), connectionstyle="arc3,rad=0.1")
arrow((cx7, cy7 - h7 / 2 - PAD), (cx8 + 1.3, cy8 + h8 / 2 + PAD), connectionstyle="arc3,rad=-0.1")

# ---- Bottom row: three mechanism boxes ----
y_row4 = 0.15
h4b = 1.5
_, _, w9, h9, cx9, cy9 = box((0.2, y_row4), 3.9, h4b,
           "CANAL fails: TPSA\nextrapolates outside\nDataset A's range",
           DARKBLUE, fontsize=14, fontweight="bold")
_, _, w10, h10, cx10, cy10 = box((5.05, y_row4), 3.9, h4b,
           "Tröger's-base fails:\ncrosslinked network\ninvisible to 2D descriptors",
           DARKBLUE, fontsize=14, fontweight="bold")
_, _, w11, h11, cx11, cy11 = box((9.9, y_row4), 3.9, h4b,
           "Uncertainty miscalibrated:\nRF ensemble overconfident,\nGPR conservative but safe",
           DARKBLUE, fontsize=14, fontweight="bold")

arrow((cx8 - 1.8, cy8 - h8 / 2 - PAD), (cx9, cy9 + h9 / 2 + PAD), connectionstyle="arc3,rad=0.12")
arrow((cx8, cy8 - h8 / 2 - PAD), (cx10, cy10 + h10 / 2 + PAD))
arrow((cx8 + 1.8, cy8 - h8 / 2 - PAD), (cx11, cy11 + h11 / 2 + PAD), connectionstyle="arc3,rad=-0.12")

fig.tight_layout()
fig.savefig("figures/schematic_overview.png", dpi=300, bbox_inches="tight")
print("wrote figures/schematic_overview.png")
