"""Plot SkillsBench DeepSeek main results and SE-GoS multi-round evolution.

Reads the exported main, initialization-control and multi-round table JSON.
Running this script writes PDF and PNG files under ``figures/``.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--paper-root", type=Path, required=True)
parser.add_argument("--tables-root", type=Path, default=Path(__file__).resolve().parents[2] / "SEGoS-data" / "paper" / "tables")
args = parser.parse_args()
ROOT = args.paper_root.resolve()
TABLES = args.tables_root.resolve()
(ROOT / "figures").mkdir(parents=True, exist_ok=True)
MODEL = "deepseek-v4-flash-0731"


def table_rows(filename):
    table = json.loads((TABLES / filename).read_text())
    return table["panels"][0]["data"]


# Main-results columns: Model, Method, SkillsBench R/T/S, ALFWorld R/T/S.
methods = ["GoS", "Vanilla", "Vector", "MemRL*", "SkillDAG", "SE-GoS"]
main_by_method = {
    row[1]: row[2] for row in table_rows("table_02_main.json") if row[0] == MODEL
}
main_rewards = np.array([main_by_method[method] for method in methods])

# MULTI-ROUND EVOLUTION: semantic-only SE-GoS cold start, then rounds 1–3.
# Static typed GoS (52.4%) is a separate baseline, not the evolution start.
round_rows = table_rows("table_07_multiround.json")
rounds = np.array([int(str(row[0]).split()[0]) for row in round_rows])
round_rewards = np.array([row[1] for row in round_rows])
assert main_rewards[-1] == round_rewards[1]
typed_row = next(row for row in table_rows("table_06_controls.json") if row[0] == "Typed from GoS")
assert typed_row[1] == main_by_method["GoS"]
typed_reward = typed_row[2]

# Muted / Morandi-inspired palette.
colors = {
    "GoS": "#718A9A",
    "Vanilla": "#C69C8D",
    "Vector": "#9EAB91",
    "MemRL*": "#C3AA76",
    "SkillDAG": "#A89AB0",
    "SE-GoS": "#B97873",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Reduce the horizontal canvas dimension while preserving its height.
fig, ax = plt.subplots(figsize=(4.0, 4.5))

# Equally space all main-result methods over Evo 0–1. In particular, the
# SE-GoS bar is exactly at x=1, aligned with the Evo 1 tick and curve point.
method_x = np.linspace(0.0, 1.0, len(methods))
bar_width = 0.85 * (method_x[1] - method_x[0])
for x, method, reward in zip(method_x, methods, main_rewards):
    ax.bar(
        x,
        reward,
        width=bar_width,
        color=colors[method],
        edgecolor=colors[method],
        linewidth=0.6,
        zorder=2,
    )

# Use exactly the same marker diameter and outline on both curves and legends.
curve_style = dict(linewidth=2.0, linestyle=(0, (3, 2)), marker="o",
                   markersize=5, markeredgecolor="white", markeredgewidth=0.7)
ax.plot(rounds, round_rewards, color=colors["SE-GoS"], zorder=4, **curve_style)

# Typed initialization: mark both the GoS bar top and the one-update endpoint.
ax.plot([method_x[0], 1], [main_rewards[0], typed_reward],
        color=colors["GoS"], zorder=5, **curve_style)

# Distinguish the static GoS bar from the two SE-GoS initialization choices.
legend_handles = [
    Patch(facecolor=colors[method], edgecolor="none", label=method)
    for method in methods[:-1]
] + [
    Line2D([0], [0], color=colors["SE-GoS"],
           label="SE-GoS (semantic init.)", **curve_style),
    Line2D([0], [0], color=colors["GoS"],
           label="SE-GoS (typed init.)", **curve_style),
]

ax.legend(
    handles=legend_handles,
    frameon=False,
    loc="lower right",
    bbox_to_anchor=(0.99, 0.08),
    bbox_transform=ax.transAxes,
    handlelength=1.8,
    labelspacing=0.65,
    borderaxespad=0,
    fontsize=9,
)

ax.set_ylabel("Average reward R (%)", fontsize=12)
ax.set_xlabel("Evolution Round", fontsize=12)
ax.tick_params(axis="both", labelsize=10)
ax.text(
    0.5,
    0.99,
    f"{MODEL}\n@ SkillsBench",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=12,
    fontweight="bold",
)
ax.set_ylim(0, 70)
ax.set_xlim(-0.18, 3.12)
ax.set_xticks([0, 1, 2, 3], ["0", "1", "2", "3"])
ax.grid(axis="y", alpha=0.2, linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout()

pdf_path = ROOT / "figures" / "skillsbench_evolution.pdf"
png_path = ROOT / "figures" / "skillsbench_evolution.png"
pdf_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(pdf_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
print(f"Saved PDF to: {pdf_path}")
print(f"Saved PNG to: {png_path}")
plt.close(fig)
