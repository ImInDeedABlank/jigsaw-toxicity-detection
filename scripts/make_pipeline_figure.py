"""Draw the experiment-pipeline figure used in the report.

Boxes and arrows are drawn with matplotlib rather than copied from the proposal
PDF, so the figure (a) stays editable and (b) matches the final protocol --
including the single-shot latch on the test split.  The canvas is deliberately
narrow (about 9 inches) so that when it is placed at 16 cm in the report, the
text stays legible instead of shrinking below body size.

Usage: ``python scripts/make_pipeline_figure.py``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "pipeline.png"

STEPS = [
    ("Jigsaw CSVs\n159,571 comments", "#dce9f5"),
    ("Clean + dedup\nURL/IP tokens,\nempty removed", "#dce9f5"),
    ("Stratified 90/10 split\n143,364 train\n15,930 dev", "#dce9f5"),
    ("Train on train split\nBiLSTM+GloVe\nDistilBERT", "#fde3cf"),
    ("Tune per-label\nthresholds on dev\n(F1, 0.05-0.95)", "#fde3cf"),
    ("Frozen test split\n63,928 labelled\ncomments", "#e2f0d9"),
    ("Score test ONCE\nAUC, macro-F1,\nper-label metrics", "#e2f0d9"),
    ("Figures + tables\nROC, confusion,\ncalibration", "#e2f0d9"),
]


def main() -> int:
    fig, ax = plt.subplots(figsize=(9.0, 4.55))
    ax.set_xlim(0, 9.0)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    width, height = 1.95, 1.16
    # Row 1 left -> right, row 2 right -> left (snake layout).
    positions = [
        (0.16, 2.95), (2.43, 2.95), (4.70, 2.95), (6.97, 2.95),
        (6.97, 0.95), (4.70, 0.95), (2.43, 0.95), (0.16, 0.95),
    ]
    for (x, y), (label, colour) in zip(positions, STEPS):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=1.1, edgecolor="#4a4a4a", facecolor=colour,
        ))
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center",
                fontsize=9.4, linespacing=1.30)

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=14,
            linewidth=1.1, color="#4a4a4a", shrinkA=1, shrinkB=1,
        ))

    for first, second in zip(positions[:3], positions[1:4]):
        arrow((first[0] + width, first[1] + height / 2),
              (second[0], second[1] + height / 2))
    arrow((positions[3][0] + width / 2, positions[3][1]),
          (positions[4][0] + width / 2, positions[4][1] + height))
    for first, second in zip(positions[4:7], positions[5:8]):
        arrow((first[0], first[1] + height / 2),
              (second[0] + width, second[1] + height / 2))

    ax.text(4.55, 2.28,
            "development loop: model selection and threshold tuning never see the test split",
            ha="center", va="center", fontsize=8.6, style="italic", color="#7a3b0e")
    ax.text(0.14, 0.30,
            "The test split is opened only after training and threshold tuning finish; "
            "it is scored exactly once per model.",
            ha="left", va="center", fontsize=8.4, color="#375623")

    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
