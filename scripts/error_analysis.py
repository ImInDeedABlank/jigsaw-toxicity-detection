"""Qualitative error analysis from frozen test probabilities.

Reads the per-row probabilities saved by ``src/final_eval.py`` (or the baseline
scorer) and lists, per label, the most confident false positives and false
negatives at the dev-tuned thresholds.  Nothing is re-scored and no model is
changed; this is an inspection tool for the report's discussion section.

    python scripts/error_analysis.py --probs results/predictions/final_bert.npz \\
        --out results/error_analysis_bert.md --examples 4
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    """Accept both the final_eval and score_checkpoint .npz layouts."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    if "test_probs" in arrays:
        return {
            "probs": arrays["test_probs"],
            "labels": arrays["test_labels"],
            "ids": arrays["test_ids"],
            "thresholds": arrays["thresholds"],
            "run_name": str(arrays.get("run_name", path.stem)),
            "split": "test",
        }
    return {
        "probs": arrays["probs"],
        "labels": arrays["labels_true"],
        "ids": arrays["ids"],
        "thresholds": arrays["thresholds"],
        "run_name": str(arrays.get("run_name", path.stem)),
        "split": "test",
    }


def clean_for_report(text: str, limit: int = 200) -> str:
    """One-line, length-capped quote (keep the comment's own words)."""
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probs", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--examples", type=int, default=3,
                        help="examples per label per error type")
    parser.add_argument("--texts", type=Path, default=ROOT / "data" / "processed" / "test.parquet",
                        help="parquet file with id/text columns")
    parser.add_argument("--max-chars", type=int, default=180)
    args = parser.parse_args()

    bundle = load_arrays(args.probs)
    frame = pd.read_parquet(args.texts, columns=["id", "text"]).set_index("id")
    ids = [str(value) for value in bundle["ids"]]
    texts = frame.reindex(ids)["text"].fillna("").tolist()
    probs = bundle["probs"]
    truth = (bundle["labels"] > 0.5)
    thresholds = bundle["thresholds"]

    lines = [f"# Error analysis — {bundle['run_name']} (test split)", "",
             "Frozen probabilities from the saved artefacts; no re-scoring. "
             "Quotes are truncated at the character limit and kept verbatim "
             "otherwise.", ""]
    summary = {}
    for column, label in enumerate(LABELS):
        p = probs[:, column]
        y = truth[:, column]
        threshold = float(thresholds[column])
        predicted = p >= threshold
        false_pos = np.flatnonzero(~y & predicted)
        false_neg = np.flatnonzero(y & ~predicted)
        true_pos = int((y & predicted).sum())
        summary[label] = {
            "threshold": threshold,
            "positives": int(y.sum()),
            "predicted_positive": int(predicted.sum()),
            "true_positive": true_pos,
            "false_positive": len(false_pos),
            "false_negative": len(false_neg),
        }
        lines += [f"## {label}", "",
                  f"Threshold {threshold:.2f}; {int(y.sum()):,} positives; "
                  f"{int(predicted.sum()):,} predicted positive; "
                  f"{true_pos:,} TP, {len(false_pos):,} FP, {len(false_neg):,} FN.", ""]

        if len(false_pos):
            order = false_pos[np.argsort(-p[false_pos])][: args.examples]
            lines += ["**Most confident false positives**", "",
                      "| p(label) | comment |", "|---:|---|"]
            for index in order:
                lines.append(f"| {p[index]:.3f} | {clean_for_report(texts[index], args.max_chars)} |")
            lines.append("")
        if len(false_neg):
            order = false_neg[np.argsort(p[false_neg])][: args.examples]
            lines += ["**Most confident false negatives**", "",
                      "| p(label) | comment |", "|---:|---|"]
            for index in order:
                lines.append(f"| {p[index]:.3f} | {clean_for_report(texts[index], args.max_chars)} |")
            lines.append("")

    # Cross-model disagreement counts are handled by the caller; this script
    # writes a self-contained per-model report.
    out = args.out or ROOT / "results" / f"error_analysis_{bundle['run_name']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
