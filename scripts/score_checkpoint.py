"""Score an already-trained checkpoint on the dev or test split (inference only).

The final two models are scored by ``src.final_eval`` during training, because
the test split must not be opened before thresholds are frozen.  This script is
for the *secondary* comparison artefacts: the h128 baseline checkpoint saved
during the original T1 run, which is scored here against the same frozen test
split so the report can show baseline-BiLSTM vs tuned-BiLSTM vs DistilBERT.

No model is selected on test: the checkpoint and its dev-tuned thresholds were
frozen before the first test scoring, and this script only applies them.

    python scripts/score_checkpoint.py \\
        --checkpoint checkpoints/bilstm_baseline.pt --split test \\
        --out results/bilstm_baseline_test.json \\
        --probs results/predictions/bilstm_baseline_test.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python scripts/score_checkpoint.py`
    sys.path.insert(0, str(ROOT))

from src.data import LABELS, PROCESSED_DIR  # noqa: E402
from src.inference import load_bundle, predict  # noqa: E402
from src.train import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--probs", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    frame = pd.read_parquet(PROCESSED_DIR / f"{args.split}.parquet")
    texts = frame["text"].tolist()
    truth = frame[LABELS].to_numpy(dtype=np.float32)
    ids = frame["id"].astype(str).to_numpy()
    print(f"{args.split}: {len(frame):,} rows")

    bundle = load_bundle(args.checkpoint, device=args.device)
    print(f"checkpoint: {args.checkpoint} ({bundle['kind']}, "
          f"max_len={bundle['max_len']}, thresholds={bundle['thresholds']})")
    probs = predict(bundle, texts, batch_size=args.batch_size)

    metrics = evaluate(probs, truth, LABELS, thresholds=bundle["thresholds"])
    metrics_at_05 = evaluate(probs, truth, LABELS, thresholds=None)
    confusion = {}
    for column, label in enumerate(LABELS):
        matrix = confusion_matrix(
            (truth[:, column] > 0.5).astype(int),
            (probs[:, column] >= bundle["thresholds"][label]).astype(int),
            labels=[0, 1],
        )
        confusion[label] = [[int(matrix[0, 0]), int(matrix[0, 1])],
                            [int(matrix[1, 0]), int(matrix[1, 1])]]

    payload = {
        "run_name": args.checkpoint.stem,
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "model": bundle["kind"],
        "max_len": bundle["max_len"],
        "thresholds": bundle["thresholds"],
        "metrics": metrics,
        "metrics_at_0.5": metrics_at_05,
        "confusion": confusion,
        "rows": len(frame),
        "first_id": str(ids[0]),
        "last_id": str(ids[-1]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"  mean ROC-AUC {metrics['mean_roc_auc']:.4f}  "
          f"macro-F1 {metrics['macro_f1']:.4f}  "
          f"(macro-F1@0.5 {metrics_at_05['macro_f1']:.4f})")
    for label in LABELS:
        block = metrics["per_label"][label]
        print(f"    {label:<14} auc={block['roc_auc']:.4f} f1={block['f1']:.4f} "
              f"p={block['precision']:.4f} r={block['recall']:.4f} n={block['support']}")

    if args.probs is not None:
        args.probs.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.probs,
            run_name=np.asarray(args.checkpoint.stem),
            labels=np.asarray(LABELS),
            thresholds=np.asarray([bundle["thresholds"][label] for label in LABELS]),
            ids=np.asarray(ids, dtype=str),
            labels_true=truth.astype(np.float32),
            probs=probs.astype(np.float32),
            split=np.asarray(args.split),
        )
        print(f"wrote {args.probs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
