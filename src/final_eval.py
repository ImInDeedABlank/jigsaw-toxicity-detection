"""Final, single-shot scoring of the frozen test split.

The sweep (``src/experiment.py``) never reads ``test.parquet``.  This module is
the one place allowed to touch it, and it does so **once**: one config is
trained on train, its decision thresholds are tuned on dev, and then -- after
training has fully finished -- the test split is loaded, encoded, inferred and
evaluated exactly once.  There is no loop over configurations, no test-set
model selection and no second attempt at a threshold on test.

Outputs
-------
* one JSON (``--out``, default ``results/final_test.json``) with the config,
  dev metrics, test metrics (tuned and @0.5), thresholds, confusion counts and
  runtime;
* two PNGs in ``--figdir`` (default ``figures/``): per-label ROC curves and a
  2x3 grid of per-label confusion matrices at the tuned thresholds;
* optionally, with ``--checkpoint PATH``, the trained model + thresholds +
  train/dev/test metrics as a single ``torch.save`` artefact.  Before this flag
  existed the scored model lived only in the GPU process and could not be
  reused by the "Try it" demo without a full retrain;
* optionally, with ``--probs PATH``, the frozen per-row probabilities for dev
  and test (plus ids, labels and thresholds) as a compressed ``.npz``.  Saving
  probabilities instead of re-running the model is what makes two-model
  comparison and calibration figures possible without touching test again.

Usage
-----
>>> python -m src.final_eval --model bert --lr 2e-5 --epochs 2 \\
...     --batch-size 32 --out results/final_bert.json \\
...     --checkpoint checkpoints/final_bert.pt --probs results/predictions/final_bert.npz

The data is tokenised and the datasets are built with exactly the same helpers
``src/experiment.py`` uses (imported, not copied), so a final run differs from a
sweep run only in that it scores test at the end.

``--limit`` exists for CPU smoke tests only.  It truncates the three splits in
proportion to their real sizes and, deterministically, tops the head up with the
first rows that carry any missing label class, so rare labels (threat,
identity_hate) still produce a defined ROC-AUC in a tiny run.  Row order is
never shuffled.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless: Modal containers and CI have no display

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, roc_curve  # noqa: E402

from src import train as train_mod  # noqa: E402
from src.data import LABELS, PROCESSED_DIR, PROJECT_ROOT, load_splits  # noqa: E402
from src.models import BertTox, BiLSTMTox  # noqa: E402
from src.text import encode, encode_hf, load_hf_tokenizer  # noqa: E402

# Reuse the sweep's data/tokenisation helpers verbatim.  They are private names,
# but importing them is precisely what keeps the final numbers comparable with
# the grid: no second implementation of vocab/GloVe/WordPiece preparation can
# drift from the one the sweep used.  Nothing in src/experiment.py is modified.
from src.experiment import (  # noqa: E402
    _env_report,
    _git_sha,
    _iso_now,
    _jsonable,
    _pos_weight_values,
    _prepare_bilstm,
    _prepare_bert,
)

__all__ = ["build_parser", "main"]

RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_OUT = RESULTS_DIR / "final_test.json"
DEFAULT_FIGDIR = PROJECT_ROOT / "figures"

#: Frozen row count of data/processed/test.parquet (also in data/stats.json).
#: A mismatch means the split was rebuilt; the final numbers would no longer be
#: comparable with anything else in results/, so fail loudly instead.
EXPECTED_TEST_ROWS = 63_928

ROC_FIGURE = "roc_curves.png"
CONFUSION_FIGURE = "confusion_matrices.png"

#: Hard single-shot latch for test inference.  A second call in the same
#: process is a bug by definition, so it raises instead of scoring again.
_TEST_SCORED = False


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.final_eval",
        description=(
            "Train once on train, tune thresholds on dev, score the frozen test "
            "split exactly once, and write metrics + figures."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", required=True, choices=("bilstm", "bert"), help="which encoder"
    )
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Hugging Face checkpoint for --model bert",
    )
    parser.add_argument("--max-len", type=int, default=256, help="tokens per comment")
    parser.add_argument(
        "--epochs", type=int, default=None, help="default: 5 bilstm / 3 bert"
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="default: 1e-3 bilstm / 2e-5 bert"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="default: 256 bilstm / 32 bert"
    )
    parser.add_argument("--hidden", type=int, default=128, help="BiLSTM width")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument(
        "--embed-dim", type=int, default=100, help="GloVe vector width for bilstm"
    )
    parser.add_argument(
        "--pos-weight",
        choices=("none", "balanced"),
        default="none",
        help="BCEWithLogitsLoss pos_weight: none, or n_neg/n_pos per label",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="final metrics JSON",
    )
    parser.add_argument(
        "--figdir",
        type=Path,
        default=DEFAULT_FIGDIR,
        help="directory for the ROC and confusion-matrix PNGs",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "optional path for the final artefact (.pt): best-on-dev weights, "
            "vocab/tokenizer config, dev-tuned thresholds and metrics"
        ),
    )
    parser.add_argument(
        "--probs",
        type=Path,
        default=None,
        help=(
            "optional .npz path for frozen dev/test per-row probabilities "
            "(ids, labels, thresholds) so figures never have to re-score test"
        ),
    )
    parser.add_argument("--run-name", default=None, help="default: --out stem")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument(
        "--glove-path", default=None, help="explicit glove.6B.100d.txt location"
    )
    parser.add_argument(
        "--no-glove", action="store_true", help="train the LSTM embeddings from scratch"
    )
    parser.add_argument("--vocab-min-freq", type=int, default=2)
    parser.add_argument("--vocab-max-size", type=int, default=200_000)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help=(
            "SMOKE TESTS ONLY: caps train at N rows; dev/test are truncated to "
            "their proportional share (order preserving).  0 = use full splits."
        ),
    )
    return parser


# --------------------------------------------------------------------------- #
# Data loading and smoke-mode truncation
# --------------------------------------------------------------------------- #
def _load_train_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read train+dev only.

    ``load_splits()`` reads all three parquet files in one call, which would
    open ``test.parquet`` before training.  The files are the same frozen ones
    ``load_splits`` uses, so reading the two training tables directly here is
    equivalent -- and it is what makes the "test is opened only after training"
    guard rail enforceable.  Test is still obtained through
    :func:`src.data.load_splits` below.
    """
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    dev_df = pd.read_parquet(PROCESSED_DIR / "dev.parquet")
    return train_df, dev_df


def _proportional_caps(limit: int, sizes: Sequence[int]) -> tuple[int, int, int]:
    """Split a smoke ``--limit`` across train/dev/test by their real sizes."""
    n_train, n_dev, n_test = (int(size) for size in sizes)
    if limit <= 0:
        return n_train, n_dev, n_test
    return (
        min(limit, n_train),
        min(max(1, round(limit * n_dev / n_train)), n_dev),
        min(max(1, round(limit * n_test / n_train)), n_test),
    )


def _limit_frame(
    df: pd.DataFrame, cap: int, labels: Sequence[str], split: str
) -> pd.DataFrame:
    """Order-preserving head of ``df`` with every label class represented.

    A pure head of 134 test rows frequently contains no ``threat`` positive, so
    per-label ROC-AUC would be undefined in a smoke run.  For each label that
    lacks a positive (or a negative) in the head, the first such row further
    down the split is appended.  Indices are sorted afterwards, so the original
    row order -- and therefore the real test ordering -- is preserved; rows are
    never shuffled.
    """
    if cap <= 0 or cap >= len(df):
        return df

    columns = {label: df[label].to_numpy() for label in labels}
    indices = list(range(cap))
    for label in labels:
        values = columns[label]
        head = values[:cap]
        if head.sum() == 0:
            positives = np.flatnonzero(values[cap:] > 0)
            if positives.size:
                indices.append(cap + int(positives[0]))
        if (~(head > 0)).all():
            negatives = np.flatnonzero(values[cap:] == 0)
            if negatives.size:
                indices.append(cap + int(negatives[0]))

    selected = sorted(set(indices))
    out = df.iloc[selected].reset_index(drop=True)
    print(
        f"SMOKE MODE: {split} capped at {cap}, kept {len(out)} rows "
        f"(rare-label top-up, order preserved)"
    )
    return out


def _assert_split_has_both_classes(y: np.ndarray, split: str) -> None:
    positives = (y > 0.5).sum(axis=0)
    negatives = (y <= 0.5).sum(axis=0)
    bad = [
        label
        for label, n_pos, n_neg in zip(LABELS, positives, negatives)
        if n_pos == 0 or n_neg == 0
    ]
    if bad:
        raise RuntimeError(
            f"{split} has a single-class column for {bad}; ROC-AUC would be undefined"
        )


# --------------------------------------------------------------------------- #
# Test inference: exactly once
# --------------------------------------------------------------------------- #
def _score_test_once(
    model: torch.nn.Module,
    test_ds: train_mod.TextDataset,
    *,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> np.ndarray:
    """Infer test probabilities.  Raises if the test split was already scored."""
    global _TEST_SCORED
    if _TEST_SCORED:
        raise RuntimeError(
            "test split has already been scored in this process -- this path is "
            "single-shot by design"
        )
    _TEST_SCORED = True

    probs = train_mod.predict_probs(
        model,
        test_ds,
        batch_size=batch_size,
        device=device,
        num_workers=num_workers,
    )
    expected = (len(test_ds), len(LABELS))
    if probs.shape != expected:
        raise RuntimeError(f"test probs shape {probs.shape}, expected {expected}")
    if not np.isfinite(probs).all():
        raise RuntimeError("non-finite test probabilities -- numerics are broken")
    return np.clip(probs, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #
def _assert_finite_metrics(node: Any, path: str = "metrics") -> None:
    """Recursively reject NaN/inf in metric dicts (None is allowed)."""
    if isinstance(node, dict):
        for key, value in node.items():
            _assert_finite_metrics(value, f"{path}.{key}")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            _assert_finite_metrics(value, f"{path}[{index}]")
    elif isinstance(node, (float, np.floating)):
        if not np.isfinite(float(node)):
            raise RuntimeError(f"non-finite metric at {path}: {node!r}")


def _confusion_counts(
    probs: np.ndarray, y: np.ndarray, thresholds: dict[str, float]
) -> dict[str, list[list[int]]]:
    """Per-label ``[[tn, fp], [fn, tp]]`` at the tuned thresholds."""
    truth = (y > 0.5).astype(np.int64)
    out: dict[str, list[list[int]]] = {}
    for column, label in enumerate(LABELS):
        predicted = probs[:, column] >= thresholds[label]
        matrix = confusion_matrix(truth[:, column], predicted, labels=[0, 1])
        out[label] = [
            [int(matrix[0, 0]), int(matrix[0, 1])],
            [int(matrix[1, 0]), int(matrix[1, 1])],
        ]
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plot_roc_curves(
    probs: np.ndarray, y: np.ndarray, path: Path
) -> Path:
    """One panel, six per-label ROC curves with AUCs in the legend."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    truth = (y > 0.5).astype(np.int64)
    for column, label in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(truth[:, column], probs[:, column])
        label_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{label} (AUC = {label_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="grey")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.005)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Per-label ROC curves on the test split")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if path.stat().st_size == 0:
        raise RuntimeError(f"wrote an empty figure: {path}")
    return path


def _plot_confusion_matrices(
    probs: np.ndarray,
    y: np.ndarray,
    thresholds: dict[str, float],
    path: Path,
) -> Path:
    """2x3 grid of per-label confusion matrices (absolute counts) at tuned thresholds."""
    truth = (y > 0.5).astype(np.int64)
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.4))
    for ax, (column, label) in zip(axes.flat, enumerate(LABELS)):
        predicted = probs[:, column] >= thresholds[label]
        matrix = confusion_matrix(truth[:, column], predicted, labels=[0, 1])
        ax.imshow(matrix, cmap="Blues")
        for row in range(2):
            for col in range(2):
                value = int(matrix[row, col])
                colour = "white" if value > matrix.max() / 2 else "black"
                ax.text(
                    col,
                    row,
                    f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=colour,
                )
        ax.set_xticks([0, 1], ["pred neg", "pred pos"])
        ax.set_yticks([0, 1], ["true neg", "true pos"])
        ax.set_title(
            f"{label} (thr={thresholds[label]:.2f}, support={int(truth[:, column].sum()):,})",
            fontsize=10,
        )
    fig.suptitle("Confusion matrices at dev-tuned thresholds (test split, counts)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    if path.stat().st_size == 0:
        raise RuntimeError(f"wrote an empty figure: {path}")
    return path


# --------------------------------------------------------------------------- #
# Final artefacts: checkpoint + frozen probabilities
# --------------------------------------------------------------------------- #
def _save_checkpoint(
    model: torch.nn.Module,
    *,
    path: Path,
    run_name: str,
    args: argparse.Namespace,
    config: dict[str, Any],
    thresholds: dict[str, float],
    dev_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    best_epoch: int,
    n_test: int,
    test_first_id: str,
    test_last_id: str,
    prepared: dict[str, Any],
) -> Path:
    """Write one self-contained ``.pt`` that the inference notebook can load.

    The sweep (``src/experiment.py``) already saved checkpoints with this shape;
    ``final_eval`` did not, which made the scored test number unreproducible
    without a full retrain.  The dict deliberately carries everything inference
    needs (weights, vocab for the LSTM / HF name for the transformer, label
    order, max_len and the dev-tuned thresholds) so the demo never guesses.
    """
    checkpoint: dict[str, Any] = {
        "run_name": run_name,
        "model": args.model,
        "created_at": _iso_now(),
        "git_sha_or_none": _git_sha(),
        "single_shot": True,
        "state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "config": config,
        "label_order": LABELS,
        "thresholds": thresholds,
        "dev_metrics": dev_metrics,
        "test_metrics": test_metrics,
        "best_epoch": int(best_epoch),
        "max_len": args.max_len,
        "vocab_tokens": list(prepared["vocab"]) if prepared["vocab"] else None,
        "embed_dim": args.embed_dim if args.model == "bilstm" else None,
        "model_name": args.model_name if args.model == "bert" else None,
        "test_rows": int(n_test),
        "test_first_id": test_first_id,
        "test_last_id": test_last_id,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    print(f"wrote checkpoint {path} ({path.stat().st_size:,} bytes)")
    return path


def _save_probabilities(
    *,
    path: Path,
    run_name: str,
    config: dict[str, Any],
    thresholds: dict[str, float],
    test_ids: Sequence[str],
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    dev_ids: Sequence[str],
    dev_labels: np.ndarray,
    dev_probs: np.ndarray,
) -> Path:
    """Freeze dev/test probabilities so downstream analysis never re-scores test."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        run_name=np.asarray(run_name),
        labels=np.asarray(LABELS),
        thresholds=np.asarray([thresholds[label] for label in LABELS], dtype=np.float64),
        config_json=np.asarray(json.dumps(_jsonable(config), ensure_ascii=False)),
        test_ids=np.asarray(test_ids, dtype=str),
        test_labels=test_labels.astype(np.float32),
        test_probs=test_probs.astype(np.float32),
        dev_ids=np.asarray(dev_ids, dtype=str),
        dev_labels=dev_labels.astype(np.float32),
        dev_probs=dev_probs.astype(np.float32),
    )
    print(f"wrote probabilities {path} ({path.stat().st_size:,} bytes)")
    return path


# --------------------------------------------------------------------------- #
# Compact console table
# --------------------------------------------------------------------------- #
def _print_table(metrics: dict[str, Any], title: str) -> None:
    print(f"\n{title}")
    print(
        f"  {'label':<15}{'AUC':>7}{'F1':>7}{'prec':>7}{'recall':>8}{'support':>9}{'thr':>7}"
    )
    for label in LABELS:
        block = metrics["per_label"][label]
        print(
            f"  {label:<15}{block['roc_auc']:>7.4f}{block['f1']:>7.4f}"
            f"{block['precision']:>7.4f}{block['recall']:>8.4f}"
            f"{block['support']:>9,}{metrics['thresholds'][label]:>7.2f}"
        )
    print(
        f"  {'MEAN/MACRO':<15}{metrics['mean_roc_auc']:>7.4f}"
        f"{metrics['macro_f1']:>7.4f}"
    )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    global _TEST_SCORED
    _TEST_SCORED = False  # one test scoring per process/run

    args = build_parser().parse_args(argv)

    # Same model-specific defaults as src/experiment.py.
    defaults = {
        "bilstm": {
            "epochs": 5,
            "lr": 1e-3,
            "batch_size": 256,
            "weight_decay": 0.0,
            "grad_clip": None,
        },
        "bert": {
            "epochs": 3,
            "lr": 2e-5,
            "batch_size": 32,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
        },
    }[args.model]
    if args.epochs is None:
        args.epochs = defaults["epochs"]
    if args.lr is None:
        args.lr = defaults["lr"]
    if args.batch_size is None:
        args.batch_size = defaults["batch_size"]
    if args.weight_decay is None:
        args.weight_decay = defaults["weight_decay"]
    if args.grad_clip is None:
        args.grad_clip = defaults["grad_clip"]
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")

    out_path = Path(args.out)
    figdir = Path(args.figdir)
    run_name = args.run_name or out_path.stem
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    print(f"=== FINAL run {run_name} ({args.model}) on {device} ===")
    print(f"out={out_path}  figdir={figdir}")
    if args.limit:
        print(f"SMOKE MODE: --limit {args.limit} (train/dev/test proportions)")

    started = time.perf_counter()
    train_mod.set_seed(args.seed)

    # ---- train/dev only ----------------------------------------------------
    train_df, dev_df = _load_train_dev()
    full_train, full_dev = len(train_df), len(dev_df)
    train_cap, dev_cap, test_cap = _proportional_caps(
        args.limit, (full_train, full_dev, EXPECTED_TEST_ROWS)
    )
    if args.limit:
        train_df = _limit_frame(train_df, train_cap, LABELS, "train")
        dev_df = _limit_frame(dev_df, dev_cap, LABELS, "dev")

    train_texts = train_df["text"].tolist()
    dev_texts = dev_df["text"].tolist()
    dev_ids: list[str] = dev_df["id"].astype(str).tolist()
    y_train = train_df[LABELS].to_numpy(dtype=np.float32)
    y_dev = dev_df[LABELS].to_numpy(dtype=np.float32)
    print(f"train={len(train_df):,} dev={len(dev_df):,} labels={len(LABELS)}")

    # ---- model + tokenisation (identical helpers to src/experiment.py) -----
    if args.model == "bilstm":
        prepared = _prepare_bilstm(args, train_texts, dev_texts)
        model: torch.nn.Module = BiLSTMTox(
            vocab_size=len(prepared["vocab"]),
            embed_dim=args.embed_dim,
            hidden=args.hidden,
            dropout=args.dropout,
            num_labels=len(LABELS),
            pretrained_emb=prepared["pretrained_emb"],
            freeze_emb=False,
        )
    else:
        prepared = _prepare_bert(args, train_texts, dev_texts)
        model = BertTox(
            model_name=args.model_name,
            dropout=args.dropout,
            num_labels=len(LABELS),
            pretrained=True,
        )

    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"model parameters: {n_params:,}")

    pos_weight = _pos_weight_values(args.pos_weight, y_train)
    if pos_weight is not None:
        print(f"pos_weight: {pos_weight}")

    train_ds = train_mod.TextDataset(
        prepared["train_ids"], prepared["train_mask"], y_train
    )
    dev_ds = train_mod.TextDataset(prepared["dev_ids"], prepared["dev_mask"], y_dev)

    # The encoded arrays are owned by the datasets now; drop the numpy copies.
    for key in ("train_ids", "train_mask", "dev_ids", "dev_mask"):
        prepared.pop(key, None)

    # ---- train -------------------------------------------------------------
    train_started = time.perf_counter()
    training_complete = False
    history, best_state = train_mod.train_model(
        model,
        train_ds,
        dev_ds,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        pos_weight=pos_weight,
        device=device,
        seed=args.seed,
        optimizer="adamw",
        weight_decay=args.weight_decay,
        labels=LABELS,
        early_stopping_patience=None,
        monitor="mean_roc_auc",
        grad_clip=args.grad_clip,
        num_workers=args.num_workers,
        verbose=True,
    )
    train_seconds = time.perf_counter() - train_started
    model.load_state_dict(best_state)
    training_complete = True

    # ---- dev: inference, thresholds, metrics -------------------------------
    dev_probs = train_mod.predict_probs(
        model,
        dev_ds,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
    )
    if not np.isfinite(dev_probs).all():
        raise RuntimeError("non-finite dev probabilities -- numerics are broken")
    dev_probs = np.clip(dev_probs, 0.0, 1.0)

    tuned = train_mod.tune_thresholds(dev_probs, y_dev, LABELS)
    # Round to the 0.01 grid, exactly as src/experiment.py does.
    thresholds = {label: round(float(value[0]), 4) for label, value in tuned.items()}
    dev_metrics = train_mod.evaluate(dev_probs, y_dev, LABELS, thresholds=thresholds)
    dev_metrics_at_05 = train_mod.evaluate(dev_probs, y_dev, LABELS, thresholds=None)
    _assert_finite_metrics(dev_metrics, "dev_metrics")

    # Keep copies for the optional --probs artefact so the dev calibration plot
    # can be produced later without re-running the model.
    dev_probs_frozen = dev_probs.copy()
    y_dev_frozen = y_dev.copy()

    # ``is_best`` marks every improvement; the winning epoch is the max score.
    best_entry = max(history, key=lambda entry: entry["score"])
    print(
        f"\nbest epoch: {best_entry['epoch']} "
        f"(dev mean_roc_auc={dev_metrics['mean_roc_auc']:.4f})"
    )
    print(
        f"dev mean_roc_auc={dev_metrics['mean_roc_auc']:.4f}  "
        f"macro_f1={dev_metrics['macro_f1']:.4f}  "
        f"(macro_f1@0.5={dev_metrics_at_05['macro_f1']:.4f})"
    )

    # ======================================================================
    # Test split is opened HERE -- after training, dev tuning and metrics.
    # ======================================================================
    # Only what test scoring needs survives; the training tables and their
    # encoded tensors are released before the frozen split is opened.
    assert training_complete, "test split read attempted before training finished"
    n_train, n_dev = len(train_texts), len(dev_texts)
    del train_df, dev_df, train_ds, dev_ds, best_state
    del train_texts, dev_texts, y_train, y_dev, dev_probs
    gc.collect()

    # ``load_splits`` reads all three frozen tables; keep only test and release
    # the freshly-read train/dev copies immediately.
    train_again, dev_again, test_df = load_splits()
    del train_again, dev_again
    if args.limit:
        test_df = _limit_frame(test_df, test_cap, LABELS, "test")

    if args.limit:
        if not (test_cap <= len(test_df) <= test_cap + 2 * len(LABELS)):
            raise RuntimeError(
                f"limited test split has {len(test_df)} rows, expected about {test_cap}"
            )
    elif len(test_df) != EXPECTED_TEST_ROWS:
        raise AssertionError(
            f"test split has {len(test_df):,} rows, expected the frozen "
            f"{EXPECTED_TEST_ROWS:,}; data/processed/test.parquet was rebuilt"
        )

    test_texts = test_df["text"].tolist()
    test_ids_arr = test_df["id"].astype(str).to_numpy()
    y_test = test_df[LABELS].to_numpy(dtype=np.float32)
    n_test = len(test_df)
    test_first_id = str(test_df["id"].iloc[0])
    test_last_id = str(test_df["id"].iloc[-1])
    _assert_split_has_both_classes(y_test, "test")
    print(
        f"test={n_test:,} rows (expected {EXPECTED_TEST_ROWS:,}) "
        f"first_id={test_first_id} last_id={test_last_id}"
    )

    # Encode test with the *training* vocabulary / tokenizer.  For the BiLSTM
    # this is prepared["vocab"]; for BERT the tokenizer is reloaded from the
    # same frozen checkpoint (src.experiment does not return it).
    if args.model == "bilstm":
        test_ids, test_mask = encode(test_texts, prepared["vocab"], args.max_len)
    else:
        test_ids, test_mask = encode_hf(
            test_texts, load_hf_tokenizer(args.model_name), args.max_len
        )
    test_ds = train_mod.TextDataset(test_ids, test_mask, y_test)

    # ---- the single test inference ----------------------------------------
    test_probs = _score_test_once(
        model,
        test_ds,
        batch_size=args.batch_size,
        device=device,
        num_workers=args.num_workers,
    )

    # Two *reporting* operating points over the same frozen probabilities: the
    # dev-tuned thresholds and the pre-registered 0.5 default.  No threshold is
    # tuned on test and the model is never re-run.
    test_metrics = train_mod.evaluate(test_probs, y_test, LABELS, thresholds=thresholds)
    test_metrics_at_05 = train_mod.evaluate(
        test_probs, y_test, LABELS, thresholds=None
    )
    _assert_finite_metrics(test_metrics, "test_metrics")
    _assert_finite_metrics(test_metrics_at_05, "test_metrics_at_0.5")

    confusion = _confusion_counts(test_probs, y_test, thresholds)
    _print_table(test_metrics, "test @ dev-tuned thresholds")
    _print_table(test_metrics_at_05, "test @ 0.5")

    # ---- figures -----------------------------------------------------------
    roc_path = _plot_roc_curves(test_probs, y_test, figdir / ROC_FIGURE)
    confusion_path = _plot_confusion_matrices(
        test_probs, y_test, thresholds, figdir / CONFUSION_FIGURE
    )
    print(f"\nwrote {roc_path} ({roc_path.stat().st_size:,} bytes)")
    print(f"wrote {confusion_path} ({confusion_path.stat().st_size:,} bytes)")

    # ---- JSON --------------------------------------------------------------
    runtime_s = round(time.perf_counter() - started, 2)
    config: dict[str, Any] = {
        "run_name": run_name,
        "model": args.model,
        "max_len": args.max_len,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "hidden": args.hidden if args.model == "bilstm" else None,
        "dropout": args.dropout,
        "embed_dim": args.embed_dim if args.model == "bilstm" else None,
        "pos_weight": args.pos_weight,
        "pos_weight_values": pos_weight,
        "seed": args.seed,
        "optimizer": "adamw",
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "num_workers": args.num_workers,
        "precision": "fp32",
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "label_order": LABELS,
        "n_train": n_train,
        "n_dev": n_dev,
        "n_test": n_test,
        "n_test_expected": EXPECTED_TEST_ROWS,
        "n_params": int(n_params),
        "device": str(device),
        "limit": args.limit,
        "single_shot": True,
        "env": _env_report(device),
        **prepared["config"],
    }

    payload = {
        "run_name": run_name,
        "model": args.model,
        "created_at": _iso_now(),
        "git_sha_or_none": _git_sha(),
        "config": config,
        "history": history,
        "best_epoch": int(best_entry["epoch"]),
        "dev_metrics": dev_metrics,
        "dev_metrics_at_0.5": dev_metrics_at_05,
        "test_metrics": test_metrics,
        "test_metrics_at_0.5": test_metrics_at_05,
        "thresholds": thresholds,
        "confusion": confusion,
        "test_rows": n_test,
        "test_first_id": test_first_id,
        "test_last_id": test_last_id,
        "figures": {"roc": str(roc_path), "confusion": str(confusion_path)},
        "train_seconds": round(train_seconds, 2),
        "runtime_s": runtime_s,
    }

    out_path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"\nwrote {out_path} ({out_path.stat().st_size:,} bytes)"
        f"  runtime_s={runtime_s}  train_seconds={round(train_seconds, 2)}"
    )

    # ---- optional durable artefacts ---------------------------------------
    # Written after the JSON so a checkpoint/probs write failure cannot lose the
    # metrics, and carrying the *test* metrics is safe: selection happened on
    # dev, and these artefacts are for reproduction, not for model choice.
    if args.checkpoint is not None:
        payload["checkpoint"] = str(
            _save_checkpoint(
                model,
                path=Path(args.checkpoint),
                run_name=run_name,
                args=args,
                config=config,
                thresholds=thresholds,
                dev_metrics=dev_metrics,
                test_metrics=test_metrics,
                best_epoch=int(best_entry["epoch"]),
                n_test=n_test,
                test_first_id=test_first_id,
                test_last_id=test_last_id,
                prepared=prepared,
            )
        )
    if args.probs is not None:
        payload["probs"] = str(
            _save_probabilities(
                path=Path(args.probs),
                run_name=run_name,
                config=config,
                thresholds=thresholds,
                test_ids=test_ids_arr,
                test_labels=y_test,
                test_probs=test_probs,
                dev_ids=dev_ids,
                dev_labels=y_dev_frozen,
                dev_probs=dev_probs_frozen,
            )
        )
        out_path.write_text(
            json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
