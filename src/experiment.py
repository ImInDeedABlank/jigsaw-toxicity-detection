"""End-to-end experiment runner: tokenise -> train -> tune thresholds -> JSON.

One invocation produces one durable artefact pair::

    results/<run_name>.json      # config, per-epoch history, dev metrics, thresholds
    checkpoints/<run_name>.pt    # best-on-dev weights (+ vocab for the LSTM)

The **test split is never read**, let alone scored.  ``load_splits()`` returns it
and the third value is deliberately discarded: ``test.parquet`` is reserved for a
single final scoring once the architecture/hyper-parameters are frozen.

Model selection is by dev ``mean_roc_auc`` (the monitor handed to
:func:`src.train.train_model`); the reported ``macro_f1`` uses per-label
thresholds tuned on dev with :func:`src.train.tune_thresholds`.

Usage
-----
>>> python -m src.experiment --model bilstm --out results/bilstm.json
>>> python -m src.experiment --model bert --out results/bert.json

Precision: training runs in fp32.  ``src/train.py`` has no automatic
mixed-precision path (the loss is computed inside its own loop), and this
runner deliberately does not modify that module's semantics, so ``config.
precision`` records ``"fp32"`` for every run.

Extras kept out of the required CLI but useful operationally: ``--limit`` (smoke
tests only), ``--no-glove`` (train the LSTM from scratch), ``--device``,
``--num-workers``, ``--weight-decay``, ``--grad-clip``, ``--vocab-min-freq``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from src import train as train_mod
from src.data import LABELS, PROJECT_ROOT, load_splits
from src.models import BertTox, BiLSTMTox
from src.text import (
    build_vocab,
    encode,
    encode_hf,
    load_glove,
    load_hf_tokenizer,
    tokenize,
)

__all__ = ["build_parser", "main"]

RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_GLOVE_NAME = "glove.6B.100d.txt"

#: Where to look for the cached GloVe file, most specific first.  ``--glove-path``
#: and ``$GLOVE_PATH`` take precedence over these.
GLOVE_CANDIDATES: tuple[Path, ...] = (
    Path("/content/glove") / DEFAULT_GLOVE_NAME,
    PROJECT_ROOT / "data" / "glove" / DEFAULT_GLOVE_NAME,
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str | None:
    """``git rev-parse HEAD`` for the repo containing this file, or ``None``."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # git missing / hung
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else None


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy/Path/NaN values into strict-JSON-safe objects."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    return value


@contextmanager
def _epoch_timer(module: Any) -> Iterator[list[float]]:
    """Record when each epoch's dev evaluation starts.

    ``train_model`` prints per-epoch metrics but does not timestamp them.  It
    calls ``predict_probs`` from its own module globals exactly once per epoch,
    so wrapping that name is enough to recover epoch durations without touching
    the training code.  The yielded list collects ``time.perf_counter()`` marks.
    """
    marks: list[float] = []
    original = module.predict_probs

    def _timed(*args: Any, **kwargs: Any) -> np.ndarray:
        marks.append(time.perf_counter())
        return original(*args, **kwargs)

    module.predict_probs = _timed  # type: ignore[assignment]
    try:
        yield marks
    finally:
        module.predict_probs = original  # type: ignore[assignment]


def _resolve_glove_path(explicit: str | Path | None) -> Path | None:
    """First existing GloVe path from the CLI flag, $GLOVE_PATH, then defaults."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_path = os.environ.get("GLOVE_PATH")
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend(GLOVE_CANDIDATES)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _env_report(device: torch.device) -> dict[str, Any]:
    """Versions of everything that can change a number between machines."""
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "gpu": None,
        "transformers": None,
    }
    if torch.cuda.is_available():
        report["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    try:
        import transformers

        report["transformers"] = transformers.__version__
    except ImportError:  # pragma: no cover - LSTM-only environment
        pass
    return report


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.experiment",
        description="Train one toxicity model, tune dev thresholds, write JSON.",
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
        "--out", type=Path, default=None, help="metrics JSON (results/<run>.json)"
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="checkpoint stem; default derived from --out, else model+hyper-params",
    )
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
        help="SMOKE TESTS ONLY: use the first N rows of train and dev",
    )
    return parser


def _default_run_name(args: argparse.Namespace, lr: float, batch_size: int) -> str:
    return f"{args.model}_len{args.max_len}_ep{args.epochs}_lr{lr:g}_bs{batch_size}_seed{args.seed}"


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def _prepare_bilstm(
    args: argparse.Namespace,
    train_texts: Sequence[str],
    dev_texts: Sequence[str],
) -> dict[str, Any]:
    """Vocabulary + optional GloVe matrix + encoded splits for the BiLSTM."""
    started = time.perf_counter()
    vocab = build_vocab(
        train_texts,
        min_freq=args.vocab_min_freq,
        lower=True,
        max_size=args.vocab_max_size,
    )
    build_s = time.perf_counter() - started

    length_stats: dict[str, Any] = {}
    lengths = np.fromiter(
        (len(tokenize(text)) for text in train_texts), dtype=np.int64, count=len(train_texts)
    )
    if lengths.size:
        length_stats = {
            "train_mean_tokens": round(float(lengths.mean()), 3),
            "train_p95_tokens": float(np.percentile(lengths, 95)),
            "train_max_tokens": int(lengths.max()),
            "train_frac_truncated": round(float((lengths > args.max_len).mean()), 5),
        }

    glove_stats: dict[str, Any] | None = None
    pretrained_emb = None
    glove_path = None if args.no_glove else _resolve_glove_path(args.glove_path)
    if not args.no_glove:
        if glove_path is None:
            raise SystemExit(
                "No GloVe file found.  Pass --glove-path, set $GLOVE_PATH, place it "
                f"at {GLOVE_CANDIDATES[0]}, or use --no-glove to train embeddings "
                "from scratch."
            )
        pretrained_emb, glove_stats = load_glove(
            glove_path, vocab, embed_dim=args.embed_dim
        )

    train_ids, train_mask = encode(train_texts, vocab, args.max_len)
    dev_ids, dev_mask = encode(dev_texts, vocab, args.max_len)

    return {
        "vocab": vocab,
        "pretrained_emb": pretrained_emb,
        "train_ids": train_ids,
        "train_mask": train_mask,
        "dev_ids": dev_ids,
        "dev_mask": dev_mask,
        "config": {
            "vocab_size": len(vocab),
            "vocab_min_freq": args.vocab_min_freq,
            "vocab_max_size": args.vocab_max_size,
            "embed_dim": args.embed_dim,
            "glove": glove_stats,
            "glove_path": str(glove_path) if glove_path else None,
            "token_stats": length_stats,
            "vocab_build_s": round(build_s, 2),
        },
    }


def _prepare_bert(
    args: argparse.Namespace,
    train_texts: Sequence[str],
    dev_texts: Sequence[str],
) -> dict[str, Any]:
    """WordPiece tokenizer + encoded splits for the transformer."""
    started = time.perf_counter()
    tokenizer = load_hf_tokenizer(args.model_name)
    train_ids, train_mask = encode_hf(train_texts, tokenizer, args.max_len)
    dev_ids, dev_mask = encode_hf(dev_texts, tokenizer, args.max_len)
    return {
        "vocab": None,
        "pretrained_emb": None,
        "train_ids": train_ids,
        "train_mask": train_mask,
        "dev_ids": dev_ids,
        "dev_mask": dev_mask,
        "config": {
            "model_name": args.model_name,
            "tokenizer": type(tokenizer).__name__,
            "vocab_size": int(len(tokenizer)),
            "tokenize_s": round(time.perf_counter() - started, 2),
        },
    }


def _pos_weight_values(kind: str, labels: np.ndarray) -> list[float] | None:
    """Per-label ``n_neg / n_pos`` for ``BCEWithLogitsLoss`` (or ``None``)."""
    if kind == "none":
        return None
    positives = labels.astype(np.float64).sum(axis=0)
    negatives = labels.shape[0] - positives
    weights = np.divide(
        negatives, positives, out=np.ones_like(positives), where=positives > 0
    )
    return [round(float(weight), 6) for weight in weights]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # ---- model-specific defaults ------------------------------------------
    defaults = {
        "bilstm": {"epochs": 5, "lr": 1e-3, "batch_size": 256, "weight_decay": 0.0,
                   "grad_clip": None},
        "bert": {"epochs": 3, "lr": 2e-5, "batch_size": 32, "weight_decay": 0.01,
                 "grad_clip": 1.0},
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

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    run_name = args.run_name or (
        args.out.stem if args.out else _default_run_name(args, args.lr, args.batch_size)
    )
    out_path = Path(args.out) if args.out else RESULTS_DIR / f"{run_name}.json"
    ckpt_path = CHECKPOINT_DIR / f"{run_name}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== run {run_name} ({args.model}) on {device} ===")
    print(f"out={out_path}  checkpoint={ckpt_path}")

    started = time.perf_counter()
    train_mod.set_seed(args.seed)

    # ---- data --------------------------------------------------------------
    train_df, dev_df, _test_df = load_splits()  # _test_df intentionally unused
    if args.limit:
        train_df = train_df.iloc[: args.limit].reset_index(drop=True)
        dev_df = dev_df.iloc[: max(1, args.limit // 4)].reset_index(drop=True)
        print(f"SMOKE MODE: train={len(train_df)} dev={len(dev_df)}")

    train_texts = train_df["text"].tolist()
    dev_texts = dev_df["text"].tolist()
    y_train = train_df[LABELS].to_numpy(dtype=np.float32)
    y_dev = dev_df[LABELS].to_numpy(dtype=np.float32)
    print(f"train={len(train_df):,} dev={len(dev_df):,} labels={len(LABELS)}")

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

    n_params = sum(p.numel() for p in model.parameters())
    print(f"model parameters: {n_params:,}")

    pos_weight = _pos_weight_values(args.pos_weight, y_train)
    if pos_weight is not None:
        print(f"pos_weight: {pos_weight}")

    train_ds = train_mod.TextDataset(prepared["train_ids"], prepared["train_mask"], y_train)
    dev_ds = train_mod.TextDataset(prepared["dev_ids"], prepared["dev_mask"], y_dev)

    # ---- train -------------------------------------------------------------
    train_started = time.perf_counter()
    with _epoch_timer(train_mod) as marks:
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

    epoch_periods: list[float] = []
    previous = train_started
    for mark in marks:
        epoch_periods.append(round(mark - previous, 2))
        previous = mark

    model.load_state_dict(best_state)

    # ---- dev inference, thresholds, metrics --------------------------------
    dev_probs = train_mod.predict_probs(
        model, dev_ds, batch_size=args.batch_size, device=device,
        num_workers=args.num_workers,
    )
    if not np.isfinite(dev_probs).all():
        raise RuntimeError("non-finite dev probabilities -- numerics are broken")
    dev_probs = np.clip(dev_probs, 0.0, 1.0)

    tuned = train_mod.tune_thresholds(dev_probs, y_dev, LABELS)
    # Round to the 0.01 grid so the JSON does not carry float noise
    # (0.4100000000000001); evaluate() then uses exactly the saved values.
    thresholds = {label: round(float(value[0]), 4) for label, value in tuned.items()}
    dev_metrics = train_mod.evaluate(dev_probs, y_dev, LABELS, thresholds=thresholds)
    dev_metrics_at_05 = train_mod.evaluate(dev_probs, y_dev, LABELS, thresholds=None)

    # ``is_best`` is set on every epoch that *improved* the monitor, so the
    # winning epoch is the one with the highest score, not the first flag.
    best_entry = max(history, key=lambda entry: entry["score"])

    support_sum = int(sum(block["support"] for block in dev_metrics["per_label"].values()))
    print()
    print(f"best epoch: {best_entry['epoch']} (dev mean_roc_auc={dev_metrics['mean_roc_auc']:.4f})")
    print(f"dev mean_roc_auc={dev_metrics['mean_roc_auc']:.4f}  macro_f1={dev_metrics['macro_f1']:.4f}")
    print(f"dev support sum={support_sum} over {len(dev_df)} rows")
    for label in LABELS:
        block = dev_metrics["per_label"][label]
        print(
            f"  {label:<14} auc={block['roc_auc']:.4f} f1={block['f1']:.4f} "
            f"p={block['precision']:.4f} r={block['recall']:.4f} "
            f"thr={thresholds[label]:.2f} support={block['support']}"
        )

    # ---- artefacts ---------------------------------------------------------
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
        "pos_weight": args.pos_weight,
        "pos_weight_values": pos_weight,
        "seed": args.seed,
        "optimizer": "adamw",
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "num_workers": args.num_workers,
        "precision": "fp32",
        "label_order": LABELS,
        "n_train": len(train_df),
        "n_dev": len(dev_df),
        "n_params": int(n_params),
        "device": str(device),
        "env": _env_report(device),
        **prepared["config"],
    }

    payload = {
        "run_name": run_name,
        "model": args.model,
        "created_at": _iso_now(),
        "config": config,
        "history": history,
        "best_epoch": int(best_entry["epoch"]),
        "dev_metrics": dev_metrics,
        "dev_metrics_at_0.5": dev_metrics_at_05,
        "thresholds": thresholds,
        "dev_rows": len(dev_df),
        "dev_support_sum": support_sum,
        "epoch_periods_s": epoch_periods,
        "train_seconds": round(train_seconds, 2),
        "runtime_s": runtime_s,
        "git_sha_or_none": _git_sha(),
        "checkpoint": str(ckpt_path),
        "glove_path": config.get("glove_path"),
    }

    checkpoint: dict[str, Any] = {
        "run_name": run_name,
        "model": args.model,
        "state_dict": {
            key: value.detach().cpu() for key, value in best_state.items()
        },
        "config": config,
        "label_order": LABELS,
        "thresholds": thresholds,
        "dev_metrics": dev_metrics,
        "max_len": args.max_len,
        "vocab_tokens": list(prepared["vocab"]) if prepared["vocab"] else None,
        "embed_dim": args.embed_dim if args.model == "bilstm" else None,
        "model_name": args.model_name if args.model == "bert" else None,
    }
    torch.save(checkpoint, ckpt_path)
    out_path.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"wrote {ckpt_path} ({ckpt_path.stat().st_size:,} bytes)")
    print(f"runtime_s={runtime_s}  epoch_periods_s={epoch_periods}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
