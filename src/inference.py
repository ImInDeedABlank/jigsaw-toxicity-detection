"""Load a saved toxicity checkpoint and label new comments -- no retraining.

This is the inference path behind the notebook's "Try it" cell and the CLI.
It is deliberately independent of ``src.experiment`` / ``src.final_eval``: a
checkpoint written by either of those carries everything needed to rebuild the
model (``state_dict``, architecture config, LSTM vocabulary or Hugging Face
model name, label order, ``max_len`` and the dev-tuned per-label thresholds), so
``load_bundle`` only has to read the file, not the training code.

Usage
-----
>>> from src.inference import load_bundle, label_comments
>>> bundle = load_bundle("checkpoints/final_bert.pt")
>>> label_comments(bundle, ["Thanks for fixing the citation on this page"])
[{'text': '...', 'labels': [], 'probabilities': {...}, 'clean': True}]

CLI::

    python -m src.inference --checkpoint checkpoints/final_bert.pt \\
        --text "This edit is stupid and so are you"
    python -m src.inference --checkpoint checkpoints/final_bilstm.pt --json \\
        --text "..." --text "..."

The device defaults to CPU: a single comment is too small to benefit from a
GPU, and CPU inference keeps the demo reproducible on any machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src import train as train_mod
from src.data import LABELS
from src.models import BertTox, BiLSTMTox
from src.text import PAD_TOKEN, encode, encode_hf, load_hf_tokenizer
from src.train import TextDataset

__all__ = ["load_bundle", "predict", "label_comments", "format_prediction", "main"]

#: ``predict`` / the dataset reuse ``src.train.TextDataset`` which needs a label
#: matrix; inference has no labels, so one all-zero row is used instead.
_DUMMY_LABELS = np.zeros((1, len(LABELS)), dtype=np.float32)


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device:
        return torch.device(device)
    return torch.device("cpu")


def load_bundle(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Rebuild a trained model (and its preprocessing) from a ``.pt`` artefact.

    Returns a dict with keys ``model`` (in ``eval`` mode), ``kind``
    (``"bilstm"`` or ``"bert"``), ``max_len``, ``thresholds``, ``labels``,
    ``meta`` (the checkpoint's config/metrics) and one of ``vocab`` /
    ``tokenizer``.  Missing architecture fields fail loudly instead of silently
    falling back to a default that would produce wrong predictions.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"{path} is not a toxicity checkpoint (no 'state_dict')")

    device = _resolve_device(device)
    kind = checkpoint.get("model")
    if kind not in ("bilstm", "bert"):
        raise ValueError(f"{path}: unknown model kind {kind!r}")

    config: dict[str, Any] = checkpoint.get("config") or {}
    max_len = int(checkpoint.get("max_len", config.get("max_len", 256)))
    thresholds = checkpoint.get("thresholds")
    if not thresholds:
        raise ValueError(f"{path}: checkpoint has no per-label thresholds")
    threshold_map = {label: float(thresholds[label]) for label in LABELS}

    if kind == "bilstm":
        tokens = checkpoint.get("vocab_tokens")
        if not tokens:
            raise ValueError(f"{path}: BiLSTM checkpoint has no vocabulary")
        vocab = {token: index for index, token in enumerate(tokens)}
        if vocab.get(PAD_TOKEN) != 0:
            raise ValueError(f"{path}: vocabulary row 0 is not {PAD_TOKEN!r}")
        model: torch.nn.Module = BiLSTMTox(
            vocab_size=len(vocab),
            embed_dim=int(checkpoint.get("embed_dim") or config.get("embed_dim", 100)),
            hidden=int(config.get("hidden", 128)),
            dropout=float(config.get("dropout", 0.3)),
            num_labels=len(LABELS),
        )
        tokenizer = None
    else:
        model_name = checkpoint.get("model_name") or config.get("model_name")
        if not model_name:
            raise ValueError(f"{path}: DistilBERT checkpoint has no model_name")
        model = BertTox(
            model_name=str(model_name),
            dropout=float(config.get("dropout", 0.3)),
            num_labels=len(LABELS),
            pretrained=True,
        )
        tokenizer = load_hf_tokenizer(str(model_name))
        vocab = None

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    return {
        "model": model,
        "kind": kind,
        "device": device,
        "max_len": max_len,
        "thresholds": threshold_map,
        "labels": list(checkpoint.get("label_order") or LABELS),
        "vocab": vocab,
        "tokenizer": tokenizer,
        "meta": {
            "run_name": checkpoint.get("run_name"),
            "created_at": checkpoint.get("created_at"),
            "git_sha_or_none": checkpoint.get("git_sha_or_none"),
            "config": config,
            "dev_metrics": checkpoint.get("dev_metrics"),
            "test_metrics": checkpoint.get("test_metrics"),
            "path": str(path),
        },
    }


@torch.no_grad()
def predict(
    bundle: dict[str, Any],
    texts: Sequence[str],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Per-label probabilities for new comments, shape ``[len(texts), 6]``.

    The comments are cleaned exactly like the training data before tokenising
    (URLs -> ``__url__``, IPs -> ``__ip__``, whitespace collapsed), so the demo
    behaves like the pipeline rather than a lookalike.
    """
    from src.data import clean

    texts = [clean(text) for text in texts]
    if bundle["kind"] == "bilstm":
        ids, mask = encode(texts, bundle["vocab"], bundle["max_len"])
    else:
        ids, mask = encode_hf(texts, bundle["tokenizer"], bundle["max_len"])

    dataset = TextDataset(ids, mask, _DUMMY_LABELS if len(texts) == 1 else
                          np.zeros((len(texts), len(LABELS)), dtype=np.float32))
    probs = train_mod.predict_probs(
        bundle["model"],
        dataset,
        batch_size=batch_size,
        device=bundle["device"],
        num_workers=0,
    )
    return np.clip(probs, 0.0, 1.0)


def label_comments(
    bundle: dict[str, Any],
    texts: Sequence[str],
    *,
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Decide labels for each comment at the checkpoint's dev-tuned thresholds.

    ``threshold`` overrides every per-label threshold with one fixed value
    (the pre-registered 0.5 operating point, useful for comparison).  A comment
    with no label above its threshold is reported as ``clean``.
    """
    texts = list(texts)
    probabilities = predict(bundle, texts)
    results: list[dict[str, Any]] = []
    for row, text in zip(probabilities, texts):
        per_label = {label: float(prob) for label, prob in zip(LABELS, row)}
        if threshold is None:
            flags = [label for label in LABELS if per_label[label] >= bundle["thresholds"][label]]
        else:
            flags = [label for label in LABELS if per_label[label] >= float(threshold)]
        results.append(
            {
                "text": text,
                "labels": flags,
                "probabilities": per_label,
                "clean": not flags,
            }
        )
    return results


def format_prediction(result: dict[str, Any]) -> str:
    """One-line human-readable summary plus the top three probabilities."""
    top = sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True)[:3]
    top_text = ", ".join(f"{label} {prob:.3f}" for label, prob in top)
    if result["clean"]:
        verdict = "clean"
    else:
        verdict = "flagged: " + " + ".join(result["labels"])
    return f"{verdict}  (top: {top_text})"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.inference",
        description="Label new comments with a saved toxicity checkpoint.",
    )
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="path to a .pt checkpoint (final_bert / final_bilstm)")
    parser.add_argument("--text", action="append", default=None,
                        help="comment to label; repeat for several")
    parser.add_argument("--threshold", type=float, default=None,
                        help="fixed threshold for every label (default: dev-tuned)")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    texts = args.text or [line for line in sys.stdin.read().splitlines() if line.strip()]
    if not texts:
        build_parser().error("provide --text or pipe one comment per line on stdin")

    bundle = load_bundle(args.checkpoint, device=args.device)
    results = label_comments(bundle, texts, threshold=args.threshold)
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"checkpoint: {args.checkpoint}  ({bundle['kind']}, max_len={bundle['max_len']})")
        for result, _ in zip(results, texts):
            print(f"\n  {result['text'][:120]}")
            print(f"  -> {format_prediction(result)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
