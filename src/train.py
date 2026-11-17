"""Reusable training / inference / evaluation utilities for toxicity models.

Everything here is deliberately framework-light (no ``Trainer`` API, no CLI)
and runs on CPU tensors, so it can be unit-tested locally on a laptop and
reused unchanged from the Colab notebook.  A typical flow is::

    from src.data import LABELS, load_splits
    from src.models import BiLSTMTox
    from src.train import (TextDataset, set_seed, train_model,
                           predict_probs, tune_thresholds, evaluate)

    train_df, dev_df, test_df = load_splits()
    # encode each split with the tokenizer that belongs to the chosen model
    train_ds = TextDataset(train_ids, train_mask, train_df[LABELS].to_numpy())
    dev_ds = TextDataset(dev_ids, dev_mask, dev_df[LABELS].to_numpy())

    set_seed(42)
    model = BiLSTMTox(vocab_size=len(vocab))
    history, best_state = train_model(model, train_ds, dev_ds, epochs=5,
                                      lr=1e-3, batch_size=32)
    model.load_state_dict(best_state)

    probs = predict_probs(model, dev_ds)
    thresholds = tune_thresholds(probs, dev_df[LABELS].to_numpy(), LABELS)
    metrics = evaluate(probs, dev_df[LABELS].to_numpy(), LABELS,
                       thresholds=thresholds)

The label order below mirrors ``src.data.LABELS``.  It is duplicated here on
purpose so the training/evaluation module has no import-time dependency on the
data-loading module (and can be smoke-tested with random arrays).
"""

from __future__ import annotations

import copy
import random
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "LABELS",
    "TextDataset",
    "set_seed",
    "train_model",
    "predict_probs",
    "tune_thresholds",
    "evaluate",
]

#: Jigsaw label order (kept in sync with ``src.data.LABELS``).
LABELS: List[str] = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


# ---------------------------------------------------------------------------
# Determinism / helpers
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> int:
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs.

    Also disables cuDNN autotuning when CUDA is available.  Returns the seed so
    calls can be chained/inlined.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def _resolve_device(device: Optional[Any]) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _as_array(values: Any) -> np.ndarray:
    """``np.asarray`` that returns a writable array (torch dislikes read-only)."""
    array = np.asarray(values)
    if not array.flags.writeable:
        array = array.copy()
    return array


def _to_ids_tensor(values: Any) -> torch.Tensor:
    """Convert numpy/lists/tensors to a CPU ``long`` tensor."""
    if isinstance(values, torch.Tensor):
        return values.detach().to(device="cpu", dtype=torch.long).contiguous()
    return torch.as_tensor(_as_array(values), dtype=torch.long)


def _to_float_tensor(values: Any) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        return values.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return torch.as_tensor(_as_array(values), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TextDataset(Dataset):
    """Token-id dataset for the toxicity models.

    Parameters
    ----------
    input_ids, attention_mask:
        ``[N, L]`` integer arrays/tensors (padding id ``0`` at masked
        positions).
    labels:
        ``[N, num_labels]`` label matrix, converted to ``float32`` for
        ``BCEWithLogitsLoss``.  May be ``None`` for unlabelled inference data;
        ``__getitem__`` then returns only ``(input_ids, attention_mask)``.

    Each item is ``(input_ids, attention_mask, labels)`` (or the 2-tuple when
    unlabelled).
    """

    def __init__(
        self,
        input_ids: Any,
        attention_mask: Any,
        labels: Optional[Any] = None,
    ) -> None:
        ids = _to_ids_tensor(input_ids)
        mask = _to_ids_tensor(attention_mask)
        if ids.dim() != 2:
            raise ValueError(f"input_ids must be 2-D [N, L], got {tuple(ids.shape)}")
        if mask.shape != ids.shape:
            raise ValueError(
                f"attention_mask {tuple(mask.shape)} must match input_ids "
                f"{tuple(ids.shape)}"
            )
        if ids.shape[0] == 0:
            raise ValueError("TextDataset cannot be empty")

        self.input_ids = ids
        self.attention_mask = mask
        self.labels: Optional[torch.Tensor] = None
        if labels is not None:
            y = _to_float_tensor(labels)
            if y.dim() != 2:
                raise ValueError(
                    f"labels must be 2-D [N, num_labels], got {tuple(y.shape)}"
                )
            if y.shape[0] != ids.shape[0]:
                raise ValueError(
                    f"labels has {y.shape[0]} rows but input_ids has "
                    f"{ids.shape[0]}"
                )
            self.labels = y

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, index: int):
        if self.labels is None:
            return self.input_ids[index], self.attention_mask[index]
        return self.input_ids[index], self.attention_mask[index], self.labels[index]

    @property
    def num_labels(self) -> Optional[int]:
        return None if self.labels is None else int(self.labels.shape[1])


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def _model_num_labels(model: nn.Module, default: int = 6) -> int:
    head = getattr(model, "classifier", None)
    out_features = getattr(head, "out_features", None)
    return int(out_features) if out_features is not None else int(default)


def predict_probs(
    model: nn.Module,
    ds: Dataset,
    batch_size: int = 32,
    device: Optional[Any] = None,
    num_workers: int = 0,
) -> np.ndarray:
    """Run ``model`` over ``ds`` and return sigmoid probabilities ``[N, C]``.

    Labels are ignored when present (the dataset may be unlabelled).  The
    model is switched to ``eval()`` mode and no gradients are recorded.
    """
    device = _resolve_device(device)
    model.to(device)
    model.eval()

    loader = DataLoader(
        ds, batch_size=int(batch_size), shuffle=False, num_workers=int(num_workers)
    )
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            input_ids, attention_mask = batch[0], batch[1]
            logits = model(
                input_ids.to(device, dtype=torch.long),
                attention_mask.to(device, dtype=torch.long),
            )
            chunks.append(torch.sigmoid(logits).float().cpu().numpy())

    if not chunks:  # empty dataset (DataLoader never yields)
        return np.zeros((0, _model_num_labels(model)), dtype=np.float32)
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def _make_optimizer(
    model: nn.Module, name: str, lr: float, weight_decay: float
) -> torch.optim.Optimizer:
    lowered = str(name).lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if lowered == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if lowered == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer {name!r}; use 'adam' or 'adamw'")


def _monitor_score(metrics: Dict[str, Any], monitor: str) -> float:
    value = metrics.get(monitor)
    if value is None:
        raise KeyError(
            f"monitor={monitor!r} is not present in evaluation metrics "
            f"({sorted(metrics)})"
        )
    value = float(value)
    if np.isnan(value):  # e.g. all dev columns single-class -> no ROC-AUC
        value = float(metrics.get("macro_f1", 0.0))
    return value


def train_model(
    model: nn.Module,
    train_ds: TextDataset,
    dev_ds: Optional[TextDataset],
    epochs: int = 1,
    lr: float = 1e-3,
    batch_size: int = 32,
    pos_weight: Optional[Any] = None,
    device: Optional[Any] = None,
    seed: int = 42,
    optimizer: str = "adamw",
    weight_decay: float = 0.0,
    labels: Optional[Sequence[str]] = None,
    early_stopping_patience: Optional[int] = None,
    monitor: str = "mean_roc_auc",
    grad_clip: Optional[float] = None,
    num_workers: int = 0,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    """Train a multi-label classifier with ``BCEWithLogitsLoss``.

    Parameters
    ----------
    model, train_ds:
        Module and *labelled* training dataset.  ``train_ds`` may be labelled
        with any number of columns; e.g. all six Jigsaw labels.
    dev_ds:
        Labelled dev dataset used for per-epoch metrics and checkpoint
        selection.  Required for metrics; ``None`` is allowed for a pure
        training run (best state then follows the training loss).
    epochs, lr, batch_size:
        Standard optimisation hyper-parameters.
    pos_weight:
        6-element tensor/array of positive-class weights for
        ``BCEWithLogitsLoss`` (``None`` = unweighted).  This is the main hook
        for class-imbalance tuning; no value is chosen here.
    device:
        ``torch.device``/string, default auto (CUDA if available else CPU).
    seed:
        Passed through :func:`set_seed`; also seeds the shuffle generator.
    optimizer:
        ``"adamw"`` (default) or ``"adam"``.
    weight_decay:
        Adam/AdamW weight decay.
    labels:
        Label names for per-label metrics; defaults to :data:`LABELS`.
    early_stopping_patience:
        Number of consecutive epochs without ``monitor`` improvement before
        stopping.  ``None`` (default) disables early stopping.
    monitor:
        Metric used to keep the best state / drive early stopping; one of
        ``"mean_roc_auc"`` (default) or ``"macro_f1"``.
    grad_clip:
        Optional max-norm gradient clipping.
    num_workers:
        DataLoader workers (0 is the most reproducible on Windows).
    verbose:
        Print one line per epoch.

    Returns
    -------
    (history, best_state_dict)
        ``history`` is a list of per-epoch dicts with keys ``epoch``,
        ``train_loss``, ``dev`` (the :func:`evaluate` dict on ``dev_ds``),
        ``score`` and ``is_best``.  ``best_state_dict`` is a deep-copied
        state dict of the epoch that maximised ``monitor`` (on the training
        device; CPU in the local setup); load it with
        ``model.load_state_dict(best_state_dict)`` before inference.  The
        model itself is left in its last-epoch state.
    """
    if int(epochs) <= 0:
        raise ValueError("epochs must be positive")
    train_labels = getattr(train_ds, "labels", None)
    if train_labels is None:
        raise ValueError("train_ds must be a labelled TextDataset")
    if train_labels.shape[1] != _model_num_labels(model, train_labels.shape[1]):
        raise ValueError(
            f"train_ds has {train_labels.shape[1]} label columns but the model "
            f"outputs {_model_num_labels(model)}"
        )
    if dev_ds is not None and getattr(dev_ds, "labels", None) is None:
        raise ValueError("dev_ds must be a labelled TextDataset")

    set_seed(seed)
    device = _resolve_device(device)
    model.to(device)

    label_names = list(labels) if labels is not None else list(LABELS)
    if len(label_names) != train_labels.shape[1]:
        raise ValueError(
            f"{len(label_names)} label names but {train_labels.shape[1]} label "
            "columns"
        )
    if monitor not in ("mean_roc_auc", "macro_f1"):
        raise ValueError(
            f"Unsupported monitor {monitor!r}; use 'mean_roc_auc' or 'macro_f1'"
        )

    if pos_weight is not None:
        weight = torch.as_tensor(pos_weight, dtype=torch.float32, device=device)
        if weight.dim() == 0:
            pass
        elif tuple(weight.shape) != (train_labels.shape[1],):
            raise ValueError(
                "pos_weight must be a scalar or have one value per label "
                f"({train_labels.shape[1]})"
            )
    else:
        weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)

    opt = _make_optimizer(model, optimizer, float(lr), float(weight_decay))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=int(num_workers),
        drop_last=False,
    )

    history: List[Dict[str, Any]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_score = -float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            if len(batch) < 3:
                raise ValueError("train_ds must provide labels")
            input_ids, attention_mask, targets = batch[0], batch[1], batch[2]
            input_ids = input_ids.to(device, dtype=torch.long)
            attention_mask = attention_mask.to(device, dtype=torch.long)
            targets = targets.to(device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, targets)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()

            batch_n = int(input_ids.shape[0])
            running_loss += float(loss.detach().cpu()) * batch_n
            seen += batch_n

        train_loss = running_loss / max(seen, 1)

        if dev_ds is not None:
            dev_probs = predict_probs(
                model, dev_ds, batch_size=batch_size, device=device,
                num_workers=num_workers,
            )
            dev_metrics = evaluate(
                dev_probs, dev_ds.labels.numpy(), label_names
            )
            score = _monitor_score(dev_metrics, monitor)
        else:
            dev_metrics = {}
            score = -train_loss  # lower loss is better -> higher score

        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        entry: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev": dev_metrics,
            "score": float(score),
            "is_best": bool(is_best),
        }
        history.append(entry)

        if verbose:
            parts = [f"epoch {epoch}/{int(epochs)}", f"train_loss={train_loss:.4f}"]
            if dev_metrics:
                parts.append(
                    f"dev_macro_f1={dev_metrics['macro_f1']:.4f}"
                    f" dev_mean_roc_auc={dev_metrics['mean_roc_auc']:.4f}"
                )
            parts.append(f"best_epoch={best_epoch}")
            print(" | ".join(parts))

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= int(early_stopping_patience)
        ):
            if verbose:
                print(
                    f"Early stopping at epoch {epoch} (no {monitor} "
                    f"improvement for {epochs_without_improvement} epoch(s))"
                )
            break

    return history, best_state


# ---------------------------------------------------------------------------
# Threshold tuning and evaluation
# ---------------------------------------------------------------------------
def _check_matrix(name: str, values: Any, num_columns: Optional[int] = None) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D [N, C], got shape {arr.shape}")
    if num_columns is not None and arr.shape[1] != num_columns:
        raise ValueError(
            f"{name} has {arr.shape[1]} columns but {num_columns} expected"
        )
    return arr


def tune_thresholds(
    probs: np.ndarray,
    y: np.ndarray,
    labels: Sequence[str],
    grid: np.ndarray = np.arange(0.05, 0.96, 0.01),
) -> Dict[str, Tuple[float, float]]:
    """Pick a per-label sigmoid threshold that maximises that label's F1.

    Thresholds are tuned independently on the dev set, so the result is a
    direct hook for the decision-rule / calibration part of the report.

    Parameters
    ----------
    probs:
        ``[N, C]`` predicted probabilities.
    y:
        ``[N, C]`` binary ground truth.
    labels:
        Column names, length ``C``.
    grid:
        Candidate thresholds (default ``0.05 .. 0.95`` step ``0.01``).

    Returns
    -------
    dict ``label -> (best_threshold, best_f1)``.  Ties keep the lowest
    threshold.  Labels with no positive examples simply get the first grid
    value and F1 0.0.
    """
    probs = _check_matrix("probs", probs)
    y = _check_matrix("y", y, probs.shape[1])
    labels = list(labels)
    if len(labels) != probs.shape[1]:
        raise ValueError(f"{len(labels)} labels but {probs.shape[1]} columns")
    if probs.shape[0] != y.shape[0]:
        raise ValueError("probs and y must have the same number of rows")

    candidates = np.asarray(grid, dtype=np.float64).ravel()
    if candidates.size == 0:
        raise ValueError("grid must not be empty")

    y = (y > 0.5).astype(np.int64)
    results: Dict[str, Tuple[float, float]] = {}
    for column, label in enumerate(labels):
        truth = y[:, column]
        scores = probs[:, column]
        best_threshold = float(candidates[0])
        best_f1 = -1.0
        for threshold in candidates:
            f1 = float(
                f1_score(truth, scores >= threshold, zero_division=0)
            )
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_threshold = float(threshold)
        results[label] = (best_threshold, max(best_f1, 0.0))
    return results


def _resolve_thresholds(
    thresholds: Optional[Any], labels: Sequence[str]
) -> Dict[str, float]:
    """Normalise ``None`` / mapping / sequence / ``tune_thresholds`` output."""
    labels = list(labels)
    if thresholds is None:
        return {label: 0.5 for label in labels}

    if isinstance(thresholds, Mapping):
        resolved: Dict[str, float] = {}
        for label in labels:
            value = thresholds.get(label, 0.5)
            if isinstance(value, (tuple, list, np.ndarray)):
                value = value[0]
            resolved[label] = float(value)
        return resolved

    values = list(thresholds)
    if len(values) != len(labels):
        raise ValueError(
            f"thresholds has {len(values)} values but {len(labels)} labels "
            "were given"
        )
    return {label: float(value) for label, value in zip(labels, values)}


def evaluate(
    probs: np.ndarray,
    y: np.ndarray,
    labels: Sequence[str],
    thresholds: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute multi-label metrics for ``probs`` against ``y``.

    Parameters
    ----------
    probs:
        ``[N, C]`` predicted probabilities (sigmoid output).
    y:
        ``[N, C]`` binary ground truth.
    labels:
        Column names, length ``C``.
    thresholds:
        ``None`` -> 0.5 everywhere; a sequence of ``C`` floats; or a mapping
        ``label -> threshold``.  The mapping returned by
        :func:`tune_thresholds` (``label -> (threshold, f1)``) is also
        accepted.

    Returns
    -------
    dict with
        ``mean_roc_auc``
            Mean of the per-label ROC-AUCs.  Columns containing a single
            class have undefined ROC-AUC and are skipped; ``nan`` if every
            column is single-class.
        ``macro_f1``
            Unweighted mean of the per-label F1 scores at the chosen
            thresholds.
        ``per_label``
            ``{label: {precision, recall, f1, roc_auc, support}}``.
        ``thresholds``
            ``{label: threshold}`` actually used (useful for reports).
    """
    probs = _check_matrix("probs", probs)
    y = _check_matrix("y", y, probs.shape[1])
    labels = list(labels)
    if len(labels) != probs.shape[1]:
        raise ValueError(f"{len(labels)} labels but {probs.shape[1]} columns")
    if probs.shape[0] != y.shape[0]:
        raise ValueError("probs and y must have the same number of rows")

    truth = (y > 0.5).astype(np.int64)
    used_thresholds = _resolve_thresholds(thresholds, labels)

    per_label: Dict[str, Dict[str, Any]] = {}
    f1_scores: List[float] = []
    auc_scores: List[float] = []
    for column, label in enumerate(labels):
        threshold = used_thresholds[label]
        y_true = truth[:, column]
        pred = probs[:, column] >= threshold
        precision = float(precision_score(y_true, pred, zero_division=0))
        recall = float(recall_score(y_true, pred, zero_division=0))
        f1 = float(f1_score(y_true, pred, zero_division=0))
        if y_true.min() == y_true.max():
            # Only one class present in this column -> AUC undefined.
            auc = float("nan")
        else:
            try:
                auc = float(roc_auc_score(y_true, probs[:, column]))
            except ValueError:  # pragma: no cover - sklearn version dependent
                auc = float("nan")
        f1_scores.append(f1)
        if not np.isnan(auc):
            auc_scores.append(auc)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": auc,
            "support": int(y_true.sum()),
        }

    return {
        "mean_roc_auc": float(np.mean(auc_scores)) if auc_scores else float("nan"),
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else float("nan"),
        "per_label": per_label,
        "thresholds": used_thresholds,
    }
