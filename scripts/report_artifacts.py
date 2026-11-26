"""Build every report figure and table from the frozen result artefacts.

Inputs (read-only): ``results/*.json``, ``results/predictions/*.npz``.
Outputs:

* ``figures/comparison_roc_test.png``      per-label ROC, both models, test split
* ``figures/comparison_confusion_test.png`` 2x6 confusion matrices, test split
* ``figures/calibration_test.png``         reliability diagrams, dev vs test
* ``figures/grid_bilstm.png``              Table 4, BiLSTM axes
* ``figures/grid_bert.png``                Table 4, DistilBERT axes
* ``figures/length_study.png``             max_len 256 -> 32, both models
* ``figures/test_dev_shift.png``           per-label dev vs test AUC / F1
* ``results/FINAL_TABLES.md``              every table the report needs
* ``results/final_comparison.json``        compact two-model summary

The script never trains and never scores the test split: it only re-plots the
saved probabilities, so re-running it cannot change a number.

Usage: ``python scripts/report_artifacts.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
FIGURES = ROOT / "figures"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
COLORS = {"final_bilstm": "#1f77b4", "final_bert": "#d62728"}
PRETTY = {"final_bilstm": "BiLSTM + GloVe (h256)", "final_bert": "DistilBERT"}
MARKERS = {"final_bilstm": "o", "final_bert": "s"}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_json(name: str) -> dict[str, Any] | None:
    path = RESULTS / f"{name}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print(f"WARN: unreadable JSON {path}")
        return None


def load_probs(name: str) -> dict[str, np.ndarray] | None:
    path = PREDICTIONS / f"{name}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def experiment_runs() -> list[dict[str, Any]]:
    """Every results JSON that has dev metrics (sweeps, length runs, finals)."""
    runs = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.name in ("final_comparison.json", "table_data.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "dev_metrics" not in payload:
            continue
        payload.setdefault("name", payload.get("run_name") or path.stem)
        runs.append(payload)
    return runs


def metric(run: dict[str, Any], key: str, default: float = float("nan")) -> float:
    value = run.get("dev_metrics", {}).get(key)
    if value is None:
        return default
    return float(value)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def figure_comparison_roc(runs: list[dict[str, Any]] | None = None) -> Path | None:
    probs = {name: load_probs(name) for name in COLORS}
    if any(value is None for value in probs.values()):
        print("skip comparison ROC: missing prediction files")
        return None

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6))
    for ax, (column, label) in zip(axes.flat, enumerate(LABELS)):
        for name, data in probs.items():
            truth = (data["test_labels"][:, column] > 0.5).astype(np.int64)
            fpr, tpr, _ = roc_curve(truth, data["test_probs"][:, column])
            score = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=2.0, color=COLORS[name],
                    label=f"{PRETTY[name]} (AUC {score:.4f})")
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1.0)
        support = int((probs["final_bert"]["test_labels"][:, column] > 0.5).sum())
        ax.set_title(f"{label}  (n+ = {support:,})", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.005)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("False positive rate")
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate")
    fig.suptitle("Per-label ROC curves on the official test split", fontsize=13)
    fig.tight_layout()
    path = FIGURES / "comparison_roc_test.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_comparison_confusion(runs: list[dict[str, Any]] | None = None) -> Path | None:
    probs = {name: load_probs(name) for name in COLORS}
    if any(value is None for value in probs.values()):
        print("skip comparison confusion: missing prediction files")
        return None
    fig, axes = plt.subplots(2, 6, figsize=(16.4, 6.0))
    for row, (name, data) in enumerate(probs.items()):
        thresholds = data["thresholds"]
        for column, label in enumerate(LABELS):
            ax = axes[row, column]
            truth = (data["test_labels"][:, column] > 0.5).astype(np.int64)
            predicted = (data["test_probs"][:, column] >= thresholds[column]).astype(np.int64)
            matrix = confusion_matrix(truth, predicted, labels=[0, 1])
            ax.imshow(matrix, cmap="Blues")
            for r in range(2):
                for c in range(2):
                    value = int(matrix[r, c])
                    ax.text(c, r, f"{value:,}", ha="center", va="center",
                            fontsize=9, color="white" if value > matrix.max() / 2 else "black")
            ax.set_xticks([0, 1], ["neg", "pos"], fontsize=7)
            ax.set_yticks([0, 1], ["neg", "pos"], fontsize=7)
            if row == 0:
                ax.set_title(label, fontsize=10)
            if column == 0:
                ax.set_ylabel(PRETTY[name], fontsize=9)
            ax.text(0.02, -0.32, f"thr={thresholds[column]:.2f}", transform=ax.transAxes,
                    fontsize=7)
    fig.suptitle("Confusion matrices at dev-tuned thresholds (official test split)", fontsize=13)
    fig.tight_layout()
    path = FIGURES / "comparison_confusion_test.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _reliability(probs: np.ndarray, truth: np.ndarray, bins: int = 10,
                 min_count: int = 200) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform-bin reliability curve pooled over labels and rows.

    Equal-frequency bins are uninformative here: about 90% of comments are clean,
    so most quantile bins collapse onto the same near-zero mean probability.  A
    uniform grid over [0, 1] keeps the interesting mid/high-probability region
    visible, and empty (or tiny) bins are skipped.
    """
    flat_p = probs.reshape(-1)
    flat_y = (truth.reshape(-1) > 0.5).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(flat_p, edges) - 1, 0, bins - 1)
    means, observed, sizes = [], [], []
    for index in range(bins):
        mask = indices == index
        count = int(mask.sum())
        if count < min_count:
            continue
        means.append(float(flat_p[mask].mean()))
        observed.append(float(flat_y[mask].mean()))
        sizes.append(count)
    return np.asarray(means), np.asarray(observed), np.asarray(sizes)


def figure_calibration(runs: list[dict[str, Any]] | None = None) -> Path | None:
    probs = {name: load_probs(name) for name in COLORS}
    if any(value is None for value in probs.values()):
        print("skip calibration: missing prediction files")
        return None
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    for row, (name, data) in enumerate(probs.items()):
        for column, (split, key_p, key_y) in enumerate(
            (("dev", "dev_probs", "dev_labels"), ("test", "test_probs", "test_labels"))
        ):
            ax = axes[row, column]
            x, y, sizes = _reliability(data[key_p], data[key_y])
            ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1.0)
            ax.plot(x, y, marker="o", linewidth=1.8, color=COLORS[name])
            ax.fill_between(x, y, x, color=COLORS[name], alpha=0.12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25)
            ax.set_title(f"{PRETTY[name]} — {split}", fontsize=10)
            ax.set_xlabel("mean predicted probability")
            ax.set_ylabel("observed positive rate")
    fig.suptitle("Reliability diagrams, all six labels pooled\n"
                 "(below the diagonal = over-confident)", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "calibration_test.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _grid_value(run: dict[str, Any], keys: tuple[str, ...]) -> Any:
    config = run.get("config", {})
    for key in keys:
        if key in config and config[key] is not None:
            return config[key]
    return None


def figure_grid_bilstm(runs: list[dict[str, Any]]) -> Path | None:
    cells = []
    for run in runs:
        if run.get("model") != "bilstm" or "test_metrics" in run:
            continue
        name = str(run.get("name", ""))
        if not name.startswith("bilstm"):
            continue
        width = _grid_value(run, ("hidden",))
        lr = _grid_value(run, ("lr",))
        dropout = _grid_value(run, ("dropout",))
        pos_weight = _grid_value(run, ("pos_weight",)) or "none"
        if width is None or lr is None:
            continue
        cells.append({"name": name, "width": int(width), "lr": str(lr),
                      "dropout": 0.3 if dropout is None else float(dropout),
                      "pos_weight": pos_weight,
                      "auc": metric(run, "mean_roc_auc"),
                      "f1": metric(run, "macro_f1")})
    if not cells:
        print("skip grid_bilstm: no BiLSTM cells")
        return None

    width_lr = [cell for cell in cells
                if cell["name"] in {
                    "bilstm_h64_lr1e-3", "bilstm_h64_lr5e-4",
                    "bilstm_h128_lr1e-3", "bilstm_h128_lr5e-4",
                    "bilstm_h256_lr1e-3", "bilstm_h256_lr5e-4",
                }]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for axis, key, title in ((axes[0], "auc", "Dev mean ROC-AUC"), (axes[1], "f1", "Dev macro-F1 (tuned)")):
        for lr, style in (("1e-3", "-o"), ("5e-4", "--s")):
            rows = sorted((cell for cell in width_lr if cell["lr"] == lr),
                          key=lambda cell: cell["width"])
            if not rows:
                continue
            axis.plot([cell["width"] for cell in rows], [cell[key] for cell in rows],
                      style, linewidth=1.8, label=f"lr = {lr}")
            for cell in rows:
                axis.annotate(f"{cell[key]:.3f}", (cell["width"], cell[key]),
                              textcoords="offset points", xytext=(0, 8),
                              ha="center", fontsize=7.5, color="#4a4a4a")
        axis.set_xlabel("BiLSTM hidden width")
        axis.set_ylabel(title)
        axis.set_xticks([64, 128, 256])
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("BiLSTM grid: width x learning rate (dropout 0.3, no class weight)", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "grid_bilstm.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_grid_bilstm_variants(runs: list[dict[str, Any]]) -> Path | None:
    """Dropout + class-weight ablation at the best width (h256 / 1e-3)."""
    by_name = {str(run.get("name")): run for run in runs}
    specs = [
        ("bilstm_h256_lr1e-3_d0.2", "dropout 0.2"),
        ("bilstm_h256_lr1e-3", "dropout 0.3"),
        ("bilstm_h256_lr1e-3_d0.5", "dropout 0.5"),
        ("bilstm_h256_lr1e-3_cw", "dropout 0.3 + class weight"),
    ]
    rows = [(label, by_name.get(name)) for name, label in specs]
    rows = [(label, run) for label, run in rows if run is not None]
    if len(rows) < 2:
        print("skip grid_bilstm_variants: missing cells")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    index = np.arange(len(rows))
    labels = [label for label, _ in rows]
    aucs = [metric(run, "mean_roc_auc") for _, run in rows]
    f1s = [metric(run, "macro_f1") for _, run in rows]
    axes[0].bar(index, aucs, 0.55, color="#4c72b0")
    axes[1].bar(index, f1s, 0.55, color="#dd8452")
    for axis, values, title, floor in (
        (axes[0], aucs, "Dev mean ROC-AUC", min(aucs) - 0.01),
        (axes[1], f1s, "Dev macro-F1 (tuned)", max(0.0, min(f1s) - 0.08)),
    ):
        axis.set_xticks(index, labels, fontsize=8.5)
        axis.set_ylim(floor, max(values) + 0.02)
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=0.25)
        for position, value in zip(index, values):
            axis.text(position, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("BiLSTM h256 / lr 1e-3: dropout and class-weight ablation (dev)", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "grid_bilstm_variants.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_grid_bert(runs: list[dict[str, Any]]) -> Path | None:
    rows = []
    seen: set[str] = set()
    for run in runs:
        if run.get("model") != "bert" or "test_metrics" in run:
            continue
        name = str(run.get("name", ""))
        if not name.startswith(("bert", "probe")):
            continue
        if "_len" in name:
            continue
        # The A10 probe run is the same configuration as bert_lr2e-5_ep2; its
        # result file overwrote that name, so label it by its configuration.
        if name.startswith("probe"):
            name = "bert_lr2e-5_ep2"
        if name in seen:  # probe_bert_a10.json duplicates bert_lr2e-5_ep2.json
            continue
        seen.add(name)
        rows.append({"name": name, "auc": metric(run, "mean_roc_auc"),
                     "f1": metric(run, "macro_f1")})
    if not rows:
        print("skip grid_bert")
        return None
    rows.sort(key=lambda row: row["auc"], reverse=True)
    labels = [row["name"] for row in rows]
    index = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    for axis, key, colour, title in (
        (axes[0], "auc", "#4c72b0", "Dev mean ROC-AUC"),
        (axes[1], "f1", "#dd8452", "Dev macro-F1 (tuned)"),
    ):
        values = [row[key] for row in rows]
        axis.barh(index, values, 0.55, color=colour)
        axis.set_yticks(index, labels, fontsize=8.5)
        axis.invert_yaxis()
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", alpha=0.25)
        axis.set_xlim(min(values) - 0.01, max(values) + 0.01)
        for position, value in zip(index, values):
            axis.text(value, position, f" {value:.4f}", va="center", fontsize=7.5)
    fig.suptitle("DistilBERT grid: lr / epochs / batch / class weight (dev)", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "grid_bert.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_length_study(runs: list[dict[str, Any]]) -> Path | None:
    by_name = {str(run.get("name")): run for run in runs}
    series = {
        "bilstm": ["bilstm_baseline", "bilstm_len128", "bilstm_len64", "bilstm_len32"],
        "bert": ["bert_baseline", "bert_len128", "bert_len64", "bert_len32"],
    }
    lengths = {"bilstm_baseline": 256, "bilstm_len128": 128, "bilstm_len64": 64, "bilstm_len32": 32,
               "bert_baseline": 256, "bert_len128": 128, "bert_len64": 64, "bert_len32": 32}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for model, names in series.items():
        points = [(lengths[name], by_name[name]) for name in names if name in by_name]
        if not points:
            continue
        points.sort()
        colour = "#1f77b4" if model == "bilstm" else "#d62728"
        label = "BiLSTM + GloVe" if model == "bilstm" else "DistilBERT"
        axes[0].plot([p[0] for p in points], [metric(run, "mean_roc_auc") for _, run in points],
                     "-o", color=colour, label=label)
        axes[1].plot([p[0] for p in points], [metric(run, "macro_f1") for _, run in points],
                     "-o", color=colour, label=label)
    for axis, title in ((axes[0], "Dev mean ROC-AUC"), (axes[1], "Dev macro-F1 (tuned)")):
        axis.set_xlabel("max_len (tokens)")
        axis.set_ylabel(title)
        axis.set_xscale("log", base=2)
        axis.set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"])
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Input-length study: 256 -> 32 tokens (dev split)", fontsize=12)
    fig.tight_layout()
    path = FIGURES / "length_study.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def figure_dev_test_shift(runs: list[dict[str, Any]] | None = None) -> Path | None:
    pairs = [("bilstm", "bilstm_baseline"), ("bert", "final_bert")]
    finals = {name: load_json(name) for name in ("final_bilstm", "final_bert")}
    baseline = load_json("bilstm_baseline")
    rows = []
    if finals.get("final_bert"):
        rows.append(("DistilBERT", finals["final_bert"]))
    if finals.get("final_bilstm"):
        rows.append(("BiLSTM (h256)", finals["final_bilstm"]))
    if not rows:
        print("skip dev/test shift: no finals")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    index = np.arange(len(rows))
    width = 0.36
    axes[0].bar(index - width / 2, [r["dev_metrics"]["mean_roc_auc"] for _, r in rows],
                width, label="dev", color="#4c72b0")
    axes[0].bar(index + width / 2, [r["test_metrics"]["mean_roc_auc"] for _, r in rows],
                width, label="test", color="#dd8452")
    axes[1].bar(index - width / 2, [r["dev_metrics"]["macro_f1"] for _, r in rows],
                width, label="dev", color="#4c72b0")
    axes[1].bar(index + width / 2, [r["test_metrics"]["macro_f1"] for _, r in rows],
                width, label="test", color="#dd8452")
    for axis, title in ((axes[0], "mean ROC-AUC"), (axes[1], "macro-F1 (dev-tuned thresholds)")):
        axis.set_xticks(index, [label for label, _ in rows], fontsize=9)
        axis.set_ylabel(title)
        axis.set_ylim(0.5, 1.0)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Dev vs test performance: the drop is small in AUC and large in macro-F1", fontsize=11)
    fig.tight_layout()
    path = FIGURES / "test_dev_shift.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _f(value: float | None, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    return f"{value:.{digits}f}"


def _per_label_table(metrics: dict[str, Any]) -> list[str]:
    lines = ["| Label | Support | ROC-AUC | F1 | Precision | Recall | Threshold |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    thresholds = metrics.get("thresholds", {})
    for label in LABELS:
        block = metrics["per_label"][label]
        lines.append(
            f"| {label} | {block['support']:,} | {_f(block['roc_auc'])} | "
            f"{_f(block['f1'])} | {_f(block['precision'])} | {_f(block['recall'])} | "
            f"{_f(thresholds.get(label), 2)} |"
        )
    lines.append(
        f"| **mean / macro** | {sum(metrics['per_label'][label]['support'] for label in LABELS):,} | "
        f"**{_f(metrics['mean_roc_auc'])}** | **{_f(metrics['macro_f1'])}** | -- | -- | -- |"
    )
    return lines


def build_tables(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {str(run.get("name")): run for run in runs}
    lines: list[str] = ["# Generated tables (do not edit by hand)", ""]
    lines.append("Generated by `scripts/report_artifacts.py` from `results/*.json` and "
                 "`results/predictions/*.npz`.")
    lines.append("")

    finals = [by_name[name] for name in ("final_bilstm", "final_bert") if name in by_name]
    if finals:
        lines += ["## Final single-shot test evaluation", "",
                  "Both models: train on the 143,364-row train split, tune per-label thresholds "
                  "on the 15,930-row dev split, then score the frozen 63,928-row test split once.", ""]
        lines += ["| Model | Dev AUC | Dev macro-F1 | Test AUC | Test macro-F1 | Test macro-F1 @0.5 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for run in finals:
            lines.append(
                f"| {run.get('name')} | {_f(run['dev_metrics']['mean_roc_auc'])} | "
                f"{_f(run['dev_metrics']['macro_f1'])} | "
                f"{_f(run['test_metrics']['mean_roc_auc'])} | "
                f"{_f(run['test_metrics']['macro_f1'])} | "
                f"{_f(run.get('test_metrics_at_0.5', {}).get('macro_f1'))} |"
            )
        for run in finals:
            lines += ["", f"### {run.get('name')} — test per-label", ""]
            metrics = dict(run["test_metrics"])
            metrics["thresholds"] = run.get("thresholds", {})
            lines += _per_label_table(metrics)
        summary = {}
        for run in finals:
            summary[run.get("name")] = {
                "dev": {key: run["dev_metrics"][key] for key in ("mean_roc_auc", "macro_f1")},
                "test": {key: run["test_metrics"][key] for key in ("mean_roc_auc", "macro_f1")},
                "test_at_0.5": run.get("test_metrics_at_0.5", {}).get("macro_f1"),
                "thresholds": run.get("thresholds"),
            }
    else:
        lines += ["_No final runs found yet._", ""]
        summary = {}

    # ---- grid --------------------------------------------------------------
    grid = []
    for run in runs:
        name = str(run.get("name", ""))
        model = run.get("model")
        if "test_metrics" in run or "_len" in name or not (
                name.startswith("bilstm") or name.startswith("bert")):
            continue
        config = run.get("config", {})
        grid.append({
            "name": name,
            "model": model,
            "hidden": config.get("hidden"),
            "lr": config.get("lr"),
            "dropout": config.get("dropout", 0.3),
            "epochs": config.get("epochs"),
            "batch": config.get("batch", config.get("batch_size")),
            "pos_weight": config.get("pos_weight", "none"),
            "auc": metric(run, "mean_roc_auc"),
            "f1": metric(run, "macro_f1"),
        })
    grid.sort(key=lambda row: (str(row["model"]), -row["auc"]))
    if grid:
        lines += ["", "## Hyper-parameter grid (dev split)", "",
                  "| Run | Model | hidden | lr | dropout | epochs | batch | pos_weight | Dev AUC | Dev macro-F1 |",
                  "|---|---|---:|---|---:|---:|---:|---|---:|---:|"]
        for row in grid:
            lines.append(
                f"| {row['name']} | {row['model']} | {row['hidden'] or '--'} | {row['lr']} | "
                f"{_f(row['dropout'], 2) if row['dropout'] is not None else '--'} | "
                f"{row['epochs'] or '--'} | {row['batch'] or '--'} | {row['pos_weight']} | "
                f"{_f(row['auc'])} | {_f(row['f1'])} |"
            )

    # ---- length ------------------------------------------------------------
    length_names = ["bilstm_baseline", "bilstm_len128", "bilstm_len64", "bilstm_len32",
                    "bert_baseline", "bert_len128", "bert_len64", "bert_len32"]
    length_rows = [(name, by_name[name]) for name in length_names if name in by_name]
    if length_rows:
        lines += ["", "## Input-length study (dev split)", "",
                  "| Run | max_len | Dev AUC | Dev macro-F1 | Dev macro-F1 @0.5 |",
                  "|---|---:|---:|---:|---:|"]
        for name, run in length_rows:
            max_len = run.get("config", {}).get("max_len", name.split("len")[-1])
            lines.append(
                f"| {name} | {max_len} | {_f(run['dev_metrics']['mean_roc_auc'])} | "
                f"{_f(run['dev_metrics']['macro_f1'])} | "
                f"{_f(run.get('dev_metrics_at_0.5', {}).get('macro_f1'))} |"
            )

    # ---- baseline pair -----------------------------------------------------
    if "bilstm_baseline" in by_name and "bert_baseline" in by_name:
        bilstm, bert = by_name["bilstm_baseline"], by_name["bert_baseline"]
        lines += ["", "## Baseline architecture comparison (dev, max_len 256)", "",
                  "| Model | Dev ROC-AUC | Dev macro-F1 | Dev macro-F1 @0.5 |",
                  "|---|---:|---:|---:|"]
        for run, label in ((bilstm, "BiLSTM + GloVe (h128)"), (bert, "DistilBERT")):
            lines.append(
                f"| {label} | {_f(run['dev_metrics']['mean_roc_auc'])} | "
                f"{_f(run['dev_metrics']['macro_f1'])} | "
                f"{_f(run.get('dev_metrics_at_0.5', {}).get('macro_f1'))} |"
            )

    # ---- scored baseline checkpoint (secondary test comparison) -----------
    baseline_test = load_json("bilstm_baseline_test")
    if baseline_test:
        lines += ["", "## Secondary test comparison: h128 baseline checkpoint", "",
                  "The h128 checkpoint from the original T1 run, scored once on the "
                  "frozen test split with its own dev-tuned thresholds.", "",
                  "| Model | Test ROC-AUC | Test macro-F1 | Test macro-F1 @0.5 |",
                  "|---|---:|---:|---:|"]
        metrics = baseline_test["metrics"]
        lines.append(
            f"| BiLSTM + GloVe (h128 baseline) | {_f(metrics['mean_roc_auc'])} | "
            f"{_f(metrics['macro_f1'])} | "
            f"{_f(baseline_test['metrics_at_0.5']['macro_f1'])} |"
        )

    # ---- run inventory (Appendix B) ---------------------------------------
    inventory = []
    for run in runs:
        name = str(run.get("name", ""))
        if name.startswith("smoke"):
            continue
        if name == "probe_bert_a10":
            # Byte-identical duplicate of the lr 2e-5 / 2-epoch run.
            continue
        if name == "metrics":
            # The first single-shot DistilBERT run stored its output as
            # results/final_bert.json with run_name "metrics".
            name = "final_bert_first_run"
        config = run.get("config", {})
        if "test_metrics" in run:
            kind = "final (test scored)"
        elif name.startswith("bilstm_len") or name.startswith("bert_len"):
            kind = "length study (dev)"
        elif name.startswith(("bilstm_h", "bilstm_baseline", "bilstm_posweight", "bert_")):
            kind = "grid / baseline (dev)"
        else:
            kind = "other (dev)"
        inventory.append({
            "name": name,
            "kind": kind,
            "model": run.get("model"),
            "hidden": config.get("hidden"),
            "lr": config.get("lr"),
            "epochs": config.get("epochs"),
            "batch": config.get("batch", config.get("batch_size")),
            "dropout": config.get("dropout"),
            "pos_weight": config.get("pos_weight", "none"),
            "max_len": config.get("max_len", 256),
            "auc": (run.get("dev_metrics") or {}).get("mean_roc_auc"),
            "f1": (run.get("dev_metrics") or {}).get("macro_f1"),
            "test_auc": (run.get("test_metrics") or {}).get("mean_roc_auc"),
            "test_f1": (run.get("test_metrics") or {}).get("macro_f1"),
        })
    inventory.sort(key=lambda row: (str(row["kind"]), str(row["name"])))
    lines += ["", "## Run inventory (Appendix B)", "",
              "| Run | Purpose | Configuration | Dev AUC | Dev F1 | Test AUC | Test F1 |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in inventory:
        pieces = [str(row["model"])]
        if row["hidden"]:
            pieces.append(f"h{row['hidden']}")
        pieces.append(f"lr {row['lr']}")
        pieces.append(f"{row['epochs']} ep")
        if row["batch"]:
            pieces.append(f"bs {row['batch']}")
        if row["dropout"] is not None:
            pieces.append(f"dropout {_f(row['dropout'], 2)}")
        if row["pos_weight"] not in (None, "none"):
            pieces.append("class weight on")
        if row["max_len"] not in (None, 256):
            pieces.append(f"max_len {row['max_len']}")
        lines.append(
            f"| {row['name']} | {row['kind']} | {'; '.join(pieces)} | "
            f"{_f(row['auc'])} | {_f(row['f1'])} | "
            f"{_f(row['test_auc'])} | {_f(row['test_f1'])} |"
        )

    tables_path = RESULTS / "FINAL_TABLES.md"
    tables_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    comparison = {"finals": summary, "grid_cells": len(grid)}
    (RESULTS / "final_comparison.json").write_text(json.dumps(comparison, indent=2))
    return {"tables": str(tables_path), "grid_cells": len(grid)}


def main() -> int:
    FIGURES.mkdir(exist_ok=True)
    runs = experiment_runs()
    print(f"loaded {len(runs)} result JSONs")
    made = []
    for builder in (
        figure_comparison_roc,
        figure_comparison_confusion,
        figure_calibration,
        figure_grid_bilstm,
        figure_grid_bilstm_variants,
        figure_grid_bert,
        figure_length_study,
        figure_dev_test_shift,
    ):
        try:
            path = builder(runs)
        except Exception as exc:  # keep going: one bad figure must not block the rest
            print(f"FAIL {builder.__name__}: {exc}")
            continue
        if path is not None:
            made.append(path.name)
            print(f"wrote {path}")
    info = build_tables(runs)
    print(f"wrote {info['tables']}  ({info['grid_cells']} grid cells)")
    print("figures:", ", ".join(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
