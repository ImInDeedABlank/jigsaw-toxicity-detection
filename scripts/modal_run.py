"""Run the toxicity experiments on Modal.

Why this instead of Colab-on-SSH: the work runs inside a Modal container and the
results come back to this folder, so nothing dies with a tunnel and nothing
needs copying off before a runtime recycles.

    python scripts/modal_run.py --mode plan        # no Modal call, no containers
    modal run scripts/modal_run.py --mode prep     # build image, cache data + GloVe
    modal run scripts/modal_run.py --mode smoke-final  # tiny end-to-end final run
    modal run scripts/modal_run.py --mode grid     # remaining Table-4 cells
    modal run scripts/modal_run.py --mode finals   # both final single-shot runs
    modal run scripts/modal_run.py --mode all      # grid, then the two final runs

The data volume persists between runs, so the 130 MB of CSVs and the 400 MB GloVe
cut are downloaded once, not per run.  Final checkpoints are written to the
volume under ``checkpoints/`` so they survive the container and can be fetched
with ``python -m modal volume get dl-data checkpoints/<name>.pt checkpoints/``.

``--mode plan`` (the default) prints the grid and a cost estimate and returns
before any Modal function is called.  Both entry points work for it:
``modal run ... --mode plan`` and plain ``python scripts/modal_run.py --mode plan``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from collections import deque
from pathlib import Path

import modal

DATA = "/data"
ROOT = "/root/dl"
GPU = "A10"                       # 24 GB, TF32; plenty for batch 256 / len 256
MAX_CONTAINERS = 3
CKPT_DIR = f"{DATA}/checkpoints"
PRICE_PER_GPU_S = 0.000222       # Modal L4 list price: $0.000222/s ~= $0.80/h

app = modal.App("toxicity-dl")

image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("git", "wget", "curl", "unzip")
    # Versions pinned to the environment that produced the reported numbers
    # (recorded in each run's JSON).  Unpinned installs would silently drift.
    .pip_install("torch==2.14.1", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install(
        "transformers==5.23.0",
        "scikit-learn==1.9.1",
        "pandas==3.0.5",
        "pyarrow==26.0.1",
        "numpy==2.4.2",
        "tqdm",
        "matplotlib==3.10.8",
    )
    .env({"NVIDIA_TF32_OVERRIDE": "1", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("src", f"{ROOT}/src")
)

data_vol = modal.Volume.from_name("dl-data", create_if_missing=True)

GLOVE_URL = "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"


def _ensure_data_link() -> None:
    """Point ``<ROOT>/data`` at the volume for this container.

    ``src.data.PROJECT_ROOT`` is the repo root, so the CLI only ever looks in
    ``/root/dl/data``.  The volume is mounted at ``/data`` and the symlink is
    created per container: a link made inside ``prep`` disappears with that
    container's filesystem, so every training container has to make its own.
    """
    link = Path(ROOT) / "data"
    if not (link.is_symlink() or link.exists()):
        link.symlink_to(DATA, target_is_directory=True)
    Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)


def _run_streaming(cmd: list[str], *, tail_lines: int = 400) -> tuple[int, str]:
    """Run a subprocess, echo its output live to the Modal log, keep the tail.

    ``subprocess.run(capture_output=True)`` would hide a 25-minute BERT run from
    the log until it finished, which makes a stuck container indistinguishable
    from a busy one.  Streaming also means the local ``modal run`` terminal shows
    epoch lines as they happen.
    """
    process = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: deque[str] = deque(maxlen=tail_lines)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        tail.append(line)
    return process.wait(), "".join(tail)


@app.function(image=image, volumes={DATA: data_vol}, timeout=45 * 60)
def prep(force: bool = False) -> dict:
    """Download the dataset and GloVe into the volume (idempotent)."""
    _ensure_data_link()
    train = Path(DATA) / "processed" / "train.parquet"
    if force or not train.exists():
        subprocess.run(["python", "-m", "src.data"], cwd=ROOT, check=True)

    glove = Path(DATA) / "glove" / "glove.6B.100d.txt"
    if force or not glove.exists():
        subprocess.run(
            ["bash", "-lc",
             f"mkdir -p {DATA}/glove && cd {DATA}/glove && "
             f"curl -sSL --retry 3 -C - -o glove.6B.zip {GLOVE_URL} && "
             "unzip -o -q glove.6B.zip glove.6B.100d.txt && rm -f glove.6B.zip"],
            check=True)

    data_vol.commit()
    return {"train_parquet": train.exists(), "glove": glove.exists(),
            "rows": len(Path(glove).read_text().splitlines()) if glove.exists() else 0}


def _cmd(cfg: dict) -> list[str]:
    out = f"/tmp/out/{cfg['name']}.json"
    cmd = ["python", "-u", "-m", "src.experiment",
           "--model", cfg["model"],
           "--max-len", str(cfg.get("max_len", 256)),
           "--epochs", str(cfg.get("epochs", 5)),
           "--lr", str(cfg["lr"]),
           "--batch-size", str(cfg.get("batch", 256)),
           "--seed", str(cfg.get("seed", 42)),
           "--pos-weight", cfg.get("pos_weight", "none"),
           "--glove-path", f"{DATA}/glove/glove.6B.100d.txt",
           "--device", "cuda",
           "--num-workers", "4",
           "--out", out]
    if cfg["model"] == "bilstm":
        cmd += ["--hidden", str(cfg.get("hidden", 128)),
                "--dropout", str(cfg.get("dropout", 0.3))]
    if cfg.get("limit"):
        cmd += ["--limit", str(cfg["limit"])]
    return cmd


@app.function(image=image, gpu=GPU, volumes={DATA: data_vol}, timeout=3 * 60 * 60,
              max_containers=MAX_CONTAINERS)
def run_batch(configs: list[dict]) -> list[dict]:
    """Train a list of configs sequentially inside one container."""
    _ensure_data_link()
    results = []
    for cfg in configs:
        name = cfg.get("name", "unnamed")
        Path("/tmp/out").mkdir(parents=True, exist_ok=True)
        returncode, tail = _run_streaming(_cmd(cfg))
        out = Path(f"/tmp/out/{name}.json")
        if returncode != 0 or not out.exists():
            results.append({"name": name, "config": cfg, "error": tail[-1500:]})
            continue
        payload = json.loads(out.read_text())
        payload["name"] = name
        payload["config"] = cfg
        payload["tail"] = tail[-300:]
        results.append(payload)
    return results


@app.function(image=image, gpu=GPU, volumes={DATA: data_vol}, timeout=3 * 60 * 60,
              max_containers=2)
def run_final(cfg: dict) -> dict:
    """Train once, tune thresholds on dev, score test once, save model + probs."""
    _ensure_data_link()
    out = "/tmp/final/metrics.json"
    figdir = "/tmp/final/figures"
    probs = "/tmp/final/probs.npz"
    ckpt = f"{CKPT_DIR}/{cfg['name']}.pt"
    Path("/tmp/final").mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-u", "-m", "src.final_eval",
           "--model", cfg["model"],
           "--max-len", str(cfg.get("max_len", 256)),
           "--epochs", str(cfg.get("epochs", 3)),
           "--lr", str(cfg["lr"]),
           "--batch-size", str(cfg.get("batch", 32)),
           "--seed", str(cfg.get("seed", 42)),
           "--pos-weight", cfg.get("pos_weight", "none"),
           "--glove-path", f"{DATA}/glove/glove.6B.100d.txt",
           "--device", "cuda",
           "--num-workers", "2",
           "--run-name", cfg["name"],
           "--out", out,
           "--figdir", figdir,
           "--checkpoint", ckpt,
           "--probs", probs]
    if cfg["model"] == "bilstm":
        cmd += ["--hidden", str(cfg.get("hidden", 128)),
                "--dropout", str(cfg.get("dropout", 0.3))]
    if cfg.get("limit"):
        cmd += ["--limit", str(cfg["limit"])]
    print("running:", " ".join(cmd), flush=True)
    returncode, tail = _run_streaming(cmd, tail_lines=600)
    if returncode != 0 or not Path(out).exists():
        return {"name": cfg["name"], "config": cfg, "error": tail[-3000:]}

    payload = json.loads(Path(out).read_text())
    figures = {f.name: base64.b64encode(f.read_bytes()).decode("ascii")
               for f in sorted(Path(figdir).glob("*.png"))}
    probs_b64 = base64.b64encode(Path(probs).read_bytes()).decode("ascii")
    ckpt_path = Path(ckpt)
    checkpoint_info = {
        "volume_path": ckpt_path.relative_to(DATA).as_posix(),
        "bytes": ckpt_path.stat().st_size if ckpt_path.exists() else None,
        "sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        if ckpt_path.exists() else None,
    }
    data_vol.commit()
    return {"name": cfg["name"], "config": cfg, "payload": payload,
            "figures": figures, "probs_b64": probs_b64,
            "checkpoint": checkpoint_info, "tail": tail[-600:]}


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
def grid_configs() -> list[dict]:
    """The Table-4 cells that have not run yet (the first 10 are in results/).

    Axis coverage this closes, on the best BiLSTM cell (h256 / lr 1e-3):
    dropout 0.2 and 0.5, class weight on at h256; and for DistilBERT at
    max_len 256: lr 3e-5, 4 epochs, batch 16, class weight on.  That is the
    targeted 7-run completion recommended in PROGRESS_REPORT.md section 5.3,
    not the full 72-cell Cartesian product (the transformer is flat across the
    neighbouring learning rates, which is itself a result).
    """
    return [
        {"name": "bilstm_h256_lr1e-3_d0.2", "model": "bilstm", "hidden": 256,
         "lr": "1e-3", "dropout": 0.2, "pos_weight": "none",
         "epochs": 5, "batch": 256},
        {"name": "bilstm_h256_lr1e-3_d0.5", "model": "bilstm", "hidden": 256,
         "lr": "1e-3", "dropout": 0.5, "pos_weight": "none",
         "epochs": 5, "batch": 256},
        {"name": "bilstm_h256_lr1e-3_cw", "model": "bilstm", "hidden": 256,
         "lr": "1e-3", "dropout": 0.3, "pos_weight": "balanced",
         "epochs": 5, "batch": 256},
        {"name": "bert_lr3e-5_ep2", "model": "bert", "lr": "3e-5",
         "epochs": 2, "batch": 32},
        {"name": "bert_lr2e-5_ep4", "model": "bert", "lr": "2e-5",
         "epochs": 4, "batch": 32},
        {"name": "bert_bs16_lr2e-5_ep2", "model": "bert", "lr": "2e-5",
         "epochs": 2, "batch": 16},
        {"name": "bert_cw_lr2e-5_ep2", "model": "bert", "lr": "2e-5",
         "epochs": 2, "batch": 32, "pos_weight": "balanced"},
    ]


def final_configs() -> list[dict]:
    """The two configurations frozen on dev, one per architecture."""
    return [
        {"name": "final_bilstm", "model": "bilstm", "hidden": 256,
         "lr": "1e-3", "dropout": 0.3, "pos_weight": "none",
         "epochs": 5, "batch": 256, "max_len": 256},
        {"name": "final_bert", "model": "bert", "lr": "2e-5", "epochs": 2,
         "batch": 32, "max_len": 256},
    ]


def _chunks(items: list, n: int) -> list[list]:
    k = max(1, (len(items) + n - 1) // n)
    return [items[i:i + k] for i in range(0, len(items), k)]


#: Per-config GPU-second estimates for ``--mode plan`` only.  Calibrated from the
#: checked-in baselines (results/*.json): BiLSTM 123 s for 5 epochs / hidden 128
#: on L4, DistilBERT 683 s for 3 epochs (measured on A100; L4 is in the same
#: ballpark at this batch size).  They are planning numbers, not measurements.
def _estimate_gpu_s(cfg: dict) -> int:
    if cfg["model"] == "bilstm":
        fixed, per_epoch = 25.0, 20.0
        scale = {64: 0.85, 128: 1.0, 256: 1.5}.get(cfg.get("hidden", 128), 1.0)
    else:
        fixed, per_epoch = 60.0, 215.0
        scale = 1.0
    return int(round((fixed + per_epoch * cfg.get("epochs", 3)) * scale))


def _print_plan() -> None:
    """Print the remaining jobs and a cost estimate.  Touches no Modal resource."""
    jobs = grid_configs() + final_configs()
    names = [cfg["name"] for cfg in jobs]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate config names in the grid")

    print(f"remaining plan: {len(grid_configs())} grid cells + "
          f"{len(final_configs())} final runs on {GPU}")
    print(f"  {'name':<30} {'model':<6} {'lr':>6} {'ep':>2} {'hid':>4} "
          f"{'pos_w':>10} {'batch':>5} {'est_gpu_s':>9}")
    total = 0
    for cfg in jobs:
        seconds = _estimate_gpu_s(cfg)
        total += seconds
        print(f"  {cfg['name']:<30} {cfg['model']:<6} {cfg['lr']:>6} "
              f"{cfg['epochs']:>2} {str(cfg.get('hidden', '-')):>4} "
              f"{cfg.get('pos_weight', 'none'):>10} {cfg['batch']:>5} "
              f"{seconds:>9}")

    grid_seconds = sum(_estimate_gpu_s(cfg) for cfg in grid_configs())
    final_seconds = sum(_estimate_gpu_s(cfg) for cfg in final_configs())
    chunks = _chunks(grid_configs(), MAX_CONTAINERS)
    grid_wall = max(sum(_estimate_gpu_s(cfg) for cfg in chunk) for chunk in chunks) + 90
    cost = total * PRICE_PER_GPU_S
    print()
    print(f"  grid GPU-seconds    {grid_seconds:>6,}")
    print(f"  final GPU-seconds   {final_seconds:>6,}")
    print(f"  GPU-seconds total   {total:>6,}  (~{total / 3600:.2f} GPU-hours)")
    print(f"  L4 price            ${PRICE_PER_GPU_S}/s = ${PRICE_PER_GPU_S * 3600:.2f}/GPU-hour")
    print(f"  estimated           ${cost:.2f}")
    print(f"  wall clock          ~{(grid_wall + final_seconds) / 60:.0f} min "
          f"(grid {MAX_CONTAINERS} containers, then 2 final containers)")
    print("  no GPU was used: this mode only prints.")


def _save_grid(results: list[dict]) -> None:
    outdir = Path("results")
    outdir.mkdir(exist_ok=True)
    ok = 0
    for r in results:
        name = r.get("name") or r.get("run_name") or "unnamed"
        path = outdir / f"{name}.json"
        path.write_text(json.dumps(r, indent=1))
        if "error" in r:
            print(f"  FAIL {name}: {str(r['error'])[-300:]}")
            continue
        metrics = r.get("dev_metrics") or {}
        if "mean_roc_auc" not in metrics or "macro_f1" not in metrics:
            print(f"  WARN {name}: saved, but no dev_metrics in payload")
            continue
        ok += 1
        print(f"  {name:<28} auc={metrics['mean_roc_auc']:.4f} "
              f"f1={metrics['macro_f1']:.4f}")
    print(f"{ok}/{len(results)} runs saved to results/")


def _save_final(result: dict) -> None:
    """Persist one final run: JSON, figures, frozen probabilities.

    The checkpoint itself is too large to pass through a Modal return payload;
    it stays on the volume and is fetched separately with ``modal volume get``.
    """
    name = result["name"]
    if "error" in result:
        print(f"FAILED {name}:\n{result['error'][-2000:]}")
        return
    outdir = Path("results")
    figdir = Path("figures")
    preddir = Path("results") / "predictions"
    outdir.mkdir(exist_ok=True)
    figdir.mkdir(exist_ok=True)
    preddir.mkdir(parents=True, exist_ok=True)

    payload = result["payload"]
    ckpt_local = f"checkpoints/{name}.pt"
    payload["checkpoint"] = {
        **result["checkpoint"],
        "local_path_after_download": ckpt_local,
    }
    payload["probs_path"] = f"results/predictions/{name}.npz"
    payload["modal_mode"] = "final"
    (outdir / f"{name}.json").write_text(json.dumps(payload, indent=1))

    for filename, b64 in result["figures"].items():
        stem = "roc_curves" if "roc" in filename else "confusion_matrices"
        (figdir / f"{stem}_{name}.png").write_bytes(base64.b64decode(b64))
    (preddir / f"{name}.npz").write_bytes(base64.b64decode(result["probs_b64"]))

    test = payload["test_metrics"]
    dev = payload["dev_metrics"]
    print(f"\n{name}: dev AUC={dev['mean_roc_auc']:.4f} F1={dev['macro_f1']:.4f} | "
          f"test AUC={test['mean_roc_auc']:.4f} F1={test['macro_f1']:.4f}")
    print(f"  checkpoint on volume: {result['checkpoint']['volume_path']} "
          f"({result['checkpoint']['bytes']:,} bytes, "
          f"sha256={result['checkpoint']['sha256'][:16]}...)")
    print(f"  fetch with: python -m modal volume get dl-data "
          f"{result['checkpoint']['volume_path']} {ckpt_local} --force")


def _run_finals() -> None:
    handles = [run_final.spawn(cfg) for cfg in final_configs()]
    for handle in handles:
        _save_final(handle.get())


def _run_grid() -> None:
    jobs = grid_configs()
    chunks = _chunks(jobs, MAX_CONTAINERS)
    print(f"{len(jobs)} configs across {len(chunks)} containers", flush=True)
    handles = [run_batch.spawn(chunk) for chunk in chunks]
    for handle in handles:
        _save_grid(handle.get())


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
@app.local_entrypoint()
def main(mode: str = "plan", name: str = "", limit: int = 0):
    _run(mode, name, limit=limit)


def _run(mode: str, name: str = "", *, limit: int = 0) -> None:
    # ``plan`` is deliberately first and the default: a bare ``modal run`` must
    # never start a GPU container by accident.
    if mode == "plan":
        _print_plan()
        return

    if mode == "prep":
        print(prep.remote())
        return

    if mode == "smoke-final":
        cfg = {"name": "smoke_final", "model": "bert", "lr": "2e-5", "epochs": 1,
               "batch": 16, "limit": limit or 400}
        _save_final(run_final.remote(cfg))
        return

    if mode == "finals":
        _run_finals()
        return

    if mode == "grid":
        _run_grid()
        return

    if mode == "all":
        _run_grid()
        _run_finals()
        return

    if mode == "final":  # single named final run: --name final_bilstm/final_bert
        selected = [cfg for cfg in final_configs() if cfg["name"] == name]
        if not selected:
            raise SystemExit(f"unknown final name {name!r}; "
                             f"choose from {[c['name'] for c in final_configs()]}")
        _save_final(run_final.remote(selected[0]))
        return

    raise SystemExit(f"unknown --mode {mode}")


def _cli(argv: list[str] | None = None) -> int:
    """Plain-``python`` entry point; only ``--mode plan`` is useful without Modal."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="plan",
                        choices=("plan", "prep", "smoke-final", "grid", "final",
                                 "finals", "all"))
    parser.add_argument("--name", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    _run(args.mode, args.name, limit=args.limit)
    return 0


if __name__ == "__main__":  # pragma: no cover - local fallback
    raise SystemExit(_cli())
