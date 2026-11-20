"""Run the toxicity experiments on Modal.

Why this instead of Colab-on-SSH: the work runs inside a Modal container and the
results come back to this folder as return values, so nothing dies with a tunnel
and nothing needs copying off before a runtime recycles.

    python scripts/modal_run.py --mode plan        # no Modal call, no containers
    modal run scripts/modal_run.py --mode prep     # build image, cache data + GloVe
    modal run scripts/modal_run.py --mode smoke    # 1 tiny config end-to-end
    modal run scripts/modal_run.py --mode grid     # the Table-4 style sweep
    modal run scripts/modal_run.py --mode single --name bert_baseline_modal

The data volume persists between runs, so the 130 MB of CSVs and the 400 MB GloVe
cut are downloaded once, not per run.

``--mode plan`` (the default) prints the grid and a cost estimate and returns
before any Modal function is called.  Both entry points work for it:
``modal run ... --mode plan`` and plain ``python scripts/modal_run.py --mode plan``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import modal

DATA = "/data"
ROOT = "/root/dl"
GPU = "A10"                       # 24 GB, TF32; plenty for batch 256 / len 256
MAX_CONTAINERS = 3
PRICE_PER_GPU_S = 0.000222       # Modal L4 list price: $0.000222/s ~= $0.80/h

app = modal.App("toxicity-dl")

image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("git", "wget", "curl", "unzip")
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("transformers", "scikit-learn", "pandas", "pyarrow", "tqdm", "matplotlib")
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
    cmd = ["python", "-m", "src.experiment",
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
        proc = subprocess.run(_cmd(cfg), cwd=ROOT, capture_output=True, text=True)
        tail = (proc.stdout + proc.stderr)[-1500:]
        out = Path(f"/tmp/out/{name}.json")
        if proc.returncode != 0 or not out.exists():
            results.append({"name": name, "config": cfg, "error": tail})
            continue
        payload = json.loads(out.read_text())
        payload["name"] = name
        payload["config"] = cfg
        payload["tail"] = tail[-300:]
        results.append(payload)
    return results


@app.function(image=image, gpu=GPU, volumes={DATA: data_vol}, timeout=3 * 60 * 60)
def run_final(cfg: dict) -> dict:
    """Train once, tune thresholds on dev, score test exactly once."""
    import base64
    _ensure_data_link()
    out = "/tmp/final/metrics.json"
    figdir = "/tmp/final/figures"
    Path("/tmp/final").mkdir(parents=True, exist_ok=True)
    cmd = ["python", "-m", "src.final_eval",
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
           "--out", out,
           "--figdir", figdir]
    if cfg["model"] == "bilstm":
        cmd += ["--hidden", str(cfg.get("hidden", 128))]
    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (proc.stdout + proc.stderr)[-2000:]
    if proc.returncode != 0 or not Path(out).exists():
        return {"name": cfg["name"], "config": cfg, "error": tail}
    payload = json.loads(Path(out).read_text())
    figures = {f.name: base64.b64encode(f.read_bytes()).decode("ascii")
               for f in sorted(Path(figdir).glob("*.png"))}
    return {"name": cfg["name"], "config": cfg, "payload": payload,
            "figures": figures, "tail": tail[-400:]}


def bilstm_grid() -> list[dict]:
    """Width x learning rate. Class weighting is already answered, so it is fixed off."""
    out = []
    for hidden in (64, 128, 256):
        for lr in ("1e-3", "5e-4"):
            out.append({"name": f"bilstm_h{hidden}_lr{lr}", "model": "bilstm",
                        "hidden": hidden, "lr": lr, "pos_weight": "none",
                        "epochs": 5, "batch": 256})
    return out


def bert_grid() -> list[dict]:
    """One extra LR point: 2e-5 / 2 epochs is already measured by the A10 probe."""
    return [{"name": "bert_lr5e-5_ep2", "model": "bert", "lr": "5e-5",
             "epochs": 2, "batch": 32}]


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
    """Print the sweep and a cost estimate.  Touches no Modal resource."""
    jobs = bilstm_grid() + bert_grid()
    names = [cfg["name"] for cfg in jobs]
    if len(names) != len(set(names)):
        raise SystemExit("duplicate config names in the grid")
    chunks = _chunks(jobs, MAX_CONTAINERS)

    print(f"plan: {len(jobs)} configs, {len(chunks)} chunks, "
          f"max {MAX_CONTAINERS} containers, {GPU}")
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

    chunk_seconds = [sum(_estimate_gpu_s(cfg) for cfg in chunk) for chunk in chunks]
    wall = max(chunk_seconds) + 60  # container start + image hydration
    cost = total * PRICE_PER_GPU_S
    print()
    print(f"  GPU-seconds   {total:>6,}  (~{total / 3600:.2f} GPU-hours)")
    print(f"  L4 price      ${PRICE_PER_GPU_S}/s = ${PRICE_PER_GPU_S * 3600:.2f}/GPU-hour")
    print(f"  estimated     ${cost:.2f}")
    print(f"  wall clock    ~{wall / 60:.0f} min at {MAX_CONTAINERS} containers "
          f"(slowest chunk {max(chunk_seconds)} GPU-s)")
    print("  no GPU was used: this mode only prints.")


def _save(results: list[dict]) -> None:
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


@app.local_entrypoint()
def main(mode: str = "plan", name: str = "", model: str = "", lr: str = "",
         epochs: int = 0, batch: int = 0, max_len: int = 0, seed: int = 42,
         pos_weight: str = "none", hidden: int = 0, dropout: float = 0.0):
    _run(mode, name, model=model, lr=lr, epochs=epochs, batch=batch,
         max_len=max_len, seed=seed, pos_weight=pos_weight, hidden=hidden,
         dropout=dropout)


def _run(mode: str, name: str = "", *, model: str = "", lr: str = "",
         epochs: int = 0, batch: int = 0, max_len: int = 0, seed: int = 42,
         pos_weight: str = "none", hidden: int = 0, dropout: float = 0.0) -> None:
    # ``plan`` is deliberately first and the default: a bare ``modal run`` must
    # never start a GPU container by accident.
    if mode == "plan":
        _print_plan()
        return

    if mode == "prep":
        print(prep.remote())
        return

    if mode == "smoke":
        cfg = {"name": "smoke_bert", "model": "bert", "lr": "2e-5", "epochs": 1,
               "batch": 16, "limit": 200}
        _save(run_batch.remote([cfg]))
        return

    if mode == "single":
        cfg = {"name": name or "bert_baseline_modal", "model": "bert",
               "lr": "2e-5", "epochs": 3, "batch": 32}
        _save(run_batch.remote([cfg]))
        return

    if mode == "final":
        cfg = {"name": name or "final_bert", "model": model or "bert",
               "lr": lr or "2e-5", "epochs": epochs or 2,
               "batch": batch or 32, "max_len": max_len or 256,
               "seed": seed, "pos_weight": pos_weight}
        if hidden:
            cfg["hidden"] = hidden
        print("final config:", json.dumps(cfg), flush=True)
        res = run_final.remote(cfg)
        if "error" in res:
            print("FAILED:\n" + res["error"][-1500:])
            return
        outdir = Path("results")
        figdir = Path("figures")
        figdir.mkdir(exist_ok=True)
        outdir.joinpath(f"{res['name']}.json").write_text(
            json.dumps(res["payload"], indent=1))
        import base64
        for fname, b64 in res["figures"].items():
            figdir.joinpath(fname).write_bytes(base64.b64decode(b64))
        t = res["payload"]["test_metrics"]
        print(f"test mean_roc_auc={t['mean_roc_auc']:.4f} macro_f1={t['macro_f1']:.4f}")
        print("wrote results/" + res["name"] + ".json and figures/")
        return

    if mode == "grid":
        jobs = bilstm_grid() + bert_grid()
        chunks = _chunks(jobs, MAX_CONTAINERS)
        print(f"{len(jobs)} configs across {len(chunks)} containers", flush=True)
        handles = [run_batch.spawn(c) for c in chunks]
        for h in handles:
            _save(h.get())
        return

    raise SystemExit(f"unknown --mode {mode}")


def _cli(argv: list[str] | None = None) -> int:
    """Plain-``python`` entry point; only ``--mode plan`` is useful without Modal."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", default="plan",
                        choices=("plan", "prep", "smoke", "single", "grid"))
    parser.add_argument("--name", default="")
    args = parser.parse_args(argv)
    _run(args.mode, args.name)
    return 0


if __name__ == "__main__":  # pragma: no cover - local fallback
    raise SystemExit(_cli())

