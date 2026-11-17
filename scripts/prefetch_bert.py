"""Pre-cache distilbert-base-uncased so the timed T2 run does no network I/O."""
import time

t0 = time.perf_counter()
import torch
from transformers import AutoModel, AutoTokenizer

name = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(name, use_fast=True)
print(f"tokenizer ok vocab={len(tok)} in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
model = AutoModel.from_pretrained(name)
n = sum(p.numel() for p in model.parameters())
print(f"encoder ok params={n:,} in {time.perf_counter()-t1:.1f}s", flush=True)
print(f"cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}", flush=True)
print("PREFETCH_READY", flush=True)
