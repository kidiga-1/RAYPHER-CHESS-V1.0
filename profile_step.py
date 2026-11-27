"""RAYPHER-CHESS-V1.0: per-phase step profiler (data / fwd / bwd / clip / opt) + RAM/MPS memory."""

import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from loss import RaypherLoss
from model import RaypherChessV1, TIER_CONFIGS
from optimizer import ScionHybridV3
from train import MemmapChessDataset

BASE = Path(__file__).resolve().parent
device = torch.device("mps")
cfg = TIER_CONFIGS["4M"]
model = RaypherChessV1(cfg).to(device)
loss_fn = RaypherLoss(num_bins=cfg.num_bins).to(device)
opt = ScionHybridV3(model)
ds = MemmapChessDataset(BASE / "data" / "labeled_train_500k")
rng = np.random.default_rng(0)
B = int(sys.argv[1]) if len(sys.argv) > 1 else 32


def sync() -> None:
    torch.mps.synchronize()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)  # macOS reports bytes


t = {"data": 0.0, "fwd": 0.0, "bwd": 0.0, "clip": 0.0, "opt": 0.0}
N, WARM = 40, 10
for i in range(N + WARM):
    idx = rng.permutation(ds.n)[:B]  # random access like the real loop
    sync(); t0 = time.perf_counter()
    b = ds.get_batch(idx, device)
    sync(); t1 = time.perf_counter()
    with torch.autocast("mps", dtype=torch.bfloat16):
        out = model(b["board_ids"], b["is_black"], b["castling"], b["ep_sq"], b["halfmove"],
                    b["cand_from"], b["cand_to"], b["cand_promo"], pv_a1=b["pv_a1"])
    loss, _ = loss_fn(out, b["cand_win_prob"], b["cand_valid_mask"], b["pv_a1"], b["pv_a2"])
    sync(); t2 = time.perf_counter()
    loss.backward()
    sync(); t3 = time.perf_counter()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    sync(); t4 = time.perf_counter()
    opt.step()
    opt.zero_grad()
    sync(); t5 = time.perf_counter()
    if i >= WARM:
        t["data"] += t1 - t0; t["fwd"] += t2 - t1; t["bwd"] += t3 - t2
        t["clip"] += t4 - t3; t["opt"] += t5 - t4

tot = sum(t.values())
for k, v in t.items():
    print(f"{k:5s}: {v / N * 1000:7.1f} ms/step ({v / tot * 100:4.1f}%)")
print(f"B={B} total: {tot / N * 1000:7.1f} ms/step -> {tot / N * (500000 // B):,.0f} s/epoch @500k "
      f"({tot / N / B * 1000:.2f} ms/sample)")
print(f"python RSS peak: {rss_mb():.0f} MB | MPS allocated: {torch.mps.current_allocated_memory() / 1e9:.2f} GB"
      f" | MPS driver: {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
print(f"Scion shape-groups (batched NS calls per step): {len(opt.groups)} for {sum(len(g) for g in opt.groups)} tensors")
