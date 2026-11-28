"""RAYPHER-CHESS-V1.0: Zero-Copy Memmap Trainer (MPS bfloat16 + fp32 reductions + ScionHybridV3).

Supports exact resume (model + optimizer + step), warm start from a weights-only checkpoint,
mid-epoch checkpointing, and picks the "best" checkpoint by val_win_mae (the Blue value head
is what plays 0-ply chess; total val_loss is polluted by policy-head overfitting).
"""

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch

from loss import RaypherLoss
from model import RaypherChessV1, TIER_CONFIGS
from optimizer import ScionHybridV3


class MemmapChessDataset:
    """Zero-copy NumPy memmap reader for K=16 prefix-batched labeled shards."""

    def __init__(self, data_dir: Path):
        self.board_ids = np.load(data_dir / "board_ids.npy", mmap_mode="r")
        self.is_black = np.load(data_dir / "is_black.npy", mmap_mode="r")
        self.castling = np.load(data_dir / "castling.npy", mmap_mode="r")
        self.ep_sq = np.load(data_dir / "ep_sq.npy", mmap_mode="r")
        self.halfmove = np.load(data_dir / "halfmove.npy", mmap_mode="r")
        self.cand_from = np.load(data_dir / "cand_from.npy", mmap_mode="r")
        self.cand_to = np.load(data_dir / "cand_to.npy", mmap_mode="r")
        self.cand_promo = np.load(data_dir / "cand_promo.npy", mmap_mode="r")
        self.cand_win_prob = np.load(data_dir / "cand_win_prob.npy", mmap_mode="r")
        self.cand_valid_mask = np.load(data_dir / "cand_valid_mask.npy", mmap_mode="r")
        self.pv_a1 = np.load(data_dir / "pv_a1.npy", mmap_mode="r")
        self.pv_a2 = np.load(data_dir / "pv_a2.npy", mmap_mode="r")
        self.n = len(self.board_ids)

    def get_batch(self, idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        # Synchronous .to(device): non_blocking=True let Python free the temp array mid-copy (index-65 crash).
        return {
            "board_ids": torch.from_numpy(np.array(self.board_ids[idx])).to(device),
            "is_black": torch.from_numpy(np.array(self.is_black[idx])).to(device),
            "castling": torch.from_numpy(np.array(self.castling[idx])).to(device),
            "ep_sq": torch.from_numpy(np.array(self.ep_sq[idx])).to(device),
            "halfmove": torch.from_numpy(np.array(self.halfmove[idx])).to(device),
            "cand_from": torch.from_numpy(np.array(self.cand_from[idx])).to(device),
            "cand_to": torch.from_numpy(np.array(self.cand_to[idx])).to(device),
            "cand_promo": torch.from_numpy(np.array(self.cand_promo[idx])).to(device),
            "cand_win_prob": torch.from_numpy(np.array(self.cand_win_prob[idx], dtype=np.float32)).to(device),
            "cand_valid_mask": torch.from_numpy(np.array(self.cand_valid_mask[idx])).to(device),
            "pv_a1": torch.from_numpy(np.array(self.pv_a1[idx])).to(device),
            "pv_a2": torch.from_numpy(np.array(self.pv_a2[idx])).to(device),
        }


@torch.no_grad()
def evaluate(
    model: RaypherChessV1,
    loss_fn: RaypherLoss,
    val_ds: MemmapChessDataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    tot_loss = torch.zeros(1, device=device)
    tot_mae = torch.zeros(1, device=device)
    tot_a1_ok = torch.zeros(1, device=device)
    n_batches = 0

    for start in range(0, val_ds.n, batch_size):
        idx = np.arange(start, min(start + batch_size, val_ds.n))
        b = val_ds.get_batch(idx, device)
        with torch.autocast("mps", dtype=torch.bfloat16):
            out = model(
                b["board_ids"], b["is_black"], b["castling"], b["ep_sq"], b["halfmove"],
                b["cand_from"], b["cand_to"], b["cand_promo"], pv_a1=b["pv_a1"],
            )
        loss, _ = loss_fn(
            out, b["cand_win_prob"], b["cand_valid_mask"], b["pv_a1"], b["pv_a2"],
            mtp_weight=0.1, cand_from=b["cand_from"], cand_to=b["cand_to"],
            is_black=b["is_black"], cand_promo=b["cand_promo"],
        )
        pred_wp = loss_fn.hl_gauss.expected_win_prob(out["value_logits"])
        mask = b["cand_valid_mask"].float()
        mae = ((pred_wp - b["cand_win_prob"]).abs() * mask).sum() / mask.sum().clamp_min(1.0)
        logits_a1 = out.get("logits_a1")
        if logits_a1 is not None:
            pred_a1 = logits_a1.argmax(dim=-1)
            if logits_a1.size(-1) == 4192:
                best_k = b["cand_win_prob"].masked_fill(~b["cand_valid_mask"], -1e9).argmax(dim=-1)
                bf = b["cand_from"].gather(1, best_k.unsqueeze(1)).squeeze(1).long()
                bt = b["cand_to"].gather(1, best_k.unsqueeze(1)).squeeze(1).long()
                bp = b["cand_promo"].gather(1, best_k.unsqueeze(1)).squeeze(1).long()
                blk = b["is_black"].bool()
                cf = torch.where(blk, bf ^ 56, bf)
                ct = torch.where(blk, bt ^ 56, bt)
                df = ((ct & 7) - (cf & 7) + 1).clamp(0, 2)
                promo_slot = 4096 + (cf - 48).clamp(0, 7) * 12 + df * 4 + (bp - 1).clamp(0, 3)
                target_a1 = torch.where(bp > 0, promo_slot, cf * 64 + ct)
            else:
                target_a1 = b["pv_a1"]
            a1_acc = (pred_a1 == target_a1).float().mean()
        else:
            a1_acc = mae.new_zeros(())

        tot_loss += loss.detach()
        tot_mae += mae
        tot_a1_ok += a1_acc
        n_batches += 1

    model.train()
    return {
        "val_loss": (tot_loss / n_batches).item(),
        "val_win_mae": (tot_mae / n_batches).item(),
        "val_green_top1": (tot_a1_ok / n_batches).item(),
    }


def save_ckpt(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the last good checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RAYPHER-CHESS-V1.0.")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--tier", choices=list(TIER_CONFIGS.keys()), default="4M")
    parser.add_argument("--train-dir", type=Path, default=base_dir / "data" / "labeled_train")
    parser.add_argument("--val-dir", type=Path, default=base_dir / "data" / "labeled_test")
    parser.add_argument("--save-dir", type=Path, default=base_dir / "checkpoints")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Exact resume if the checkpoint has optimizer state and matching "
                             "epochs/batch/grad-accum; otherwise warm start (weights only).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr-scion", type=float, default=1e-3)
    parser.add_argument("--lr-adam", type=float, default=6e-4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000, help="Mid-epoch checkpoint every N optimizer steps.")
    parser.add_argument("--max-steps", type=int, default=0, help="Debug: stop after N optimizer steps (0 = off).")
    parser.add_argument("--pure-blue", action="store_true", help="v1.2-PureBlue: omit Green/MTP heads, HL-Gauss [-0.02, 1.02] sigma=0.55.")
    parser.add_argument("--v1-2-final", action="store_true", help="v1.2-Final: w_bc=0.35, w_mtp=0.10, HL-Gauss [-0.02, 1.02] sigma=0.75, promo head.")
    parser.add_argument("--v1-2-1", action="store_true", help="v1.2.1: v1.2-Final + sigmoid AuxLossFreeMoE + token-weighted load.")
    parser.add_argument("--v1-2-2", action="store_true", help="v1.2.2: v1.2.1 + zero-mean centered MoE bias + sharp cp/400 labels.")
    parser.add_argument("--w-bc", type=float, default=0.2, help="Behavioral cloning (Green) loss weight.")
    parser.add_argument("--w-mtp", type=float, default=None, help="Fixed MTP loss weight (None = decay 0.3->0.1).")
    parser.add_argument("--ckpt-prefix", type=str, default=None, help="Checkpoint filename prefix.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    base_cfg = TIER_CONFIGS[args.tier]
    if args.pure_blue:
        cfg = replace(
            base_cfg,
            use_green_head=False,
            use_mtp=False,
            hl_v_min=-0.02,
            hl_v_max=1.02,
            hl_sigma_ratio=0.55,
        )
        prefix = args.ckpt_prefix or "raypher_5M_pure_blue"
        w_bc, fixed_mtp = 0.0, 0.0
    elif args.v1_2_2:
        cfg = replace(
            base_cfg,
            use_green_head=True,
            use_mtp=True,
            use_promo_head=True,
            hl_v_min=-0.02,
            hl_v_max=1.02,
            hl_sigma_ratio=0.75,
            moe_use_sigmoid=True,
        )
        prefix = args.ckpt_prefix or "raypher_5M_v1_2_2"
        w_bc = 0.35
        fixed_mtp = 0.10
    elif args.v1_2_1:
        cfg = replace(
            base_cfg,
            use_green_head=True,
            use_mtp=True,
            use_promo_head=True,
            hl_v_min=-0.02,
            hl_v_max=1.02,
            hl_sigma_ratio=0.75,
            moe_use_sigmoid=True,
        )
        prefix = args.ckpt_prefix or "raypher_5M_v1_2_1"
        w_bc = 0.35
        fixed_mtp = 0.10
    elif args.v1_2_final:
        cfg = replace(
            base_cfg,
            use_green_head=True,
            use_mtp=True,
            use_promo_head=True,
            hl_v_min=-0.02,
            hl_v_max=1.02,
            hl_sigma_ratio=0.75,
        )
        prefix = args.ckpt_prefix or "raypher_5M_v1_2_final"
        w_bc = 0.35
        fixed_mtp = 0.10
    else:
        cfg = base_cfg
        prefix = args.ckpt_prefix or f"raypher_{args.tier}"
        w_bc = args.w_bc
        fixed_mtp = args.w_mtp

    model = RaypherChessV1(cfg).to(device)
    loss_fn = RaypherLoss(
        num_bins=cfg.num_bins,
        green_weight=w_bc,
        v_min=cfg.hl_v_min,
        v_max=cfg.hl_v_max,
        sigma_ratio=cfg.hl_sigma_ratio,
    ).to(device)
    opt = ScionHybridV3(model, lr_scion=args.lr_scion, lr_adam=args.lr_adam)

    train_ds = MemmapChessDataset(args.train_dir)
    val_ds = MemmapChessDataset(args.val_dir)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.save_dir / f"{prefix}_last.pt"
    best_path = args.save_dir / f"{prefix}_best.pt"

    n_params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, (train_ds.n // args.batch_size) // args.grad_accum)
    total_opt_steps = args.epochs * steps_per_epoch
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    start_epoch, start_step, global_step = 1, 0, 0
    best_mae = float("inf")
    if args.resume is not None:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        same_run = (
            "opt" in ck
            and ck.get("batch_size") == args.batch_size
            and ck.get("grad_accum") == args.grad_accum
            and ck.get("epochs") == args.epochs
        )
        if same_run:
            opt.load_state_dict(ck["opt"])
            start_epoch, start_step, global_step = ck["epoch"], ck["step_in_epoch"], ck["global_step"]
            best_mae = ck.get("best_mae", float("inf"))
            if start_step >= steps_per_epoch:
                start_epoch, start_step = start_epoch + 1, 0
            print(f"EXACT RESUME from {args.resume.name}: epoch {start_epoch}, step {start_step}, global {global_step}")
        else:
            best_mae = ck.get("val_metrics", {}).get("val_win_mae", float("inf"))
            print(f"WARM START from {args.resume.name}: weights only, fresh optimizer + LR schedule "
                  f"(prev val_win_mae={best_mae:.4f})")

    print(f"RAYPHER-CHESS-V1.0 ({args.tier}, {n_params/1e6:.2f}M params) on {device}")
    print(f"Train={train_ds.n:,} FENs | Val={val_ds.n:,} FENs | B={args.batch_size} | "
          f"steps/epoch={steps_per_epoch:,} | total opt steps={total_opt_steps:,}")

    # On-device metric accumulators (zero CPU-GPU syncs inside inner loop)
    acc = {k: torch.zeros(1, device=device) for k in ("total", "val", "a1", "a2")}
    acc_count = 0
    stopped_early = False

    def payload(epoch: int, step_in_epoch: int, val_metrics: dict | None) -> dict:
        return {
            "model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg,
            "epoch": epoch, "step_in_epoch": step_in_epoch, "global_step": global_step,
            "batch_size": args.batch_size, "grad_accum": args.grad_accum, "epochs": args.epochs,
            "best_mae": best_mae, "val_metrics": val_metrics or {},
        }

    for epoch in range(start_epoch, args.epochs + 1):
        perm = np.random.default_rng(args.seed * 1000 + epoch).permutation(train_ds.n)
        first = start_step if epoch == start_epoch else 0
        t_ep = time.perf_counter()
        opt.zero_grad()

        for step_idx in range(first, steps_per_epoch):
            prog = min(1.0, global_step / max(1, total_opt_steps))
            mtp_w = fixed_mtp if fixed_mtp is not None else (0.3 - 0.2 * prog)

            for micro in range(args.grad_accum):
                lo = (step_idx * args.grad_accum + micro) * args.batch_size
                b = train_ds.get_batch(perm[lo : lo + args.batch_size], device)
                with torch.autocast("mps", dtype=torch.bfloat16):
                    out = model(
                        b["board_ids"], b["is_black"], b["castling"], b["ep_sq"], b["halfmove"],
                        b["cand_from"], b["cand_to"], b["cand_promo"], pv_a1=b["pv_a1"],
                    )
                loss, m = loss_fn(
                    out, b["cand_win_prob"], b["cand_valid_mask"], b["pv_a1"], b["pv_a2"],
                    mtp_weight=mtp_w, cand_from=b["cand_from"], cand_to=b["cand_to"],
                    is_black=b["is_black"], cand_promo=b["cand_promo"],
                )
                (loss / args.grad_accum).backward()
                acc["total"] += m["loss_total"]
                acc["val"] += m["loss_val"]
                acc["a1"] += m["loss_a1"]
                acc["a2"] += m["loss_a2"]
                acc_count += 1

            if global_step < warmup_steps:
                lr_scale = (global_step + 1) / warmup_steps
            else:
                cos_p = (global_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cos_p))
            for pg in opt.adam.param_groups:
                pg["lr"] = args.lr_adam * lr_scale

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(lr_scale=lr_scale)
            opt.zero_grad()
            global_step += 1

            if global_step % args.log_every == 0:
                el = time.perf_counter() - t_ep
                done = step_idx + 1 - first
                eta = el / max(1, done) * (steps_per_epoch - step_idx - 1)
                print(
                    f"ep {epoch:02d} step {global_step:05d}/{total_opt_steps} | "
                    f"loss={(acc['total']/acc_count).item():.4f} "
                    f"(val={(acc['val']/acc_count).item():.4f} a1={(acc['a1']/acc_count).item():.3f} "
                    f"a2={(acc['a2']/acc_count).item():.3f}) | lr_s={lr_scale:.2f} mtp={mtp_w:.2f} | "
                    f"epoch ETA {eta/60:.1f} min"
                )
                for t in acc.values():
                    t.zero_()
                acc_count = 0

            if args.save_every > 0 and (step_idx + 1) % args.save_every == 0 and step_idx + 1 < steps_per_epoch:
                save_ckpt(last_path, payload(epoch, step_idx + 1, None))

            if args.max_steps and global_step >= args.max_steps:
                save_ckpt(last_path, payload(epoch, step_idx + 1, None))
                print(f"--max-steps reached at global step {global_step}; checkpoint saved.")
                stopped_early = True
                break

        if stopped_early:
            break

        val_m = evaluate(model, loss_fn, val_ds, args.batch_size, device)
        dt = time.perf_counter() - t_ep
        print(
            f"=== Epoch {epoch:02d} ({dt:.1f}s) | "
            f"val_loss={val_m['val_loss']:.4f} | val_win_mae={val_m['val_win_mae']:.4f} | "
            f"green_top1={val_m['val_green_top1']*100:.2f}% ==="
        )
        improved = val_m["val_win_mae"] < best_mae
        if improved:
            best_mae = val_m["val_win_mae"]
        save_ckpt(last_path, payload(epoch, steps_per_epoch, val_m))
        if improved:
            shutil.copyfile(last_path, best_path)
            print(f"    new best val_win_mae={best_mae:.4f} -> {best_path.name}")
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
