"""Standalone Stage 3 0-Ply Inference Decoding Benchmark on v1.2.2 (Read-Only)."""

import argparse
import math
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dataset_compiler import encode_fens_zero_loop
from eval_harness import _adjudicate, load_model_for_eval
from loss import HLGaussLoss
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer
from train import MemmapChessDataset

PROMO_TO_ID = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def compute_blue_stats(value_logits: torch.Tensor, centers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (mu, sigma, cvar25) from 128-bin HL-Gauss logits."""
    probs = F.softmax(value_logits.float(), dim=-1)
    mu = (probs * centers).sum(dim=-1)
    var = (probs * (centers - mu.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp_min(0.0)
    sigma = torch.sqrt(var)

    cdf = probs.cumsum(dim=-1)
    prev_cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf[..., :-1]], dim=-1)
    mass_25 = (0.25 - prev_cdf).clamp(min=0.0)
    mass_25 = torch.minimum(mass_25, probs)
    cvar25 = (mass_25 * centers).sum(dim=-1) / 0.25
    return mu, sigma, cvar25


def compute_green_log_probs(
    logits_a1: torch.Tensor,
    cand_from: torch.Tensor,
    cand_to: torch.Tensor,
    cand_promo: torch.Tensor,
    is_black: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather legal Green logits (with 4192 promo slot parity) and log_softmax over legal moves."""
    B = cand_from.shape[0]
    blk = is_black.bool().view(B, 1)
    c_from = torch.where(blk, cand_from.long() ^ 56, cand_from.long())
    c_to = torch.where(blk, cand_to.long() ^ 56, cand_to.long())
    cand_idx = c_from * 64 + c_to

    if logits_a1.size(-1) == 4192:
        pr = cand_promo.long()
        is_pr = pr > 0
        df = ((c_to & 7) - (c_from & 7) + 1).clamp(0, 2)
        promo_slot = 4096 + (c_from - 48).clamp(0, 7) * 12 + df * 4 + (pr - 1).clamp(0, 3)
        cand_idx = torch.where(is_pr, promo_slot, cand_idx)

    legal_logits = logits_a1.float().gather(1, cand_idx).masked_fill(~valid_mask, -1e9)
    return F.log_softmax(legal_logits, dim=-1)


@torch.no_grad()
def cache_offline_2k(model, hl: HLGaussLoss, val_ds: MemmapChessDataset, n_fens: int, device: torch.device):
    mu_l, sig_l, cvar_l, lpg_l, gt_l, vm_l = [], [], [], [], [], []
    centers = hl.centers.float()
    for start in range(0, n_fens, 256):
        end = min(start + 256, n_fens)
        b = val_ds.get_batch(np.arange(start, end), device)
        with torch.autocast("mps", dtype=torch.bfloat16):
            out = model(
                b["board_ids"], b["is_black"], b["castling"], b["ep_sq"], b["halfmove"],
                b["cand_from"], b["cand_to"], b["cand_promo"],
            )
        mu, sig, cvar = compute_blue_stats(out["value_logits"], centers)
        lpg = compute_green_log_probs(
            out["logits_a1"], b["cand_from"], b["cand_to"], b["cand_promo"], b["is_black"], b["cand_valid_mask"]
        )
        mu_l.append(mu.cpu())
        sig_l.append(sig.cpu())
        cvar_l.append(cvar.cpu())
        lpg_l.append(lpg.cpu())
        gt_l.append(b["cand_win_prob"].float().cpu())
        vm_l.append(b["cand_valid_mask"].cpu())

    return {
        "mu": torch.cat(mu_l, 0),
        "sigma": torch.cat(sig_l, 0),
        "cvar25": torch.cat(cvar_l, 0),
        "log_p_green": torch.cat(lpg_l, 0),
        "gt": torch.cat(gt_l, 0),
        "vm": torch.cat(vm_l, 0),
    }


def eval_config(cache: dict, lam: float, alpha: float, risk_if_winning: bool = False, use_cvar: bool = False, pure_green: bool = False, base_choices=None):
    mu, sig, cvar, lpg, gt, vm = cache["mu"], cache["sigma"], cache["cvar25"], cache["log_p_green"], cache["gt"], cache["vm"]
    if pure_green:
        score = lpg
    elif use_cvar:
        score = cvar
    else:
        if risk_if_winning:
            max_mu = mu.masked_fill(~vm, -1e9).max(dim=-1, keepdim=True).values
            sig_eff = sig * (max_mu >= 0.50).float()
        else:
            sig_eff = sig
        score = mu + lam * lpg - alpha * sig_eff

    chosen = score.masked_fill(~vm, -1e9).argmax(dim=-1)
    gt_best = gt.masked_fill(~vm, -1e9).max(dim=-1).values
    gt_chosen = gt.gather(1, chosen.unsqueeze(1)).squeeze(1)
    regret = gt_best - gt_chosen

    top1 = float((regret <= 1e-4).float().mean().item() * 100.0)
    mean_reg = float(regret.mean().item())
    sev_blund = float((regret >= 0.20).float().mean().item() * 100.0)
    changed = 0.0 if base_choices is None else float((chosen != base_choices).float().mean().item() * 100.0)
    return {
        "lam": lam, "alpha": alpha, "riw": risk_if_winning, "cvar": use_cvar, "pure_green": pure_green,
        "top1": top1, "regret": mean_reg, "sev_blund": sev_blund, "changed": changed, "chosen": chosen,
    }


def run_extended_lambda_sweep(cache: dict):
    lam_grid = [0.00, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35, 0.50]
    alpha_grid = [0.00, 0.03, 0.05, 0.08]
    base = eval_config(cache, 0.0, 0.0)
    base_ch = base["chosen"]

    fusion_curve = []
    all_res = []
    ref_08_05 = None

    for alpha in alpha_grid:
        for lam in lam_grid:
            r = eval_config(cache, lam, alpha, risk_if_winning=False, base_choices=base_ch)
            r["name"] = f"l={lam:.2f}, a={alpha:.2f}"
            all_res.append(r)
            if alpha == 0.00:
                fusion_curve.append(r)
            if abs(lam - 0.08) < 1e-6 and abs(alpha - 0.05) < 1e-6:
                ref_08_05 = r

    r_pg = eval_config(cache, float("inf"), 0.0, pure_green=True, base_choices=base_ch)
    r_pg["name"] = "Pure Green"
    fusion_curve.append(r_pg)
    all_res.append(r_pg)

    print("\n=== TABLE 1: alpha=0.00 PURE FUSION U-CURVE (5,000 FENs, labeled_test_v2_sharp) ===")
    print(f"{'Lambda':12s} | {'SF Top-1%':>9s} | {'Mean Regret':>11s} | {'Sev Blund%':>10s} | {'Changed%':>8s}")
    print("-" * 62)
    for r in fusion_curve:
        l_str = "Pure Green" if r["pure_green"] else f"{r['lam']:.2f}"
        print(f"{l_str:12s} | {r['top1']:8.2f}% | {r['regret']:11.5f} | {r['sev_blund']:9.2f}% | {r['changed']:7.2f}%")

    ranked = sorted(all_res, key=lambda x: (x["regret"], x["sev_blund"], -x["top1"]))
    print("\n=== TABLE 2: TOP-15 COMBINED (lambda, alpha) CONFIGS (5,000 FENs) ===")
    print(f"{'Rank':>4s} | {'Config':14s} | {'SF Top-1%':>9s} | {'Mean Regret':>11s} | {'Sev Blund%':>10s} | {'Changed%':>8s}")
    print("-" * 70)
    for idx, r in enumerate(ranked[:15], 1):
        print(f"{idx:4d} | {r['name']:14s} | {r['top1']:8.2f}% | {r['regret']:11.5f} | {r['sev_blund']:9.2f}% | {r['changed']:7.2f}%")

    return ranked[0], ref_08_05


def run_phase1(cache: dict):
    base = eval_config(cache, 0.0, 0.0)
    base_ch = base["chosen"]
    results = []

    def add_res(name, res):
        res["name"] = name
        results.append(res)

    add_res("Baseline (0-ply Blue)", base)

    fusion_res = []
    for lam in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08]:
        r = eval_config(cache, lam, 0.0, base_choices=base_ch)
        add_res(f"Fusion lam={lam:.3f}", r)
        fusion_res.append(r)

    risk_res = []
    for riw in (False, True):
        tag = "win" if riw else "all"
        for alpha in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:
            r = eval_config(cache, 0.0, alpha, risk_if_winning=riw, base_choices=base_ch)
            add_res(f"Risk({tag}) a={alpha:.2f}", r)
            risk_res.append(r)

    r_cvar = eval_config(cache, 0.0, 0.0, use_cvar=True, base_choices=base_ch)
    add_res("Pure CVaR-25%", r_cvar)
    risk_res.append(r_cvar)

    # Top-3 lam x Top-3 alpha
    top3_f = sorted(fusion_res, key=lambda x: (x["regret"], x["sev_blund"]))[:3]
    top3_r = sorted([r for r in risk_res if not r["cvar"]], key=lambda x: (x["regret"], x["sev_blund"]))[:3]
    comb_res = []
    for rf in top3_f:
        for rr in top3_r:
            r = eval_config(cache, rf["lam"], rr["alpha"], risk_if_winning=rr["riw"], base_choices=base_ch)
            tag = "win" if rr["riw"] else "all"
            add_res(f"Comb l={rf['lam']:.3f},a={rr['alpha']:.2f}({tag})", r)
            comb_res.append(r)

    print("\n=== PHASE 1: OFFLINE GRID SWEEP (2,000 FENs, labeled_test_v2_sharp) ===")
    print(f"{'Config':28s} | {'SF Top-1%':>9s} | {'Mean Regret':>11s} | {'Sev Blund%':>10s} | {'Changed%':>8s}")
    print("-" * 78)
    for r in sorted(results, key=lambda x: (x["regret"], x["sev_blund"])):
        print(f"{r['name']:28s} | {r['top1']:8.2f}% | {r['regret']:11.5f} | {r['sev_blund']:9.2f}% | {r['changed']:7.2f}%")

    def pick_best(cands):
        ok = [r for r in cands if r["top1"] >= base["top1"] - 1e-6]
        pool = ok if ok else cands
        return min(pool, key=lambda x: (x["regret"], x["sev_blund"]))

    return pick_best(fusion_res), pick_best(risk_res), pick_best(comb_res)


@torch.no_grad()
def select_move_stage3(
    model, hl: HLGaussLoss, tok: Tokenizer, board: chess.Board, device: torch.device,
    lam: float, alpha: float, risk_if_winning: bool, use_cvar: bool,
) -> chess.Move:
    legal = list(board.legal_moves)
    enc = encode_fens_zero_loop(pl.DataFrame({"fen": [board.fen()]}), tok)
    K = len(legal)
    f_sq = np.array([[m.from_square for m in legal]], dtype=np.uint8)
    t_sq = np.array([[m.to_square for m in legal]], dtype=np.uint8)
    pr = np.array([[PROMO_TO_ID[m.promotion] for m in legal]], dtype=np.uint8)
    vm = np.ones((1, K), dtype=np.bool_)

    b_ids = torch.from_numpy(enc["board_ids"].copy()).to(device)
    is_b = torch.from_numpy(enc["is_black"].copy()).to(device)
    cast = torch.from_numpy(enc["castling"].copy()).to(device)
    ep = torch.from_numpy(enc["ep_sq"].copy()).to(device)
    hm = torch.from_numpy(enc["halfmove"].copy()).to(device)
    fsq_t = torch.from_numpy(f_sq).to(device)
    tsq_t = torch.from_numpy(t_sq).to(device)
    pr_t = torch.from_numpy(pr).to(device)
    vm_t = torch.from_numpy(vm).to(device)

    with torch.autocast("mps", dtype=torch.bfloat16):
        _, _, kvs, logits_a1, _ = model.forward_prefix_only(b_ids, is_b, cast, ep, hm)
        value_logits, _ = model.forward_suffix_only(fsq_t, tsq_t, pr_t, is_b, kvs)

    mu, sig, cvar = compute_blue_stats(value_logits, hl.centers.float())
    if use_cvar:
        score = cvar
    else:
        lpg = compute_green_log_probs(logits_a1, fsq_t, tsq_t, pr_t, is_b, vm_t) if lam > 0 else 0.0
        sig_eff = sig * (mu.max(dim=-1, keepdim=True).values >= 0.50).float() if risk_if_winning else sig
        score = mu + lam * lpg - alpha * sig_eff

    sc_np = score[0].float().cpu().numpy()
    mu_np = mu[0].float().cpu().numpy()

    is_rep_list = []
    for mv in legal:
        board.push(mv)
        is_rep_list.append(board.can_claim_threefold_repetition() or board.is_repetition(3))
        board.pop()
    non_rep_mu = [float(mu_np[i]) for i, rep in enumerate(is_rep_list) if not rep]
    best_non_rep = max(non_rep_mu) if non_rep_mu else float(mu_np.max())
    if best_non_rep >= 0.45:
        for i, rep in enumerate(is_rep_list):
            if rep:
                sc_np[i] = min(sc_np[i], 0.5) if lam == 0 and alpha == 0 else -1e9

    return legal[int(np.argmax(sc_np))]


def run_phase2(model, hl: HLGaussLoss, tok: Tokenizer, device: torch.device, configs: list[dict], n_games: int = 100):
    eng = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish")
    eng.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1})

    print(f"\n=== PHASE 2: LIVE {n_games}-GAME STOCKFISH 1320 MATCHES (eval_harness.py protocol) ===")
    print(f"{'Config':28s} | {'W-D-L':13s} | {'Score %':>7s} | {'Est. Elo':>8s} | {'Delta vs 43.6%':>14s} | {'Avg ms/mv':>9s}")
    print("-" * 92)

    try:
        for cfg in configs:
            w = d = l = 0
            times_ms = []
            for g_idx in range(n_games):
                board = chess.Board()
                mw = (g_idx % 2 == 0)
                while not board.is_game_over(claim_draw=True) and board.ply() < 120:
                    if (board.turn == chess.WHITE) == mw:
                        t0 = time.perf_counter()
                        mv = select_move_stage3(
                            model, hl, tok, board, device,
                            cfg["lam"], cfg["alpha"], cfg["riw"], cfg["cvar"],
                        )
                        times_ms.append((time.perf_counter() - t0) * 1000.0)
                        board.push(mv)
                    else:
                        board.push(eng.play(board, chess.engine.Limit(time=0.02)).move)
                s = _adjudicate(board, eng, mw)
                w += int(s == 1.0); d += int(s == 0.5); l += int(s == 0.0)
            sc = (w + 0.5 * d) / n_games
            elo = 1320.0 - 400.0 * math.log10(1.0 / max(min(sc, 0.999), 0.001) - 1.0)
            wdl = f"+{w} ={d} -{l}"
            delta_pp = sc * 100.0 - 43.6
            delta_elo = elo - 1275.0
            print(
                f"{cfg['name']:28s} | {wdl:13s} | {100*sc:6.1f}% | {elo:8.0f} | "
                f"{delta_pp:+5.1f}pp / {delta_elo:+4.0f} | {np.mean(times_ms):8.1f}"
            )
    finally:
        eng.quit()


def main():
    parser = argparse.ArgumentParser(description="Stage 3 0-Ply Decoding Benchmark on v1.2.2.")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--skip-phase2", action="store_true")
    parser.add_argument("--extend-lambda", action="store_true", help="5,000-FEN extended lambda x alpha U-curve sweep.")
    parser.add_argument("--sweep-only", action="store_true", help="Skip live Stockfish matches in --extend-lambda mode.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model_for_eval(base_dir / "checkpoints/raypher_5M_v1_2_2_best.pt", "4M", device)
    hl = HLGaussLoss(num_bins=cfg.num_bins, v_min=cfg.hl_v_min, v_max=cfg.hl_v_max, sigma_ratio=cfg.hl_sigma_ratio).to(device)
    val_ds = MemmapChessDataset(base_dir / "data/labeled_test_v2_sharp")
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH)) if DEFAULT_TOKENIZER_PATH.exists() else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)

    if args.extend_lambda:
        cache = cache_offline_2k(model, hl, val_ds, 5000, device)
        best_ext, ref_08_05 = run_extended_lambda_sweep(cache)
        print(f"\nRef l=0.08,a=0.05: regret={ref_08_05['regret']:.5f} | Best: {best_ext['name']} regret={best_ext['regret']:.5f}")
        if not args.sweep_only and best_ext["regret"] < ref_08_05["regret"] - 1e-6 and not best_ext["pure_green"]:
            run_phase2(model, hl, tok, device, [best_ext], n_games=args.games)
        return

    cache = cache_offline_2k(model, hl, val_ds, 2000, device)
    best_f, best_r, best_c = run_phase1(cache)
    print(f"\nSelected for Phase 2:\n  Fusion   : {best_f['name']}\n  Risk     : {best_r['name']}\n  Combined : {best_c['name']}")

    if not args.skip_phase2:
        run_phase2(model, hl, tok, device, [best_f, best_r, best_c], n_games=args.games)


if __name__ == "__main__":
    main()
