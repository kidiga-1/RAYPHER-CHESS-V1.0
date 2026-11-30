"""Standalone Stage 3 + Bucket B Fix (0-Ply) Benchmark on v1.2.2."""

import json
import math
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import polars as pl
import torch
from tokenizers import Tokenizer

from dataset_compiler import encode_fens_zero_loop
from eval_harness import _adjudicate, load_model_for_eval
from eval_stage3_decoding import compute_blue_stats, compute_green_log_probs, select_move_stage3
from loss import HLGaussLoss
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer

PROMO_TO_ID = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def classify_termination(board: chess.Board, outcome: str) -> str:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_fifty_moves() or board.can_claim_fifty_moves():
        return "50_move"
    if board.is_repetition(3) or board.can_claim_threefold_repetition():
        return "3fold_repetition"
    return f"adjudication_{outcome.lower()}"


@torch.no_grad()
def select_move_stage3_bucket_b(
    model,
    hl: HLGaussLoss,
    tok: Tokenizer,
    board: chess.Board,
    device: torch.device,
    lam: float = 0.08,
    alpha: float = 0.05,
) -> tuple[chess.Move, str]:
    legal = list(board.legal_moves)

    # Rule 1: Immediate 0-ply checkmate priority
    for mv in legal:
        board.push(mv)
        if board.is_checkmate():
            board.pop()
            return mv, "checkmate_priority"
        board.pop()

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

    mu, sig, _ = compute_blue_stats(value_logits, hl.centers.float())
    lpg = compute_green_log_probs(logits_a1, fsq_t, tsq_t, pr_t, is_b, vm_t)
    score = (mu + lam * lpg - alpha * sig)[0].float().cpu().numpy()
    mu_np = mu[0].float().cpu().numpy()

    is_draw = np.zeros(K, dtype=bool)
    gives_chk = np.zeros(K, dtype=bool)
    is_cap = np.zeros(K, dtype=bool)
    is_pawn = np.zeros(K, dtype=bool)

    for i, mv in enumerate(legal):
        is_cap[i] = board.is_capture(mv)
        is_pawn[i] = (board.piece_type_at(mv.from_square) == chess.PAWN)
        board.push(mv)
        gives_chk[i] = board.is_check()
        is_draw[i] = (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.is_repetition(2)
        )
        board.pop()

    active_idx = np.where(~is_draw)[0]
    mu_best_active = float(mu_np[active_idx].max()) if len(active_idx) > 0 else float(mu_np.max())

    triggered = []
    # Rule 2: Winning repetition & stalemate veto
    if mu_best_active >= 0.85 and is_draw.any():
        score[is_draw] -= 0.50
        triggered.append("draw_veto")

    # Rule 3: Top-bin saturation mating tie-breaker
    if float(mu_np.max()) >= 0.92:
        bonus = 0.004 * gives_chk + 0.003 * is_cap + 0.002 * is_pawn
        score[~is_draw] += bonus[~is_draw]
        triggered.append("mate_tiebreak")

    best_mv = legal[int(np.argmax(score))]
    return best_mv, ("+".join(triggered) if triggered else "none")


def run_phase1_replay(model, hl: HLGaussLoss, tok: Tokenizer, jsonl_path: Path, device: torch.device):
    print("=== PHASE 1: OFFLINE REPLAY ON autopsy_v122_stage3.jsonl ===")
    print("  ID  | Peak cp | Ply | Category                                                | Old  | New  | Chg | Triggered Rule")
    print("  " + "-" * 116)
    with open(jsonl_path) as f:
        for line in f:
            rec = json.loads(line)
            tp = rec.get("turning_point")
            if not tp:
                continue
            is_target = rec.get("throwaway_draw") or (
                rec.get("peak_cp", 0) >= 9000 and tp["category"].startswith(("A.", "B."))
            )
            if not is_target:
                continue

            ply_idx = tp["ply"] - 1
            b = chess.Board()
            if "moves_uci" in rec and len(rec["moves_uci"]) > ply_idx:
                for u in rec["moves_uci"][:ply_idx]:
                    b.push(chess.Move.from_uci(u))
            else:
                b = chess.Board(tp["fen"])

            old_mv = select_move_stage3(model, hl, tok, b, device, lam=0.08, alpha=0.05, risk_if_winning=False, use_cvar=False)
            new_mv, rule = select_move_stage3_bucket_b(model, hl, tok, b, device, lam=0.08, alpha=0.05)
            chg = "YES" if old_mv != new_mv else "no"
            print(
                f"  G{rec['game_id']:02d} | {rec['peak_cp']:+7d} | {tp['ply']:3d} | {tp['category']:55s} | "
                f"{old_mv.uci():4s} | {new_mv.uci():4s} | {chg:3s} | {rule}"
            )


def run_phase2_live(model, hl: HLGaussLoss, tok: Tokenizer, device: torch.device, n_games: int = 100):
    print(f"\n=== PHASE 2: LIVE {n_games}-GAME STOCKFISH 1320 MATCH (Stage 3 + Bucket B Fix) ===")
    eng = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish")
    eng.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1})

    w = d = l = 0
    times_ms = []
    term_counts = {}

    try:
        for g_idx in range(n_games):
            board = chess.Board()
            mw = (g_idx % 2 == 0)
            while not board.is_game_over(claim_draw=True) and board.ply() < 120:
                if (board.turn == chess.WHITE) == mw:
                    t0 = time.perf_counter()
                    mv, _ = select_move_stage3_bucket_b(model, hl, tok, board, device, lam=0.08, alpha=0.05)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                    board.push(mv)
                else:
                    board.push(eng.play(board, chess.engine.Limit(time=0.02)).move)

            s = _adjudicate(board, eng, mw)
            out = "Win" if s == 1.0 else ("Draw" if s == 0.5 else "Loss")
            w += int(s == 1.0); d += int(s == 0.5); l += int(s == 0.0)
            t_key = f"{out}:{classify_termination(board, out)}"
            term_counts[t_key] = term_counts.get(t_key, 0) + 1
    finally:
        eng.quit()

    sc = (w + 0.5 * d) / n_games
    elo = 1320.0 - 400.0 * math.log10(1.0 / max(min(sc, 0.999), 0.001) - 1.0)
    print(
        f"  W-D-L: +{w} ={d} -{l} | Score: {100*sc:.1f}% | Est. Elo: ~{elo:.0f} | "
        f"Delta vs 58.5% (1,380): {100*sc - 58.5:+.1f}pp ({elo - 1380:+.0f} Elo) | "
        f"Delta vs 61.0% (1,398): {100*sc - 61.0:+.1f}pp ({elo - 1398:+.0f} Elo) | "
        f"Avg Speed: {np.mean(times_ms):.1f} ms/move"
    )
    print(f"  Terminations: {dict(sorted(term_counts.items()))}")


def main():
    base_dir = Path(__file__).resolve().parent
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model_for_eval(base_dir / "checkpoints/raypher_5M_v1_2_2_best.pt", "4M", device)
    hl = HLGaussLoss(num_bins=cfg.num_bins, v_min=cfg.hl_v_min, v_max=cfg.hl_v_max, sigma_ratio=cfg.hl_sigma_ratio).to(device)
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH)) if DEFAULT_TOKENIZER_PATH.exists() else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)

    run_phase1_replay(model, hl, tok, base_dir / "autopsy_v122_stage3.jsonl", device)
    run_phase2_live(model, hl, tok, device, n_games=100)


if __name__ == "__main__":
    main()
