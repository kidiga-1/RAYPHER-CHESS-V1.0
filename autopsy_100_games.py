"""Standalone 100-Game Oracle Autopsy for v1.2.2 Stage 3 (l=0.08, a=0.05, 0-ply)."""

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


def phase_of(board: chess.Board, ply_num: int) -> str:
    if ply_num <= 16:
        return "Opening"
    if len(board.piece_map()) <= 12:
        return "Endgame"
    return "Middlegame"


@torch.no_grad()
def model_diagnostics_on_fen(model, hl: HLGaussLoss, tok: Tokenizer, board: chess.Board, played_mv: chess.Move, best_mv: chess.Move | None, device: torch.device):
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

    mu, sig, _ = compute_blue_stats(value_logits, hl.centers.float())
    lpg = compute_green_log_probs(logits_a1, fsq_t, tsq_t, pr_t, is_b, vm_t)

    mu_np = mu[0].float().cpu().numpy()
    sig_np = sig[0].float().cpu().numpy()
    lpg_np = lpg[0].float().cpu().numpy()

    p_idx = legal.index(played_mv)
    b_idx = legal.index(best_mv) if (best_mv is not None and best_mv in legal) else None

    blue_order = np.argsort(-mu_np)
    green_order = np.argsort(-lpg_np)
    blue_rank_best = int(np.where(blue_order == b_idx)[0][0]) + 1 if b_idx is not None else -1
    green_rank_best = int(np.where(green_order == b_idx)[0][0]) + 1 if b_idx is not None else -1

    mu_sorted = np.sort(mu_np)[::-1]
    top1_minus_top2 = float(mu_sorted[0] - mu_sorted[1]) if len(mu_sorted) >= 2 else 0.0

    return {
        "blue_rank_of_best": blue_rank_best,
        "green_rank_of_best": green_rank_best,
        "mu_played": float(mu_np[p_idx]),
        "mu_best": float(mu_np[b_idx]) if b_idx is not None else None,
        "sigma_played": float(sig_np[p_idx]),
        "top1_minus_top2_mu": top1_minus_top2,
        "is_top_bin_saturated": bool(float(mu_np.max()) >= 0.90),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model_for_eval(base_dir / "checkpoints/raypher_5M_v1_2_2_best.pt", "4M", device)
    hl = HLGaussLoss(num_bins=cfg.num_bins, v_min=cfg.hl_v_min, v_max=cfg.hl_v_max, sigma_ratio=cfg.hl_sigma_ratio).to(device)
    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH)) if DEFAULT_TOKENIZER_PATH.exists() else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)

    sf_path = "/opt/homebrew/bin/stockfish"
    play_eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    play_eng.configure({"UCI_LimitStrength": True, "UCI_Elo": 1320, "Threads": 1})

    oracle = chess.engine.SimpleEngine.popen_uci(sf_path)
    oracle.configure({"Threads": 2, "Hash": 64})
    oracle_limit = chess.engine.Limit(depth=10)

    jsonl_path = base_dir / "autopsy_v122_stage3.jsonl"
    records = []
    t_start = time.perf_counter()

    try:
        with open(jsonl_path, "w") as fout:
            for g_idx in range(100):
                board = chess.Board()
                mw = (g_idx % 2 == 0)
                moves_uci = []
                while not board.is_game_over(claim_draw=True) and board.ply() < 120:
                    if (board.turn == chess.WHITE) == mw:
                        mv = select_move_stage3(model, hl, tok, board, device, lam=0.08, alpha=0.05, risk_if_winning=False, use_cvar=False)
                    else:
                        mv = play_eng.play(board, chess.engine.Limit(time=0.02)).move
                    moves_uci.append(mv.uci())
                    board.push(mv)

                s = _adjudicate(board, play_eng, mw)
                outcome = "Win" if s == 1.0 else ("Draw" if s == 0.5 else "Loss")
                term = classify_termination(board, outcome)

                # Post-game oracle replay
                rb = chess.Board()
                raypher_cps = []
                biggest_drop = None
                pov_color = chess.WHITE if mw else chess.BLACK

                for ply_i, uci in enumerate(moves_uci):
                    mv = chess.Move.from_uci(uci)
                    is_r_turn = (rb.turn == chess.WHITE) == mw
                    if is_r_turn:
                        fen_before = rb.fen()
                        ib = oracle.analyse(rb, oracle_limit)
                        cp_b = ib["score"].pov(pov_color).score(mate_score=10000)
                        best_mv = ib["pv"][0] if ib.get("pv") else None
                        raypher_cps.append(cp_b)
                        rb.push(mv)

                        ia = oracle.analyse(rb, oracle_limit)
                        cp_a = ia["score"].pov(pov_color).score(mate_score=10000)
                        drop = cp_b - cp_a
                        if drop >= 200 and (biggest_drop is None or drop > biggest_drop["cp_drop"]):
                            reply = ia["pv"][0] if ia.get("pv") else None
                            is_cap_chk = (reply is not None) and (rb.is_capture(reply) or rb.gives_check(reply))
                            cp_d2 = oracle.analyse(rb, chess.engine.Limit(depth=2))["score"].pov(pov_color).score(mate_score=10000)
                            is_1ply = bool(is_cap_chk and ((cp_b - cp_d2) >= 200 or cp_d2 <= -5000))
                            biggest_drop = {
                                "ply": ply_i + 1,
                                "fen": fen_before,
                                "phase": phase_of(chess.Board(fen_before), ply_i + 1),
                                "played_move": uci,
                                "oracle_best_move": best_mv.uci() if best_mv else None,
                                "cp_drop": int(drop),
                                "is_1ply_hang": is_1ply,
                            }
                    else:
                        rb.push(mv)

                final_cp = oracle.analyse(rb, oracle_limit)["score"].pov(pov_color).score(mate_score=10000)
                peak_cp = int(max(raypher_cps)) if raypher_cps else 0
                min_cp = int(min(raypher_cps)) if raypher_cps else 0

                th_loss = (peak_cp >= 300 and outcome == "Loss")
                th_draw = (peak_cp >= 300 and outcome == "Draw")
                saved = (min_cp <= -300 and outcome in ("Win", "Draw"))

                turning = None
                if outcome == "Loss" or th_draw:
                    if biggest_drop is not None:
                        b_tmp = chess.Board(biggest_drop["fen"])
                        diag = model_diagnostics_on_fen(
                            model, hl, tok, b_tmp,
                            chess.Move.from_uci(biggest_drop["played_move"]),
                            chess.Move.from_uci(biggest_drop["oracle_best_move"]) if biggest_drop["oracle_best_move"] else None,
                            device,
                        )
                        turning = {**biggest_drop, **diag}
                        if (diag["blue_rank_of_best"] == 1 or diag["green_rank_of_best"] == 1) and turning["played_move"] != turning["oracle_best_move"]:
                            cat = "A. Non-Scaling: Head Disagreement"
                        elif diag["is_top_bin_saturated"] or (th_draw and term == "3fold_repetition"):
                            cat = "B. Non-Scaling: Top-Bin Saturation / Endgame Shuffle"
                        elif turning["is_1ply_hang"]:
                            cat = "C. Borderline: 1-Ply Hang (Both Heads Blind)"
                        else:
                            cat = "D. Scaling / 0-Ply Horizon: Deep Tactical Refutation"
                        turning["category"] = cat
                    else:
                        cat = "B. Non-Scaling: Top-Bin Saturation / Endgame Shuffle" if (th_draw and term == "3fold_repetition") else "E. Gradual Positional Outplay"
                        turning = {"category": cat, "cp_drop": 0, "phase": "Endgame" if len(rb.piece_map()) <= 12 else "Middlegame", "ply": len(moves_uci), "played_move": "-", "oracle_best_move": "-"}

                rec = {
                    "game_id": g_idx + 1,
                    "outcome": outcome,
                    "color": "W" if mw else "B",
                    "plies": len(moves_uci),
                    "termination": term,
                    "peak_cp": peak_cp,
                    "min_cp": min_cp,
                    "final_cp": int(final_cp),
                    "throwaway_loss": th_loss,
                    "throwaway_draw": th_draw,
                    "saved_game": saved,
                    "turning_point": turning,
                    "moves_uci": moves_uci,
                }
                records.append(rec)
                fout.write(json.dumps(rec) + "\n")
                if (g_idx + 1) % 20 == 0:
                    w_c = sum(r["outcome"] == "Win" for r in records)
                    d_c = sum(r["outcome"] == "Draw" for r in records)
                    l_c = sum(r["outcome"] == "Loss" for r in records)
                    print(f"[{g_idx+1:3d}/100] +{w_c} ={d_c} -{l_c} ({time.perf_counter()-t_start:.0f}s)")
    finally:
        play_eng.quit()
        oracle.quit()

    # Summary Tables
    w_tot = sum(r["outcome"] == "Win" for r in records)
    d_tot = sum(r["outcome"] == "Draw" for r in records)
    l_tot = sum(r["outcome"] == "Loss" for r in records)
    sc = (w_tot + 0.5 * d_tot) / 100.0
    elo = 1320.0 - 400.0 * math.log10(1.0 / max(min(sc, 0.999), 0.001) - 1.0)

    print(f"\n=== 1. OUTCOME x TERMINATION BREAKDOWN (+{w_tot} ={d_tot} -{l_tot}, {100*sc:.1f}%, ~{elo:.0f} Elo) ===")
    for out in ("Win", "Draw", "Loss"):
        sub = [r for r in records if r["outcome"] == out]
        terms = {}
        for r in sub:
            terms[r["termination"]] = terms.get(r["termination"], 0) + 1
        wb = f"W={sum(r['color']=='W' for r in sub)} / B={sum(r['color']=='B' for r in sub)}"
        print(f"  {out:4s} ({len(sub):2d}, {wb}): {terms}")

    th_l = sum(r["throwaway_loss"] for r in records)
    th_d = sum(r["throwaway_draw"] for r in records)
    saved_c = sum(r["saved_game"] for r in records)
    sc_no_th = (w_tot + th_l + 0.5 * (d_tot - th_d) + th_d) / 100.0
    elo_no_th = 1320.0 - 400.0 * math.log10(1.0 / max(min(sc_no_th, 0.999), 0.001) - 1.0)
    print(f"\n=== 2. THROW-AWAY AUDIT (peak_cp >= +300) ===")
    print(f"  throwaway_loss: {th_l} | throwaway_draw: {th_d} | saved_game (min<=-300): {saved_c}")
    print(f"  If throw-aways converted to Wins: {100*sc_no_th:.1f}% (~{elo_no_th:.0f} Elo, cost = {elo_no_th - elo:+.0f} Elo)")

    print(f"\n=== 3. FAILURE ATTRIBUTION (Losses + Throw-Away Draws) ===")
    bad = [r for r in records if r["outcome"] == "Loss" or r["throwaway_draw"]]
    cats = {}
    for r in bad:
        c = r["turning_point"]["category"]
        cats[c] = cats.get(c, 0) + 1
    for c, cnt in sorted(cats.items()):
        print(f"  {c:55s}: {cnt:2d} ({100*cnt/max(len(bad),1):5.1f}%)")

    print(f"\n=== 4. TOP-10 WORST THROW-AWAY GAMES ===")
    th_games = sorted([r for r in records if r["throwaway_loss"] or r["throwaway_draw"]], key=lambda x: -x["peak_cp"])[:10]
    print("  ID  | Peak cp | Result | Phase      | Ply | Played vs Best | Category")
    for r in th_games:
        tp = r["turning_point"]
        print(
            f"  G{r['game_id']:02d} | {r['peak_cp']:+7d} | {r['outcome']:6s} | {tp['phase']:10s} | "
            f"{tp['ply']:3d} | {tp['played_move']} vs {tp['oracle_best_move']} | {tp['category']}"
        )


if __name__ == "__main__":
    main()
