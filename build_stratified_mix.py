"""RAYPHER-CHESS-V1.0: Stratified IID Dataset Builder (10% Open / 50% Sharp Mid / 20% End / 20% Puzzles)."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import os
import random
import chess
import chess.engine
import numpy as np
import polars as pl
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm

from dataset_compiler import encode_fens_zero_loop
from label_stockfish import PROMO_TO_ID, _canon_move_idx, _score_to_cp_mate, _score_to_win_prob
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer


def _count_pieces_and_fullmove(fen: str) -> tuple[int, int]:
    parts = fen.split(" ")
    board_str = parts[0]
    fullmove = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 20
    pieces = sum(1 for c in board_str if c.isalpha())
    return pieces, fullmove


def _fetch_puzzle_fens(target_puzzles: int) -> list[str]:
    """Stream Lichess/chess-puzzles from Hugging Face and extract after-blunder puzzle FENs."""
    ds = load_dataset("Lichess/chess-puzzles", split="train", streaming=True)
    fens: list[str] = []
    for row in tqdm(ds, total=target_puzzles, desc="Streaming Lichess/chess-puzzles"):
        fen = row.get("FEN")
        moves = (row.get("Moves") or "").split()
        if not fen or not moves:
            continue
        # First move in Lichess puzzle is the opponent's blunder; puzzle starts after pushing it
        b = chess.Board(fen)
        try:
            b.push_uci(moves[0])
            fens.append(b.fen())
        except ValueError:
            continue
        if len(fens) >= target_puzzles:
            break
    return fens


def _label_stratified_chunk(args: tuple[list[tuple[str, bool]], str, int, int, int]) -> dict[str, list]:
    """Label FENs with Stockfish MultiPV<=256; optionally keep only sharp high-swing middlegames."""
    items, stockfish_path, k_cand, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(nodes=nodes)

    out = {
        "fen": [], "cand_from": [], "cand_to": [], "cand_promo": [],
        "cand_win_prob": [], "cand_cp": [], "cand_mate": [], "cand_valid_mask": [],
        "pv_a1": [], "pv_a2": [],
    }
    try:
        for fen, require_swing in items:
            board = chess.Board(fen)
            legal = list(board.legal_moves)
            if not legal:
                continue
            infos = engine.analyse(board, limit, multipv=min(256, len(legal)))
            if not isinstance(infos, list):
                infos = [infos]

            move_eval: dict[chess.Move, tuple[float, list[chess.Move]]] = {}
            ordered: list[chess.Move] = []
            for info in infos:
                pv, score = info.get("pv"), info.get("score")
                if not pv or score is None:
                    continue
                mv = pv[0]
                if mv not in move_eval:
                    cp_raw, mate_raw = _score_to_cp_mate(score, board.turn)
                    move_eval[mv] = (_score_to_win_prob(score, board.turn), cp_raw, mate_raw, pv)
                    ordered.append(mv)
            if not ordered:
                continue

            if require_swing and len(ordered) >= 2:
                swing = move_eval[ordered[0]][0] - move_eval[ordered[1]][0]
                if swing <= 0.10:
                    continue

            a1_mv = ordered[0]
            _, _, _, a1_pv = move_eval[a1_mv]
            is_blk = board.turn == chess.BLACK
            pv_a1 = _canon_move_idx(a1_mv, is_blk)
            pv_a2 = _canon_move_idx(a1_pv[1], is_blk) if (len(a1_pv) > 1 and a1_pv[1].promotion is None) else -1

            chosen = ordered[:8]
            rest = ordered[8:]
            need = k_cand - len(chosen)
            if need > 0 and rest:
                chosen.extend(rest if len(rest) <= need else rng.sample(rest, need))
            rng.shuffle(chosen)

            cf = np.zeros(k_cand, dtype=np.uint8)
            ct = np.zeros(k_cand, dtype=np.uint8)
            cp = np.zeros(k_cand, dtype=np.uint8)
            cw = np.zeros(k_cand, dtype=np.float16)
            ccp = np.zeros(k_cand, dtype=np.int16)
            cmate = np.zeros(k_cand, dtype=np.int8)
            cm = np.zeros(k_cand, dtype=np.bool_)
            for i, mv in enumerate(chosen[:k_cand]):
                cf[i], ct[i] = mv.from_square, mv.to_square
                cp[i] = PROMO_TO_ID[mv.promotion]
                cw[i] = np.float16(move_eval[mv][0])
                ccp[i], cmate[i] = move_eval[mv][1], move_eval[mv][2]
                cm[i] = True

            out["fen"].append(fen)
            out["cand_from"].append(cf); out["cand_to"].append(ct); out["cand_promo"].append(cp)
            out["cand_win_prob"].append(cw); out["cand_cp"].append(ccp); out["cand_mate"].append(cmate)
            out["cand_valid_mask"].append(cm)
            out["pv_a1"].append(pv_a1); out["pv_a2"].append(pv_a2)
    finally:
        engine.quit()
    return out


def build_stratified(
    clean_parquet: Path,
    out_dir: Path,
    total_fens: int = 256_000,
    nodes: int = 5000,
    stockfish_path: str = "/opt/homebrew/bin/stockfish",
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    df = pl.read_parquet(clean_parquet, columns=["fen"])
    all_fens = df["fen"].to_list()
    rng.shuffle(all_fens)

    n_open = int(total_fens * 0.10)
    n_mid = int(total_fens * 0.50)
    n_end = int(total_fens * 0.20)
    n_puz = total_fens - (n_open + n_mid + n_end)

    openings, middlegames, endgames = [], [], []
    # Oversample middlegame candidates 3x so after ΔWin% > 0.10 filter we hit ~n_mid
    for fen in all_fens:
        pieces, fm = _count_pieces_and_fullmove(fen)
        if pieces <= 12 and len(endgames) < n_end:
            endgames.append((fen, False))
        elif 3 <= fm <= 8 and pieces > 12 and len(openings) < n_open:
            openings.append((fen, False))
        elif 9 <= fm <= 28 and pieces > 12 and len(middlegames) < n_mid * 3:
            middlegames.append((fen, True))
        if len(openings) >= n_open and len(endgames) >= n_end and len(middlegames) >= n_mid * 3:
            break

    puzzles = [(f, False) for f in _fetch_puzzle_fens(n_puz)]
    work = openings + middlegames + endgames + puzzles
    rng.shuffle(work)
    print(f"Queued: open={len(openings)}, mid_cand={len(middlegames)}, end={len(endgames)}, puz={len(puzzles)}")

    workers = max(1, (os.cpu_count() or 4) - 1)
    chunk_sz = 250
    chunks = [(work[i : i + chunk_sz], stockfish_path, 16, nodes, seed + idx) for idx, i in enumerate(range(0, len(work), chunk_sz))]

    fens_out, cf_l, ct_l, cp_l, cw_l, ccp_l, cmate_l, cm_l, a1_l, a2_l = [], [], [], [], [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(_label_stratified_chunk, chunks), total=len(chunks), desc=f"Labeling (nodes={nodes})"):
            fens_out.extend(res["fen"])
            cf_l.extend(res["cand_from"]); ct_l.extend(res["cand_to"]); cp_l.extend(res["cand_promo"])
            cw_l.extend(res["cand_win_prob"]); ccp_l.extend(res["cand_cp"]); cmate_l.extend(res["cand_mate"])
            cm_l.extend(res["cand_valid_mask"])
            a1_l.extend(res["pv_a1"]); a2_l.extend(res["pv_a2"])

    # Final IID shuffle + deduplicate (board_ids, is_black, castling, ep_sq)
    idx = np.random.default_rng(seed).permutation(len(fens_out))
    fens_shuf = [fens_out[i] for i in idx]

    tok = Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH)) if DEFAULT_TOKENIZER_PATH.exists() else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)
    board_arrays = encode_fens_zero_loop(pl.DataFrame({"fen": fens_shuf}), tok)

    seen_keys: set[bytes] = set()
    keep_pos: list[int] = []
    b_ids, b_blk, b_cast, b_ep = board_arrays["board_ids"], board_arrays["is_black"], board_arrays["castling"], board_arrays["ep_sq"]
    for pos in range(len(fens_shuf)):
        key = b_ids[pos].tobytes() + bytes((int(b_blk[pos]), int(b_cast[pos]), int(b_ep[pos])))
        if key not in seen_keys:
            seen_keys.add(key)
            keep_pos.append(pos)
    keep_arr = np.asarray(keep_pos, dtype=np.int64)
    idx = idx[keep_arr]

    out_dir.mkdir(parents=True, exist_ok=True)
    for k, arr in board_arrays.items():
        np.save(out_dir / f"{k}.npy", np.ascontiguousarray(arr[keep_arr]))
    np.save(out_dir / "cand_from.npy", np.stack(cf_l)[idx].astype(np.uint8))
    np.save(out_dir / "cand_to.npy", np.stack(ct_l)[idx].astype(np.uint8))
    np.save(out_dir / "cand_promo.npy", np.stack(cp_l)[idx].astype(np.uint8))
    np.save(out_dir / "cand_win_prob.npy", np.stack(cw_l)[idx].astype(np.float16))
    np.save(out_dir / "cand_cp.npy", np.stack(ccp_l)[idx].astype(np.int16))
    np.save(out_dir / "cand_mate.npy", np.stack(cmate_l)[idx].astype(np.int8))
    np.save(out_dir / "cand_valid_mask.npy", np.stack(cm_l)[idx].astype(np.bool_))
    np.save(out_dir / "pv_a1.npy", np.asarray(a1_l, dtype=np.int16)[idx])
    np.save(out_dir / "pv_a2.npy", np.asarray(a2_l, dtype=np.int16)[idx])
    print(f"Saved {len(keep_arr):,} deduplicated stratified IID FENs -> {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build stratified IID dataset mix.")
    base = Path(__file__).resolve().parent / "data"
    p.add_argument("--input", type=Path, default=base / "clean_train.parquet")
    p.add_argument("--out-dir", type=Path, default=base / "labeled_stratified")
    p.add_argument("--total-fens", type=int, default=256_000)
    p.add_argument("--nodes", type=int, default=5000)
    args = p.parse_args()
    build_stratified(args.input, args.out_dir, args.total_fens, args.nodes)


if __name__ == "__main__":
    main()
