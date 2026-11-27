"""RAYPHER-CHESS-V1.0: Multiprocessing Stockfish MultiPV=500 Labeler (K=16 Prefix-Batched Schema)."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import math
import os
import random
import chess
import chess.engine
import numpy as np
import polars as pl
from tokenizers import Tokenizer
from tqdm import tqdm

from dataset_compiler import encode_fens_zero_loop
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer

PROMO_TO_ID = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def _score_to_win_prob(score: chess.engine.PovScore, turn: chess.Color) -> float:
    """Lichess Win% curve with [0.010, 0.990] non-mate clamp and forced mates outside."""
    rel = score.pov(turn)
    if rel.is_mate():
        m = rel.mate()
        if m is not None and m > 0:
            return min(0.999, max(0.991, 1.0 - 0.001 * m))
        n = abs(m) if m is not None else 1
        return max(0.001, min(0.009, 0.001 * n))
    cp = rel.score(mate_score=10000) or 0
    wp = 1.0 / (1.0 + math.exp(-0.00368208 * max(-10000, min(10000, cp))))
    return min(0.990, max(0.010, wp))


def _score_to_cp_mate(score: chess.engine.PovScore, turn: chess.Color) -> tuple[int, int]:
    """Return raw (cp_int16, mate_int8) from side-to-move perspective."""
    rel = score.pov(turn)
    if rel.is_mate():
        m = rel.mate() or 1
        mate_val = max(-127, min(127, int(m)))
        cp_val = 30000 if m > 0 else -30000
        return cp_val, mate_val
    cp_val = max(-30000, min(30000, int(rel.score(mate_score=10000) or 0)))
    return cp_val, 0


def _canon_move_idx(move: chess.Move, is_black: bool) -> int:
    f = move.from_square ^ 56 if is_black else move.from_square
    t = move.to_square ^ 56 if is_black else move.to_square
    return f * 64 + t


def _label_chunk(args: tuple[list[str], str, int, int, int | None, int]) -> dict[str, list]:
    fens, stockfish_path, k_cand, depth, nodes, seed = args
    rng = random.Random(seed)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"Threads": 1, "Hash": 16})
    limit = chess.engine.Limit(nodes=nodes) if nodes is not None else chess.engine.Limit(depth=depth)

    out = {
        "fen": [],
        "cand_from": [],
        "cand_to": [],
        "cand_promo": [],
        "cand_win_prob": [],
        "cand_cp": [],
        "cand_mate": [],
        "cand_valid_mask": [],
        "pv_a1": [],
        "pv_a2": [],
    }

    try:
        for fen in fens:
            board = chess.Board(fen)
            legal = list(board.legal_moves)
            if not legal:
                continue

            infos = engine.analyse(board, limit, multipv=min(256, len(legal)))
            if not isinstance(infos, list):
                infos = [infos]

            # Map move -> (win_prob, pv)
            move_eval: dict[chess.Move, tuple[float, list[chess.Move]]] = {}
            ordered_moves: list[chess.Move] = []
            for info in infos:
                pv = info.get("pv")
                score = info.get("score")
                if not pv or score is None:
                    continue
                mv = pv[0]
                if mv not in move_eval:
                    cp_raw, mate_raw = _score_to_cp_mate(score, board.turn)
                    move_eval[mv] = (_score_to_win_prob(score, board.turn), cp_raw, mate_raw, pv)
                    ordered_moves.append(mv)

            if not ordered_moves:
                continue

            a1_move = ordered_moves[0]
            _, _, _, a1_pv = move_eval[a1_move]
            is_blk = board.turn == chess.BLACK
            pv_a1 = _canon_move_idx(a1_move, is_blk)
            pv_a2 = _canon_move_idx(a1_pv[1], is_blk) if (len(a1_pv) > 1 and a1_pv[1].promotion is None) else -1

            # Sample K=16: top-8 Stockfish + random remaining moves/blunders
            chosen = ordered_moves[:8]
            rest = [m for m in ordered_moves[8:]]
            need = k_cand - len(chosen)
            if need > 0 and rest:
                if len(rest) <= need:
                    chosen.extend(rest)
                else:
                    chosen.extend(rng.sample(rest, need))
            rng.shuffle(chosen)

            cf = np.zeros(k_cand, dtype=np.uint8)
            ct = np.zeros(k_cand, dtype=np.uint8)
            cp = np.zeros(k_cand, dtype=np.uint8)
            cw = np.zeros(k_cand, dtype=np.float16)
            ccp = np.zeros(k_cand, dtype=np.int16)
            cmate = np.zeros(k_cand, dtype=np.int8)
            cm = np.zeros(k_cand, dtype=np.bool_)

            for i, mv in enumerate(chosen[:k_cand]):
                cf[i] = mv.from_square
                ct[i] = mv.to_square
                cp[i] = PROMO_TO_ID[mv.promotion]
                cw[i] = np.float16(move_eval[mv][0])
                ccp[i] = move_eval[mv][1]
                cmate[i] = move_eval[mv][2]
                cm[i] = True

            out["fen"].append(fen)
            out["cand_from"].append(cf)
            out["cand_to"].append(ct)
            out["cand_promo"].append(cp)
            out["cand_win_prob"].append(cw)
            out["cand_cp"].append(ccp)
            out["cand_mate"].append(cmate)
            out["cand_valid_mask"].append(cm)
            out["pv_a1"].append(pv_a1)
            out["pv_a2"].append(pv_a2)
    finally:
        engine.quit()

    return out


def label_dataset(
    parquet_path: Path,
    out_dir: Path,
    n_fens: int,
    stockfish_path: str,
    k_cand: int = 16,
    depth: int = 6,
    nodes: int | None = None,
    offset: int = 0,
    workers: int | None = None,
    chunk_size: int = 500,
) -> int:
    df = pl.read_parquet(parquet_path, columns=["fen"]).slice(offset, n_fens)
    fens = df["fen"].to_list()
    workers = workers or max(1, (os.cpu_count() or 4) - 1)
    chunks = [
        (fens[i : i + chunk_size], stockfish_path, k_cand, depth, nodes, 42 + offset + idx)
        for idx, i in enumerate(range(0, len(fens), chunk_size))
    ]

    all_fens: list[str] = []
    cf_list, ct_list, cp_list, cw_list, ccp_list, cmate_list, cm_list = [], [], [], [], [], [], []
    a1_list, a2_list = [], []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in tqdm(ex.map(_label_chunk, chunks), total=len(chunks), desc="Stockfish MultiPV=500"):
            all_fens.extend(res["fen"])
            cf_list.extend(res["cand_from"])
            ct_list.extend(res["cand_to"])
            cp_list.extend(res["cand_promo"])
            cw_list.extend(res["cand_win_prob"])
            ccp_list.extend(res["cand_cp"])
            cmate_list.extend(res["cand_mate"])
            cm_list.extend(res["cand_valid_mask"])
            a1_list.extend(res["pv_a1"])
            a2_list.extend(res["pv_a2"])

    tok = (
        Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
        if DEFAULT_TOKENIZER_PATH.exists()
        else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)
    )
    board_arrays = encode_fens_zero_loop(pl.DataFrame({"fen": all_fens}), tok)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in board_arrays.items():
        np.save(out_dir / f"{name}.npy", np.ascontiguousarray(arr))

    np.save(out_dir / "cand_from.npy", np.stack(cf_list).astype(np.uint8))
    np.save(out_dir / "cand_to.npy", np.stack(ct_list).astype(np.uint8))
    np.save(out_dir / "cand_promo.npy", np.stack(cp_list).astype(np.uint8))
    np.save(out_dir / "cand_win_prob.npy", np.stack(cw_list).astype(np.float16))
    np.save(out_dir / "cand_cp.npy", np.stack(ccp_list).astype(np.int16))
    np.save(out_dir / "cand_mate.npy", np.stack(cmate_list).astype(np.int8))
    np.save(out_dir / "cand_valid_mask.npy", np.stack(cm_list).astype(np.bool_))
    np.save(out_dir / "pv_a1.npy", np.asarray(a1_list, dtype=np.int16))
    np.save(out_dir / "pv_a2.npy", np.asarray(a2_list, dtype=np.int16))

    print(f"Labeled {len(all_fens)} FENs (K={k_cand}, depth={depth}) -> {out_dir}")
    return len(all_fens)


def main() -> None:
    parser = argparse.ArgumentParser(description="Label FENs with Stockfish MultiPV=500.")
    base_data = Path(__file__).resolve().parent / "data"
    parser.add_argument("--input", type=Path, default=base_data / "clean_train.parquet")
    parser.add_argument("--out-dir", type=Path, default=base_data / "labeled_train")
    parser.add_argument("--n-fens", type=int, default=50_000)
    parser.add_argument("--stockfish", type=str, default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--k-cand", type=int, default=16)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--nodes", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    label_dataset(
        parquet_path=args.input,
        out_dir=args.out_dir,
        n_fens=args.n_fens,
        stockfish_path=args.stockfish,
        k_cand=args.k_cand,
        depth=args.depth,
        nodes=args.nodes,
        offset=args.offset,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
