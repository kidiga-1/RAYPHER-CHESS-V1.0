"""RAYPHER-CHESS-V1.0: Clean, canonically deduplicate, and split 90/10 train/test FENs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import io
import os
import chess
import chess.pgn
import numpy as np
import polars as pl


def _canonical_key(board: chess.Board) -> bytes:
    """Hashable canonical board state (64 squares + castling + EP) for 0% train/test leakage."""
    fen_parts = board.fen().split(" ")
    board_str, turn, castling, ep = fen_parts[0], fen_parts[1], fen_parts[2], fen_parts[3]
    if turn == "b":
        # Vertical rank flip + piece case swap + castling case swap + EP rank flip
        ranks = board_str.split("/")[::-1]
        board_str = "/".join(ranks).swapcase()
        castling = "".join(sorted(castling.swapcase())) if castling != "-" else "-"
        if ep != "-":
            ep = ep[0] + str(9 - int(ep[1]))
    else:
        castling = "".join(sorted(castling)) if castling != "-" else "-"
    return hashlib.blake2b(f"{board_str}|{castling}|{ep}".encode("ascii"), digest_size=12).digest()


def _extract_chunk(movetexts: list[str], min_ply: int = 4) -> list[tuple[bytes, str, str]]:
    """Worker: parse SAN movetexts into (canonical_hash, fen, move_uci)."""
    out: list[tuple[bytes, str, str]] = []
    for mt in movetexts:
        if not mt:
            continue
        game = chess.pgn.read_game(io.StringIO(mt))
        if game is None:
            continue
        board = game.board()
        for ply, move in enumerate(game.mainline_moves()):
            if ply >= min_ply:
                out.append((_canonical_key(board), board.fen(), move.uci()))
            board.push(move)
    return out


def clean_and_split(
    input_parquet: Path,
    out_dir: Path,
    train_ratio: float = 0.9,
    min_ply: int = 4,
    seed: int = 42,
    chunk_size: int = 500,
) -> tuple[int, int]:
    """Extract, canonically deduplicate, and split into 90% train / 10% test parquets."""
    df = pl.read_parquet(input_parquet, columns=["movetext"]).drop_nulls()
    movetexts = df["movetext"].to_list()
    chunks = [movetexts[i : i + chunk_size] for i in range(0, len(movetexts), chunk_size)]

    workers = max(1, (os.cpu_count() or 4) - 1)
    seen: set[bytes] = set()
    fens: list[str] = []
    ucis: list[str] = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_chunk, chunks, [min_ply] * len(chunks)):
            for key, fen, uci in res:
                if key not in seen:
                    seen.add(key)
                    fens.append(fen)
                    ucis.append(uci)

    clean_df = pl.DataFrame({"fen": fens, "uci": ucis})
    n_total = len(clean_df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    n_train = int(n_total * train_ratio)

    train_df = clean_df[perm[:n_train]]
    test_df = clean_df[perm[n_train:]]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "clean_train.parquet"
    test_path = out_dir / "clean_test.parquet"
    train_df.write_parquet(train_path)
    test_df.write_parquet(test_path)

    print(f"Games: {len(movetexts)} -> Deduplicated canonical FENs: {n_total}")
    print(f"Train ({train_ratio:.0%}): {len(train_df)} -> {train_path}")
    print(f"Test  ({1 - train_ratio:.0%}): {len(test_df)} -> {test_path}")
    return len(train_df), len(test_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, deduplicate, and 90/10 split chess games.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/Users/raykidiga/Desktop/Data/lichess_games.parquet"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument("--train-ratio", type=float, default=0.9)
    parser.add_argument("--min-ply", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clean_and_split(args.input, args.out_dir, args.train_ratio, args.min_ply, args.seed)


if __name__ == "__main__":
    main()
