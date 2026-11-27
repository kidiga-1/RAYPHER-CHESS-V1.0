"""RAYPHER-CHESS-V1.0: Zero-Loop Polars + HF Tokenizers Memmap Dataset Compiler."""

from pathlib import Path
import argparse
import numpy as np
import polars as pl
from tokenizers import Tokenizer

from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer

# Promo ASCII map: none=0, n=1, b=2, r=3, q=4
PROMO_MAP = {"": 0, "n": 1, "b": 2, "r": 3, "q": 4}


def encode_fens_zero_loop(df: pl.DataFrame, board_tok: Tokenizer) -> dict[str, np.ndarray]:
    """
    Input df columns: ['fen'] (deduplicated).
    Returns contiguous uint8 arrays with zero Python for-loops.
    """
    # 1. Split FEN into 6 fields in Rust SIMD
    parts = df.select(
        pl.col("fen")
        .str.split_exact(" ", 5)
        .struct.rename_fields(["board", "turn", "castling", "ep", "halfmove", "fullmove"])
    ).unnest("fen")

    # 2. Rust SIMD FEN expansion + vocab LUT from HF tokenizer -> contiguous uint8 [N, 64] (a8=0 .. h1=63)
    vocab = board_tok.get_vocab()
    lut = np.zeros(128, dtype=np.uint8)
    for ch, idx in vocab.items():
        if len(ch) == 1 and ord(ch) < 128:
            lut[ord(ch)] = idx
    expanded_bytes = (
        parts["board"]
        .str.replace_many(
            ["/", "1", "2", "3", "4", "5", "6", "7", "8"],
            ["", ".", "..", "...", "....", ".....", "......", ".......", "........"],
        )
        .str.join("")
        .to_list()[0]
        .encode("ascii")
    )
    board_ids = lut[np.frombuffer(expanded_bytes, dtype=np.uint8).reshape(-1, 64)]

    # 3. Vectorized metadata packing in Polars (0 loops)
    meta = parts.select(
        is_black=(pl.col("turn") == "b").cast(pl.UInt8),
        castling=(
            pl.col("castling").str.contains("K").cast(pl.UInt8) * 1
            + pl.col("castling").str.contains("Q").cast(pl.UInt8) * 2
            + pl.col("castling").str.contains("k").cast(pl.UInt8) * 4
            + pl.col("castling").str.contains("q").cast(pl.UInt8) * 8
        ),
        ep_sq=pl.when(pl.col("ep") == "-")
        .then(pl.lit(64, dtype=pl.UInt8))
        .otherwise(
            (pl.col("ep").str.slice(1, 1).cast(pl.UInt8, strict=False) - 1) * 8
            + (pl.col("ep").str.slice(0, 1).str.to_lowercase().cast(pl.Binary).bin.reinterpret(dtype=pl.UInt8) - 97)
        ),
        halfmove=pl.col("halfmove").cast(pl.UInt8).clip(0, 100),
    )

    return {
        "board_ids": board_ids,
        "is_black": meta["is_black"].to_numpy(),
        "castling": meta["castling"].to_numpy(),
        "ep_sq": meta["ep_sq"].to_numpy(),
        "halfmove": meta["halfmove"].to_numpy(),
    }


def encode_uci_zero_loop(uci_series: pl.Series) -> np.ndarray:
    """Vectorized UCI ('e2e4', 'e7e8q') -> [M, 3] uint8 (from_sq, to_sq, promo) in a1=0..h8=63."""
    s = uci_series.to_frame("u")
    out = s.select(
        from_sq=(
            (pl.col("u").str.slice(1, 1).cast(pl.UInt8) - 1) * 8
            + (pl.col("u").str.slice(0, 1).cast(pl.Binary).bin.reinterpret(dtype=pl.UInt8) - 97)
        ),
        to_sq=(
            (pl.col("u").str.slice(3, 1).cast(pl.UInt8) - 1) * 8
            + (pl.col("u").str.slice(2, 1).cast(pl.Binary).bin.reinterpret(dtype=pl.UInt8) - 97)
        ),
        promo=pl.col("u").str.slice(4, 1).replace_strict(PROMO_MAP, default=0, return_dtype=pl.UInt8),
    )
    return out.to_numpy().astype(np.uint8)


def compile_split(parquet_path: Path, out_dir: Path, board_tok: Tokenizer) -> int:
    """Compile a clean parquet split into zero-copy .npy memmap arrays."""
    df = pl.read_parquet(parquet_path)
    arrays = encode_fens_zero_loop(df.select("fen"), board_tok)
    arrays["move_coords"] = encode_uci_zero_loop(df["uci"])

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in arrays.items():
        np.save(out_dir / f"{name}.npy", np.ascontiguousarray(arr))
    n = len(df)
    print(f"Compiled {n} rows -> {out_dir}")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile clean train/test parquets into .npy memmaps.")
    base_data = Path(__file__).resolve().parent / "data"
    parser.add_argument("--train-parquet", type=Path, default=base_data / "clean_train.parquet")
    parser.add_argument("--test-parquet", type=Path, default=base_data / "clean_test.parquet")
    parser.add_argument("--memmap-dir", type=Path, default=base_data / "memmap")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER_PATH)
    args = parser.parse_args()

    if not args.tokenizer.exists():
        board_tok = build_rust_board_tokenizer(args.tokenizer)
    else:
        board_tok = Tokenizer.from_file(str(args.tokenizer))

    compile_split(args.train_parquet, args.memmap_dir / "train", board_tok)
    compile_split(args.test_parquet, args.memmap_dir / "test", board_tok)


if __name__ == "__main__":
    main()
