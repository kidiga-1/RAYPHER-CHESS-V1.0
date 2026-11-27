"""Download >=2000 Elo (both players) Lichess games and Stockfish evals from Hugging Face."""

from pathlib import Path
import argparse
import polars as pl
from datasets import load_dataset
from tqdm import tqdm


def download_high_elo_games(
    target_games: int,
    min_elo: int,
    local_parquet: Path,
    output_path: Path,
    max_scan: int = 500_000,
) -> int:
    """Stream Lichess/standard-chess-games, keep both players >= min_elo, merge with local."""
    rows: list[dict] = []
    if local_parquet.exists():
        local_df = (
            pl.scan_parquet(local_parquet)
            .filter(
                (pl.col("WhiteElo") >= min_elo)
                & (pl.col("BlackElo") >= min_elo)
                & pl.col("movetext").is_not_null()
            )
            .collect()
        )
        rows.extend(local_df.to_dicts())
        print(f"Loaded {len(rows)} local games with both players >= {min_elo} Elo.")

    seen_sites = {r.get("Site") for r in rows if r.get("Site")}
    ds = load_dataset("Lichess/standard-chess-games", split="train", streaming=True)

    pbar = tqdm(total=target_games, initial=len(rows), desc=f"Downloading >= {min_elo} Elo games")
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > max_scan:
            break
        w_elo = row.get("WhiteElo")
        b_elo = row.get("BlackElo")
        movetext = row.get("movetext")
        site = row.get("Site")
        if (
            w_elo is not None
            and b_elo is not None
            and w_elo >= min_elo
            and b_elo >= min_elo
            and movetext
            and site not in seen_sites
        ):
            seen_sites.add(site)
            rows.append(row)
            pbar.update(1)
            if len(rows) >= target_games:
                break
    pbar.close()

    df = pl.DataFrame(
        rows,
        infer_schema_length=None,
        schema_overrides={"WhiteTitle": pl.String, "BlackTitle": pl.String},
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    print(f"Saved {len(df)} games (scanned {scanned} HF rows) -> {output_path}")
    return len(df)


def download_lichess_evals(target_fens: int, output_path: Path) -> int:
    """Stream Stockfish-evaluated FENs from Lichess/chess-position-evaluations."""
    ds = load_dataset("Lichess/chess-position-evaluations", split="train", streaming=True)
    rows: list[dict] = []
    for row in tqdm(ds, total=target_fens, desc="Downloading Stockfish evals"):
        rows.append(row)
        if len(rows) >= target_fens:
            break
    df = pl.DataFrame(rows, infer_schema_length=None)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    print(f"Saved {len(df)} Stockfish-evaluated FENs -> {output_path}")
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download >=2000 Elo games and Stockfish evals.")
    parser.add_argument("--target-games", type=int, default=5000)
    parser.add_argument("--min-elo", type=int, default=2000)
    parser.add_argument("--max-scan", type=int, default=400_000)
    parser.add_argument("--target-evals", type=int, default=50_000)
    parser.add_argument("--skip-evals", action="store_true")
    parser.add_argument(
        "--local-parquet",
        type=Path,
        default=Path("/Users/raykidiga/Desktop/Data/lichess_games.parquet"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    args = parser.parse_args()

    download_high_elo_games(
        target_games=args.target_games,
        min_elo=args.min_elo,
        local_parquet=args.local_parquet,
        output_path=args.out_dir / "lichess_games_elo2000.parquet",
        max_scan=args.max_scan,
    )
    if not args.skip_evals and args.target_evals > 0:
        download_lichess_evals(
            target_fens=args.target_evals,
            output_path=args.out_dir / "lichess_evals.parquet",
        )


if __name__ == "__main__":
    main()
