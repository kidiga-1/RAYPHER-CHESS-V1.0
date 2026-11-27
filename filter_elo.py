"""Filter Lichess parquet games for >= 2000 Elo using Polars (zero Python loops)."""

from pathlib import Path
import argparse
import polars as pl


def filter_games(
    input_path: Path,
    output_path: Path,
    min_elo: int = 2000,
    either_player: bool = False,
) -> int:
    """Filter games by Elo threshold and write to parquet."""
    lf = pl.scan_parquet(input_path)
    if either_player:
        cond = (pl.col("WhiteElo") >= min_elo) | (pl.col("BlackElo") >= min_elo)
    else:
        cond = (pl.col("WhiteElo") >= min_elo) & (pl.col("BlackElo") >= min_elo)

    df = lf.filter(cond & pl.col("movetext").is_not_null()).collect()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter Lichess games by Elo.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/Users/raykidiga/Desktop/Data/lichess_games.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "lichess_games_elo2000.parquet",
    )
    parser.add_argument("--min-elo", type=int, default=2000)
    parser.add_argument(
        "--either",
        action="store_true",
        help="Keep games where either White or Black meets min-elo (default: both).",
    )
    args = parser.parse_args()

    count = filter_games(args.input, args.output, args.min_elo, args.either)
    mode = "either player" if args.either else "both players"
    print(f"Saved {count} games ({mode} >= {args.min_elo} Elo) to {args.output}")


if __name__ == "__main__":
    main()
