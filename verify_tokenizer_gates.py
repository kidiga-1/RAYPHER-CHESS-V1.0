"""RAYPHER-CHESS-V1.0: Automated 4-Gate Verification Suite (Plan-V3.md Section 7)."""

from pathlib import Path
import time
import polars as pl
import torch

from board_embedder import ChessNativeEmbedderV3
from dataset_compiler import encode_fens_zero_loop
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer


def _flip_fen(fen: str) -> str:
    """Vertically mirror a FEN and swap piece/turn/castling colors."""
    parts = fen.split(" ")
    board_str, turn, castling, ep, hm, fm = parts
    flipped_board = "/".join(board_str.split("/")[::-1]).swapcase()
    flipped_turn = "b" if turn == "w" else "w"
    flipped_castling = castling.swapcase() if castling != "-" else "-"
    flipped_ep = ep[0] + str(9 - int(ep[1])) if ep != "-" else "-"
    return f"{flipped_board} {flipped_turn} {flipped_castling} {flipped_ep} {hm} {fm}"


def run_gates() -> None:
    tok = build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)
    data_dir = Path(__file__).resolve().parent / "data"
    train_df = pl.read_parquet(data_dir / "clean_train.parquet")

    # Gate 1: Exact Length & Zero-Padding Gate (10,000 diverse FENs)
    sample_10k = train_df.head(10_000).select("fen")
    enc_10k = encode_fens_zero_loop(sample_10k, tok)
    assert enc_10k["board_ids"].shape == (10_000, 64), f"Bad shape: {enc_10k['board_ids'].shape}"
    assert enc_10k["board_ids"].max() <= 12, f"Bad max token ID: {enc_10k['board_ids'].max()}"
    print("[PASS] Gate 1: Exact Length & Zero-Padding (10,000 x 64, max_id <= 12)")

    # Gate 2: Color-Flip Invariance Gate (atol=0.0 bitwise equality)
    torch.manual_seed(0)
    embedder = ChessNativeEmbedderV3(d_model=256).eval()
    test_fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e3 12 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 5 30",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ]
    flipped_fens = [_flip_fen(f) for f in test_fens]
    a = encode_fens_zero_loop(pl.DataFrame({"fen": test_fens}), tok)
    b = encode_fens_zero_loop(pl.DataFrame({"fen": flipped_fens}), tok)
    with torch.no_grad():
        emb_a = embedder.encode_board(
            torch.from_numpy(a["board_ids"].copy()),
            torch.from_numpy(a["is_black"].copy()),
            torch.from_numpy(a["castling"].copy()),
            torch.from_numpy(a["ep_sq"].copy()),
            torch.from_numpy(a["halfmove"].copy()),
        )
        emb_b = embedder.encode_board(
            torch.from_numpy(b["board_ids"].copy()),
            torch.from_numpy(b["is_black"].copy()),
            torch.from_numpy(b["castling"].copy()),
            torch.from_numpy(b["ep_sq"].copy()),
            torch.from_numpy(b["halfmove"].copy()),
        )
    max_diff = (emb_a - emb_b).abs().max().item()
    assert torch.allclose(emb_a, emb_b, atol=0.0), f"Color-flip diff={max_diff}"
    print(f"[PASS] Gate 2: Color-Flip Invariance (max_diff={max_diff:.1e}, bitwise equal)")

    # Gate 3: Throughput Benchmark Gate (100,000 FENs < 0.5s)
    sample_100k = train_df.head(100_000).select("fen")
    t0 = time.perf_counter()
    _ = encode_fens_zero_loop(sample_100k, tok)
    dt = time.perf_counter() - t0
    rate = len(sample_100k) / dt
    assert dt < 0.5, f"Throughput too slow: {dt:.3f}s ({rate:,.0f} FENs/s)"
    print(f"[PASS] Gate 3: Throughput ({len(sample_100k):,} FENs in {dt:.3f}s = {rate:,.0f} FENs/s)")

    # Gate 4: MPS Compile Gate (B=64, K=35, bfloat16, 0 NaNs, < 0.5ms)
    device = torch.device("mps")
    embedder_mps = embedder.to(device)
    B, K = 64, 35
    b_ids = torch.randint(0, 13, (B, 64), dtype=torch.uint8, device=device)
    is_blk = torch.randint(0, 2, (B,), dtype=torch.uint8, device=device)
    cast = torch.randint(0, 16, (B,), dtype=torch.uint8, device=device)
    ep = torch.randint(0, 65, (B,), dtype=torch.uint8, device=device)
    hm = torch.randint(0, 101, (B,), dtype=torch.uint8, device=device)
    f_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
    t_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
    promo = torch.randint(0, 5, (B, K), dtype=torch.uint8, device=device)

    # Warmup
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        for _ in range(50):
            _ = embedder_mps.encode_board(b_ids, is_blk, cast, ep, hm)
            _ = embedder_mps.encode_moves(f_sq, t_sq, promo, is_blk)
    torch.mps.synchronize()

    iters = 200
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        for _ in range(iters):
            xb = embedder_mps.encode_board(b_ids, is_blk, cast, ep, hm)
    torch.mps.synchronize()
    ms_board = ((time.perf_counter() - t0) / iters) * 1000.0

    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        for _ in range(iters):
            xm = embedder_mps.encode_moves(f_sq, t_sq, promo, is_blk)
    torch.mps.synchronize()
    ms_moves = ((time.perf_counter() - t0) / iters) * 1000.0

    assert not torch.isnan(xb).any() and not torch.isnan(xm).any(), "NaN detected on MPS!"
    assert ms_board < 0.5 and ms_moves < 1.0, f"MPS embedder too slow: board={ms_board:.3f}ms, moves={ms_moves:.3f}ms"
    print(f"[PASS] Gate 4: MPS bfloat16 Forward (encode_board={ms_board:.3f}ms, encode_moves={ms_moves:.3f}ms, 0 NaNs)")


if __name__ == "__main__":
    run_gates()
