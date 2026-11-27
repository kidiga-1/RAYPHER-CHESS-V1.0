"""RAYPHER-CHESS-V1.0: Pre-Training Model Verification Gates (Master Plan Section 7)."""

import ast
from pathlib import Path
import time
import polars as pl
import torch
import torch.nn.functional as F

from dataset_compiler import encode_fens_zero_loop, encode_uci_zero_loop
from loss import RaypherLoss
from model import RaypherChessV1, TIER_CONFIGS
from optimizer import ScionHybridV3
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer


def _flip_fen(fen: str) -> str:
    board_str, turn, castling, ep, hm, fm = fen.split(" ")
    flipped_board = "/".join(board_str.split("/")[::-1]).swapcase()
    flipped_turn = "b" if turn == "w" else "w"
    flipped_castling = castling.swapcase() if castling != "-" else "-"
    flipped_ep = ep[0] + str(9 - int(ep[1])) if ep != "-" else "-"
    return f"{flipped_board} {flipped_turn} {flipped_castling} {flipped_ep} {hm} {fm}"


def _flip_uci(uci: str) -> str:
    return f"{uci[0]}{9 - int(uci[1])}{uci[2]}{9 - int(uci[3])}{uci[4:]}"


def gate_1_canonical_symmetry() -> None:
    torch.manual_seed(0)
    tok = build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)
    model = RaypherChessV1(TIER_CONFIGS["4M"]).eval()

    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e3 10 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ]
    ucis = [["e4e5", "g1f3", "f1c4"], ["e5d7", "f3f6", "e1g1"]]

    enc_a = encode_fens_zero_loop(pl.DataFrame({"fen": fens}), tok)
    enc_b = encode_fens_zero_loop(pl.DataFrame({"fen": [_flip_fen(f) for f in fens]}), tok)

    mv_a = encode_uci_zero_loop(pl.Series([u for row in ucis for u in row])).reshape(2, 3, 3)
    mv_b = encode_uci_zero_loop(pl.Series([_flip_uci(u) for row in ucis for u in row])).reshape(2, 3, 3)

    with torch.no_grad():
        out_a = model(
            torch.from_numpy(enc_a["board_ids"].copy()),
            torch.from_numpy(enc_a["is_black"].copy()),
            torch.from_numpy(enc_a["castling"].copy()),
            torch.from_numpy(enc_a["ep_sq"].copy()),
            torch.from_numpy(enc_a["halfmove"].copy()),
            torch.from_numpy(mv_a[:, :, 0].copy()),
            torch.from_numpy(mv_a[:, :, 1].copy()),
            torch.from_numpy(mv_a[:, :, 2].copy()),
        )
        out_b = model(
            torch.from_numpy(enc_b["board_ids"].copy()),
            torch.from_numpy(enc_b["is_black"].copy()),
            torch.from_numpy(enc_b["castling"].copy()),
            torch.from_numpy(enc_b["ep_sq"].copy()),
            torch.from_numpy(enc_b["halfmove"].copy()),
            torch.from_numpy(mv_b[:, :, 0].copy()),
            torch.from_numpy(mv_b[:, :, 1].copy()),
            torch.from_numpy(mv_b[:, :, 2].copy()),
        )

    diff_val = (out_a["value_logits"] - out_b["value_logits"]).abs().max().item()
    diff_pol = (out_a["logits_a1"] - out_b["logits_a1"]).abs().max().item()
    assert diff_val < 1e-4 and diff_pol < 1e-4, f"Symmetry diff: val={diff_val}, pol={diff_pol}"
    print(f"[PASS] Gate 1: Canonical Symmetry (val_diff={diff_val:.2e}, pol_diff={diff_pol:.2e})")


def gate_2_prefix_cache_equivalence() -> None:
    torch.manual_seed(1)
    model = RaypherChessV1(TIER_CONFIGS["4M"]).eval()
    B, K = 2, 4
    b_ids = torch.randint(0, 13, (B, 64), dtype=torch.uint8)
    is_blk = torch.randint(0, 2, (B,), dtype=torch.uint8)
    cast = torch.randint(0, 16, (B,), dtype=torch.uint8)
    ep = torch.randint(0, 65, (B,), dtype=torch.uint8)
    hm = torch.randint(0, 101, (B,), dtype=torch.uint8)
    f_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8)
    t_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8)
    promo = torch.randint(0, 5, (B, K), dtype=torch.uint8)

    with torch.no_grad():
        # Cached prefix + suffix path
        out_cached = model(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo)["value_logits"]

        # Naive full [B*K, 67, D] Prefix-LM pass
        x_board = model.embedder.encode_board(b_ids, is_blk, cast, ep, hm)  # [B, 64, D]
        x_suf = model.embedder.encode_moves(f_sq, t_sq, promo, is_blk)      # [B, K, 3, D]
        x_full = torch.cat((x_board.unsqueeze(1).expand(B, K, 64, -1), x_suf), dim=2).reshape(B * K, 67, -1)

        # Build full [B*K, H, 67, 67] mask: prefix sees prefix (with GAB bias), suffix sees prefix + causal suffix
        for block in model.blocks:
            xn = block.norm1(x_full)
            q, k, v = block.attn._project_qkv(xn)  # [B*K, H, 67, Dh]
            bias_pre = block.attn.gab(xn[:, :64, :])
            H = block.attn.n_heads
            full_bias = torch.full((B * K, H, 67, 67), float("-inf"), dtype=q.dtype)
            full_bias[:, :, :64, :64] = bias_pre.to(q.dtype)
            suf_allowed = block.attn.suf_mask.unsqueeze(0).unsqueeze(0).expand(B * K, H, 3, 67)
            full_bias[:, :, 64:, :] = torch.where(suf_allowed, 0.0, float("-inf")).to(q.dtype)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=full_bias)
            gate = torch.sigmoid(block.attn.w_gate(xn)).transpose(1, 2).unsqueeze(-1)
            attn_out = block.attn.wo((attn_out * gate).transpose(1, 2).contiguous().view(B * K, 67, -1))
            x_full = x_full + block.res_scale * attn_out
            moe_out, _ = block.moe(block.norm2(x_full))
            x_full = x_full + block.res_scale * moe_out

        out_naive = model.value_head(model.norm_f(x_full[:, 66, :])).view(B, K, -1)

    diff = (out_cached - out_naive).abs().max().item()
    assert diff < 1e-4, f"Prefix-cache mismatch: {diff}"
    print(f"[PASS] Gate 2: Prefix-Cache Equivalence (max_diff={diff:.2e})")


def gate_3_zero_loop_ast_audit() -> None:
    base = Path(__file__).resolve().parent
    targets = {
        "model.py": {"forward", "forward_prefix", "forward_suffix", "forward_prefix_only", "forward_suffix_only", "_run_prefix", "_run_suffix"},
        "loss.py": {"forward", "target_probs", "expected_win_prob", "_soft_green_ce"},
        "inference.py": {"rank_legal_moves_0ply"},
        "board_embedder.py": {"encode_board", "encode_moves"},
        "optimizer.py": {"zeropower_via_newtonschulz5", "_ns_step"},
    }
    for fname, fn_names in targets.items():
        tree = ast.parse((base / fname).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for sub in ast.walk(node):
                    assert not isinstance(sub, (ast.For, ast.AsyncFor, ast.While)), (
                        f"Loop found in {fname}:{node.name} at line {sub.lineno}"
                    )
    print("[PASS] Gate 3: Zero-Loop AST Audit (0 For/While nodes in all hot paths)")


def gate_4_mps_memory_throughput() -> None:
    device = torch.device("mps")
    for tier, B, K in [("4M", 32, 16), ("25M", 16, 16)]:
        cfg = TIER_CONFIGS[tier]
        model = RaypherChessV1(cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        loss_fn = RaypherLoss(num_bins=cfg.num_bins).to(device)
        opt = ScionHybridV3(model)

        b_ids = torch.randint(0, 13, (B, 64), dtype=torch.uint8, device=device)
        is_blk = torch.randint(0, 2, (B,), dtype=torch.uint8, device=device)
        cast = torch.randint(0, 16, (B,), dtype=torch.uint8, device=device)
        ep = torch.randint(0, 65, (B,), dtype=torch.uint8, device=device)
        hm = torch.randint(0, 101, (B,), dtype=torch.uint8, device=device)
        f_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
        t_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
        promo = torch.randint(0, 5, (B, K), dtype=torch.uint8, device=device)
        win_p = torch.rand((B, K), dtype=torch.float32, device=device)
        mask = torch.ones((B, K), dtype=torch.bool, device=device)
        pv_a1 = torch.randint(0, 4096, (B,), dtype=torch.long, device=device)
        pv_a2 = torch.randint(0, 4096, (B,), dtype=torch.long, device=device)

        # Warmup + timed step
        for _ in range(3):
            opt.zero_grad()
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = model(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo, pv_a1=pv_a1)
            loss, _ = loss_fn(out, win_p, mask, pv_a1, pv_a2)
            loss.backward()
            opt.step()
        torch.mps.synchronize()

        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            opt.zero_grad()
            with torch.autocast("mps", dtype=torch.bfloat16):
                out = model(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo, pv_a1=pv_a1)
            loss, _ = loss_fn(out, win_p, mask, pv_a1, pv_a2)
            loss.backward()
            opt.step()
        torch.mps.synchronize()
        ms = ((time.perf_counter() - t0) / iters) * 1000.0
        mem_gb = torch.mps.current_allocated_memory() / (1024 ** 3)
        assert not torch.isnan(loss).any(), f"NaN loss on {tier}!"
        print(f"[PASS] Gate 4 ({tier}, {n_params/1e6:.2f}M params, B={B}, K={K}): {ms:.1f}ms/step | MPS alloc={mem_gb:.2f} GB")

        del model, loss_fn, opt
        torch.mps.empty_cache()


if __name__ == "__main__":
    gate_1_canonical_symmetry()
    gate_2_prefix_cache_equivalence()
    gate_3_zero_loop_ast_audit()
    gate_4_mps_memory_throughput()
