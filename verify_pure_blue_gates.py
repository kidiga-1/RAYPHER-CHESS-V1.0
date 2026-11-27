"""RAYPHER-CHESS-V1.0: Automated Verification Gates for v1.2-PureBlue."""

import ast
from dataclasses import replace
from pathlib import Path
import time
import torch

from eval_harness import load_model_for_eval
from loss import HLGaussLoss, RaypherLoss
from model import RaypherChessV1, TIER_CONFIGS
from optimizer import ScionHybridV3


def gate_1_hl_gauss_boundary() -> None:
    hl = HLGaussLoss(num_bins=128, sigma_ratio=0.55, v_min=-0.02, v_max=1.02)
    def decode(val: float) -> float:
        probs = hl.target_probs(torch.tensor(val))
        return float((probs * hl.centers).sum().item())

    d998 = decode(0.998)
    d954 = decode(0.954)
    err = abs(d998 - 0.998)
    gap = d998 - d954
    assert err < 0.003, f"Boundary truncation too high: decode(0.998)={d998:.5f}"
    assert gap > 0.040, f"Gap too small: {gap:.5f}"
    print(f"[PASS] Gate 1 (HL-Gauss Boundary): decode(0.998)={d998:.5f} (err={err:.5f}), gap(0.998-0.954)={gap:.5f}")


def gate_2_backward_compat() -> None:
    device = torch.device("mps")
    base_dir = Path(__file__).resolve().parent
    m_v11, cfg_v11 = load_model_for_eval(base_dir / "checkpoints" / "raypher_4M_best.pt", "4M", device)
    cfg_pb = replace(
        TIER_CONFIGS["4M"],
        use_green_head=False,
        use_mtp=False,
        hl_v_min=-0.02,
        hl_v_max=1.02,
        hl_sigma_ratio=0.55,
    )
    m_pb = RaypherChessV1(cfg_pb).to(device).eval()

    B, K = 4, 16
    b_ids = torch.randint(0, 13, (B, 64), dtype=torch.uint8, device=device)
    is_blk = torch.randint(0, 2, (B,), dtype=torch.uint8, device=device)
    cast = torch.randint(0, 16, (B,), dtype=torch.uint8, device=device)
    ep = torch.randint(0, 65, (B,), dtype=torch.uint8, device=device)
    hm = torch.randint(0, 101, (B,), dtype=torch.uint8, device=device)
    f_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
    t_sq = torch.randint(0, 64, (B, K), dtype=torch.uint8, device=device)
    promo = torch.randint(0, 5, (B, K), dtype=torch.uint8, device=device)

    with torch.no_grad(), torch.autocast("mps", dtype=torch.bfloat16):
        o11 = m_v11(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo)
        opb = m_pb(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo)
    assert o11["logits_a1"] is not None and opb["logits_a1"] is None and "logits_a2" not in opb
    print(f"[PASS] Gate 2 (Backward Compat): v1.1 ({cfg_v11.hl_v_min}..{cfg_v11.hl_v_max}) & v1.2-PureBlue ({cfg_pb.hl_v_min}..{cfg_pb.hl_v_max}) both ran cleanly")


def gate_3_param_speed_ast() -> None:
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
                    assert not isinstance(sub, (ast.For, ast.AsyncFor, ast.While)), f"Loop in {fname}:{node.name}"

    device = torch.device("mps")
    cfg_pb = replace(TIER_CONFIGS["4M"], use_green_head=False, use_mtp=False, hl_v_min=-0.02, hl_v_max=1.02, hl_sigma_ratio=0.55)
    model = RaypherChessV1(cfg_pb).to(device)
    loss_fn = RaypherLoss(num_bins=128, v_min=-0.02, v_max=1.02, sigma_ratio=0.55).to(device)
    opt = ScionHybridV3(model)

    tot_p = sum(p.numel() for p in model.parameters())
    scion_p = sum(p.numel() for p in opt.wqkv_params) + sum(p.numel() for p in opt.other_scion)
    adam_p = tot_p - scion_p

    B, K = 128, 16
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

    for _ in range(3):
        opt.zero_grad()
        with torch.autocast("mps", dtype=torch.bfloat16):
            out = model(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo, pv_a1=pv_a1)
        loss, _ = loss_fn(out, win_p, mask, pv_a1, pv_a2)
        loss.backward()
        opt.step()
    torch.mps.synchronize()

    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        opt.zero_grad()
        with torch.autocast("mps", dtype=torch.bfloat16):
            out = model(b_ids, is_blk, cast, ep, hm, f_sq, t_sq, promo, pv_a1=pv_a1)
        loss, _ = loss_fn(out, win_p, mask, pv_a1, pv_a2)
        loss.backward()
        opt.step()
    torch.mps.synchronize()
    ms = ((time.perf_counter() - t0) / iters) * 1000.0
    assert not torch.isnan(loss).any(), "NaN detected!"
    print(f"[PASS] Gate 3 (Param & Speed Audit @ B=128): {tot_p/1e6:.2f}M params (Scion={scion_p/1e6:.2f}M {scion_p/tot_p*100:.1f}%, AdamW={adam_p/1e6:.2f}M {adam_p/tot_p*100:.1f}%) | 0 AST loops | 0 NaNs | {ms:.1f} ms/step")


if __name__ == "__main__":
    gate_1_hl_gauss_boundary()
    gate_2_backward_compat()
    gate_3_param_speed_ast()
