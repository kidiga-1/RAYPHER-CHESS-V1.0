"""RAYPHER-CHESS-V1.0: Honest 0-Ply Evaluation Harness (vs Stockfish & Head-to-Head vs Checkpoint)."""

import argparse
from pathlib import Path
import chess
import chess.engine
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from board_embedder import ChessNativeEmbedderV3
from dataset_compiler import encode_fens_zero_loop
from inference import rank_legal_moves_0ply
from loss import HLGaussLoss, RaypherLoss
from model import AuxLossFreeMoE, RaypherChessV1, RMSNorm, TIER_CONFIGS
from tokenizer_v3 import DEFAULT_TOKENIZER_PATH, build_rust_board_tokenizer
from train import MemmapChessDataset, evaluate

PROMO_TO_ID = {None: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 4}


def _build_legacy_4m(sd: dict, device: torch.device) -> nn.Module:
    """Minimal loader for pre-GAB (smolgen.pa, head_dim=64, d_head=64) checkpoints."""

    class _LegacySmolgen(nn.Module):
        def __init__(self, d_model, n_heads):
            super().__init__()
            self.compress = nn.Linear(d_model, 32, bias=False)
            self.fc1 = nn.Linear(64 * 32, 128, bias=False)
            self.norm1 = RMSNorm(128)
            self.fc2 = nn.Linear(128, n_heads * 64, bias=False)
            self.pa = nn.Parameter(torch.zeros(n_heads, 64, 64))
            self.n_heads = n_heads

        def forward(self, x):
            B = x.shape[0]
            g = F.silu(self.norm1(self.fc1(self.compress(x).reshape(B, -1))))
            dyn = self.fc2(g).view(B, self.n_heads, 64, 1)
            return self.pa.unsqueeze(0) + dyn * self.pa.unsqueeze(0)

    class _LegacyAttn(nn.Module):
        def __init__(self, d_model, n_heads):
            super().__init__()
            self.n_heads, self.head_dim = n_heads, d_model // n_heads
            self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.w_gate = nn.Linear(d_model, n_heads, bias=True)
            self.wo = nn.Linear(d_model, d_model, bias=False)
            self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
            self.smolgen = _LegacySmolgen(d_model, n_heads)
            suf = torch.zeros(3, 67, dtype=torch.bool)
            suf[:, :64] = True
            suf[:, 64:] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
            self.register_buffer("suf_mask", suf, persistent=False)

        def _qkv(self, x):
            B, T, _ = x.shape
            q, k, v = self.wqkv(x).chunk(3, dim=-1)
            return (
                self.q_norm(q.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2),
                self.k_norm(k.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2),
                v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2),
            )

        def forward_prefix(self, x):
            B, T, D = x.shape
            q, k, v = self._qkv(x)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.smolgen(x).to(q.dtype))
            gate = torch.sigmoid(self.w_gate(x)).transpose(1, 2).unsqueeze(-1)
            return self.wo((out * gate).transpose(1, 2).contiguous().view(B, T, D)), (k, v)

        def forward_suffix(self, xs, kv):
            B, K, S, D = xs.shape
            xf = xs.reshape(B * K, S, D)
            qs, ks, vs = self._qkv(xf)
            kp, vp = kv
            k_all = torch.cat((kp.unsqueeze(1).expand(B, K, self.n_heads, 64, self.head_dim).reshape(B * K, self.n_heads, 64, self.head_dim), ks), 2)
            v_all = torch.cat((vp.unsqueeze(1).expand(B, K, self.n_heads, 64, self.head_dim).reshape(B * K, self.n_heads, 64, self.head_dim), vs), 2)
            out = F.scaled_dot_product_attention(qs, k_all, v_all, attn_mask=self.suf_mask)
            gate = torch.sigmoid(self.w_gate(xf)).transpose(1, 2).unsqueeze(-1)
            return self.wo((out * gate).transpose(1, 2).contiguous().view(B, K, S, D))

    class _LegacyBlk(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.attn = RMSNorm(256), _LegacyAttn(256, 4)
            self.norm2, self.moe = RMSNorm(256), AuxLossFreeMoE(256, 112, 4, 2)

        def forward_prefix(self, x):
            a, kv = self.attn.forward_prefix(self.norm1(x))
            x = x + a
            m, _ = self.moe(self.norm2(x))
            return x + m, kv

        def forward_suffix(self, xs, kv):
            xs = xs + self.attn.forward_suffix(self.norm1(xs), kv)
            m, _ = self.moe(self.norm2(xs))
            return xs + m

    class _LegacyPol(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_from, self.w_to = nn.Linear(256, 64, bias=False), nn.Linear(256, 64, bias=False)

        def forward(self, h):
            return torch.einsum("bid,bjd->bij", self.w_from(h), self.w_to(h)).reshape(h.shape[0], 4096) * (64 ** -0.5)

    class _LegacyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedder = ChessNativeEmbedderV3(256)
            self.blocks = nn.ModuleList([_LegacyBlk() for _ in range(6)])
            self.norm_f = RMSNorm(256)
            self.value_head = nn.Linear(256, 128, bias=False)
            self.policy_head = _LegacyPol()

        def forward_prefix_only(self, b_ids, is_blk, cast, ep, hm):
            x = self.embedder.encode_board(b_ids, is_blk, cast, ep, hm)
            kvs = ()
            for b in self.blocks:
                x, kv = b.forward_prefix(x)
                kvs += (kv,)
            return x, self.norm_f(x), kvs, self.policy_head(self.norm_f(x)), None

        def forward_suffix_only(self, f, t, p, is_blk, kvs):
            xs = self.embedder.encode_moves(f, t, p, is_blk)
            for b, kv in zip(self.blocks, kvs):
                xs = b.forward_suffix(xs, kv)
            return self.value_head(self.norm_f(xs[:, :, 2, :])), None

    net = _LegacyNet().to(device)
    net.load_state_dict({k: v for k, v in sd.items() if not k.startswith("mtp_block.")}, strict=True)
    net.eval()
    return net


def load_model_for_eval(ckpt_path: Path, tier: str, device: torch.device) -> tuple[nn.Module, object]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["model"]
    if "shared_posenc" not in sd:
        return _build_legacy_4m(sd, device), TIER_CONFIGS[tier]
    cfg = ck.get("cfg", TIER_CONFIGS[tier])
    model = RaypherChessV1(cfg).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, cfg


def select_move_0ply(
    model: nn.Module,
    hl_gauss: HLGaussLoss,
    tok: Tokenizer,
    board: chess.Board,
    device: torch.device,
) -> tuple[chess.Move, bool]:
    """Single batched prefix-cached 0-ply pass + threefold-repetition wrapper + Green legality check."""
    legal = list(board.legal_moves)
    enc = encode_fens_zero_loop(pl.DataFrame({"fen": [board.fen()]}), tok)

    K = len(legal)
    f_sq = np.array([[m.from_square for m in legal]], dtype=np.uint8)
    t_sq = np.array([[m.to_square for m in legal]], dtype=np.uint8)
    promo = np.array([[PROMO_TO_ID[m.promotion] for m in legal]], dtype=np.uint8)
    mask = np.ones((1, K), dtype=np.bool_)

    with torch.autocast("mps", dtype=torch.bfloat16):
        _, win_probs, green_idx = rank_legal_moves_0ply(
            model,
            hl_gauss,
            torch.from_numpy(enc["board_ids"].copy()).to(device),
            torch.from_numpy(enc["is_black"].copy()).to(device),
            torch.from_numpy(enc["castling"].copy()).to(device),
            torch.from_numpy(enc["ep_sq"].copy()).to(device),
            torch.from_numpy(enc["halfmove"].copy()).to(device),
            torch.from_numpy(f_sq).to(device),
            torch.from_numpy(t_sq).to(device),
            torch.from_numpy(promo).to(device),
            torch.from_numpy(mask).to(device),
        )

    wp = win_probs[0].float().cpu().numpy()

    is_rep_list = []
    for mv in legal:
        board.push(mv)
        is_rep_list.append(board.can_claim_threefold_repetition() or board.is_repetition(3))
        board.pop()
    non_rep_wps = [float(wp[i]) for i, rep in enumerate(is_rep_list) if not rep]
    best_non_rep = max(non_rep_wps) if non_rep_wps else float(wp.max())
    for i, is_rep in enumerate(is_rep_list):
        if is_rep and best_non_rep >= 0.45:
            wp[i] = 0.5

    best_move = legal[int(np.argmax(wp))]
    if green_idx is None:
        return best_move, False
    g = int(green_idx[0].item())
    is_blk = board.turn == chess.BLACK
    if g >= 4096:
        rem = g - 4096
        cf = 48 + rem // 12
        df = (rem % 12) // 4 - 1
        ct = 56 + ((cf & 7) + df)
        gp = (rem % 4) + 1
        gf, gt = (cf ^ 56 if is_blk else cf), (ct ^ 56 if is_blk else ct)
        green_legal = any(m.from_square == gf and m.to_square == gt and PROMO_TO_ID[m.promotion] == gp for m in legal)
    else:
        gf, gt = (g // 64) ^ 56 if is_blk else (g // 64), (g % 64) ^ 56 if is_blk else (g % 64)
        green_legal = any(m.from_square == gf and m.to_square == gt and m.promotion is None for m in legal)
    return best_move, green_legal


def select_move_1ply_critic(
    model: nn.Module,
    hl_gauss: HLGaussLoss,
    tok: Tokenizer,
    board: chess.Board,
    device: torch.device,
    top_m: int = 4,
) -> tuple[chess.Move, bool]:
    """0-ply proposal + batched 1-ply opponent-reply self-critic over Top-M candidates."""
    legal = list(board.legal_moves)
    enc = encode_fens_zero_loop(pl.DataFrame({"fen": [board.fen()]}), tok)
    K = len(legal)
    f_sq = np.array([[m.from_square for m in legal]], dtype=np.uint8)
    t_sq = np.array([[m.to_square for m in legal]], dtype=np.uint8)
    promo = np.array([[PROMO_TO_ID[m.promotion] for m in legal]], dtype=np.uint8)
    mask = np.ones((1, K), dtype=np.bool_)

    with torch.autocast("mps", dtype=torch.bfloat16):
        _, win_probs, green_idx = rank_legal_moves_0ply(
            model, hl_gauss,
            torch.from_numpy(enc["board_ids"].copy()).to(device),
            torch.from_numpy(enc["is_black"].copy()).to(device),
            torch.from_numpy(enc["castling"].copy()).to(device),
            torch.from_numpy(enc["ep_sq"].copy()).to(device),
            torch.from_numpy(enc["halfmove"].copy()).to(device),
            torch.from_numpy(f_sq).to(device),
            torch.from_numpy(t_sq).to(device),
            torch.from_numpy(promo).to(device),
            torch.from_numpy(mask).to(device),
        )
    wp0 = win_probs[0].float().cpu().numpy()

    green_legal = False
    if green_idx is not None:
        g = int(green_idx[0].item())
        is_blk = board.turn == chess.BLACK
        if g >= 4096:
            rem = g - 4096
            cf = 48 + rem // 12
            df = (rem % 12) // 4 - 1
            ct = 56 + ((cf & 7) + df)
            gp = (rem % 4) + 1
            gf, gt = (cf ^ 56 if is_blk else cf), (ct ^ 56 if is_blk else ct)
            green_legal = any(m.from_square == gf and m.to_square == gt and PROMO_TO_ID[m.promotion] == gp for m in legal)
        else:
            gf, gt = (g // 64) ^ 56 if is_blk else (g // 64), (g % 64) ^ 56 if is_blk else (g % 64)
            green_legal = any(m.from_square == gf and m.to_square == gt and m.promotion is None for m in legal)

    cand_indices = np.argsort(-wp0)[:min(top_m, K)]
    scores = np.full(len(cand_indices), -1.0, dtype=np.float32)
    opp_fens, opp_legals, opp_slots = [], [], []
    for ci, idx in enumerate(cand_indices):
        mv = legal[int(idx)]
        board.push(mv)
        if board.is_checkmate():
            board.pop()
            return mv, green_legal
        if board.is_stalemate() or board.is_insufficient_material() or board.is_repetition(3) or board.can_claim_threefold_repetition():
            scores[ci] = 0.5
        else:
            opp_fens.append(board.fen())
            opp_legals.append(list(board.legal_moves))
            opp_slots.append(ci)
        board.pop()

    if opp_fens:
        M = len(opp_fens)
        max_k = max(len(ol) for ol in opp_legals)
        enc_o = encode_fens_zero_loop(pl.DataFrame({"fen": opp_fens}), tok)
        fo = np.zeros((M, max_k), dtype=np.uint8)
        to = np.zeros((M, max_k), dtype=np.uint8)
        po = np.zeros((M, max_k), dtype=np.uint8)
        vmo = np.zeros((M, max_k), dtype=np.bool_)
        for j, ol in enumerate(opp_legals):
            kj = len(ol)
            fo[j, :kj] = [m.from_square for m in ol]
            to[j, :kj] = [m.to_square for m in ol]
            po[j, :kj] = [PROMO_TO_ID[m.promotion] for m in ol]
            vmo[j, :kj] = True
        with torch.autocast("mps", dtype=torch.bfloat16):
            _, opp_wp, _ = rank_legal_moves_0ply(
                model, hl_gauss,
                torch.from_numpy(enc_o["board_ids"].copy()).to(device),
                torch.from_numpy(enc_o["is_black"].copy()).to(device),
                torch.from_numpy(enc_o["castling"].copy()).to(device),
                torch.from_numpy(enc_o["ep_sq"].copy()).to(device),
                torch.from_numpy(enc_o["halfmove"].copy()).to(device),
                torch.from_numpy(fo).to(device),
                torch.from_numpy(to).to(device),
                torch.from_numpy(po).to(device),
                torch.from_numpy(vmo).to(device),
            )
        opp_wp_np = opp_wp.float().cpu().numpy()
        for j, ci in enumerate(opp_slots):
            scores[ci] = 1.0 - float(opp_wp_np[j, :len(opp_legals[j])].max())

    return legal[int(cand_indices[int(np.argmax(scores))])], green_legal


def _adjudicate(board: chess.Board, engine: chess.engine.SimpleEngine, model_is_white: bool) -> float:
    if board.is_game_over(claim_draw=True):
        res = board.result(claim_draw=True)
        if res == "1-0":
            return 1.0 if model_is_white else 0.0
        if res == "0-1":
            return 0.0 if model_is_white else 1.0
        return 0.5
    info = engine.analyse(board, chess.engine.Limit(depth=12))
    cp = info["score"].pov(chess.WHITE if model_is_white else chess.BLACK).score(mate_score=10000) or 0
    return 1.0 if cp >= 150 else (0.0 if cp <= -150 else 0.5)


def play_stockfish_match(
    model: nn.Module, hl_gauss: HLGaussLoss, tok: Tokenizer,
    stockfish_path: str, sf_elo: int, n_games: int, device: torch.device,
    critic_top_m: int = 0,
) -> None:
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": sf_elo, "Threads": 1})
    wins = draws = losses = green_legal_cnt = green_total = 0

    try:
        for g_idx in range(n_games):
            board = chess.Board()
            model_is_white = (g_idx % 2 == 0)
            while not board.is_game_over(claim_draw=True) and board.ply() < 120:
                if (board.turn == chess.WHITE) == model_is_white:
                    mv, g_ok = (
                        select_move_1ply_critic(model, hl_gauss, tok, board, device, top_m=critic_top_m)
                        if critic_top_m > 0
                        else select_move_0ply(model, hl_gauss, tok, board, device)
                    )
                    green_legal_cnt += int(g_ok)
                    green_total += 1
                    board.push(mv)
                else:
                    board.push(engine.play(board, chess.engine.Limit(time=0.02)).move)

            s = _adjudicate(board, engine, model_is_white)
            wins += int(s == 1.0); draws += int(s == 0.5); losses += int(s == 0.0)
    finally:
        engine.quit()

    pct = (wins + 0.5 * draws) / max(1, n_games) * 100.0
    g_leg = green_legal_cnt / max(1, green_total) * 100.0
    print(f"vs Stockfish (Elo {sf_elo}, {n_games} games): +{wins} ={draws} -{losses} ({pct:.1f}%) | Green Free-Gen Legality={g_leg:.1f}%")


def play_head_to_head(
    model_a: nn.Module, hl_a: HLGaussLoss, model_b: nn.Module, hl_b: HLGaussLoss, tok: Tokenizer,
    stockfish_path: str, n_games: int, device: torch.device, label_b: str,
) -> None:
    engine = chess.engine.SimpleEngine.popen_uci(stockfish_path)
    wins = draws = losses = 0
    try:
        for g_idx in range(n_games):
            board = chess.Board()
            a_is_white = (g_idx % 2 == 0)
            while not board.is_game_over(claim_draw=True) and board.ply() < 120:
                a_turn = (board.turn == chess.WHITE) == a_is_white
                mv, _ = select_move_0ply(model_a if a_turn else model_b, hl_a if a_turn else hl_b, tok, board, device)
                board.push(mv)
            s = _adjudicate(board, engine, a_is_white)
            wins += int(s == 1.0); draws += int(s == 0.5); losses += int(s == 0.0)
    finally:
        engine.quit()

    pct = (wins + 0.5 * draws) / max(1, n_games) * 100.0
    print(f"vs {label_b} ({n_games} games): +{wins} ={draws} -{losses} ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAYPHER-CHESS-V1.0.")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--tier", choices=list(TIER_CONFIGS.keys()), default="4M")
    parser.add_argument("--ckpt", type=Path, default=base_dir / "checkpoints" / "raypher_4M_best.pt")
    parser.add_argument("--vs-ckpt", type=Path, default=None, help="Optional opponent checkpoint for head-to-head.")
    parser.add_argument("--val-dir", type=Path, default=base_dir / "data" / "labeled_test")
    parser.add_argument("--stockfish", type=str, default="/opt/homebrew/bin/stockfish")
    parser.add_argument("--sf-elo", type=int, default=1320)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--critic-top-m", type=int, default=0, help="If >0, use 1-ply Top-M self-critic.")
    parser.add_argument("--skip-offline", action="store_true")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, cfg = load_model_for_eval(args.ckpt, args.tier, device)
    v_min = getattr(cfg, "hl_v_min", 0.0)
    v_max = getattr(cfg, "hl_v_max", 1.0)
    sigma_r = getattr(cfg, "hl_sigma_ratio", 0.75)
    hl_gauss = HLGaussLoss(num_bins=cfg.num_bins, sigma_ratio=sigma_r, v_min=v_min, v_max=v_max).to(device)
    green_w = 0.35 if (getattr(cfg, "use_promo_head", False) and v_min < 0.0) else (0.0 if not getattr(cfg, "use_green_head", True) else 0.2)
    loss_fn = RaypherLoss(num_bins=cfg.num_bins, green_weight=green_w, v_min=v_min, v_max=v_max, sigma_ratio=sigma_r).to(device)

    if not args.skip_offline and isinstance(model, RaypherChessV1):
        val_ds = MemmapChessDataset(args.val_dir)
        val_m = evaluate(model, loss_fn, val_ds, batch_size=32, device=device)
        print(
            f"Offline Val ({val_ds.n:,} FENs): "
            f"val_loss={val_m['val_loss']:.4f} | val_win_mae={val_m['val_win_mae']:.4f} | "
            f"green_top1={val_m['val_green_top1']*100:.2f}%"
        )

    tok = (
        Tokenizer.from_file(str(DEFAULT_TOKENIZER_PATH))
        if DEFAULT_TOKENIZER_PATH.exists()
        else build_rust_board_tokenizer(DEFAULT_TOKENIZER_PATH)
    )
    play_stockfish_match(model, hl_gauss, tok, args.stockfish, args.sf_elo, args.games, device, critic_top_m=args.critic_top_m)

    if args.vs_ckpt is not None:
        opp, opp_cfg = load_model_for_eval(args.vs_ckpt, args.tier, device)
        opp_hl = HLGaussLoss(
            num_bins=opp_cfg.num_bins,
            sigma_ratio=getattr(opp_cfg, "hl_sigma_ratio", 0.75),
            v_min=getattr(opp_cfg, "hl_v_min", 0.0),
            v_max=getattr(opp_cfg, "hl_v_max", 1.0),
        ).to(device)
        play_head_to_head(model, hl_gauss, opp, opp_hl, tok, args.stockfish, args.games, device, args.vs_ckpt.name)


if __name__ == "__main__":
    main()
