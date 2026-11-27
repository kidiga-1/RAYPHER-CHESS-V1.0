"""RAYPHER-CHESS-V1.0: Chessformer-Aligned Prefix-Cached GAB + AuxLossFreeMoE + Alpha=1 Scaling."""

from dataclasses import dataclass
from functools import reduce
import torch
import torch.nn as nn
import torch.nn.functional as F

from board_embedder import ChessNativeEmbedderV3


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_experts: int
    top_k: int
    exp_dim: int
    gab_d1: int
    gab_d3: int
    num_bins: int = 128
    max_k: int = 16
    use_green_head: bool = True
    use_mtp: bool = True
    use_promo_head: bool = False
    hl_v_min: float = 0.0
    hl_v_max: float = 1.0
    hl_sigma_ratio: float = 0.75
    moe_use_sigmoid: bool = False


# head_dim = 32 across all tiers (doubles look-ahead head capacity vs head_dim=64)
TIER_CONFIGS: dict[str, ModelConfig] = {
    "4M": ModelConfig("4M", n_layers=6, d_model=256, n_heads=8, n_experts=4, top_k=2, exp_dim=112, gab_d1=8, gab_d3=32),
    "9M": ModelConfig("9M", n_layers=8, d_model=384, n_heads=12, n_experts=8, top_k=2, exp_dim=80, gab_d1=16, gab_d3=64),
    "25M": ModelConfig("25M", n_layers=10, d_model=512, n_heads=16, n_experts=8, top_k=2, exp_dim=128, gab_d1=32, gab_d3=128),
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class GeometricAttentionBias(nn.Module):
    """Shared-template Chessformer GAB (Figure 4, 2605.19091): produces full [B, H, 64, 64] bias."""

    def __init__(self, d_model: int, n_heads: int, d1: int, d3: int, shared_posenc: nn.Parameter):
        super().__init__()
        self.n_heads = n_heads
        self.d3 = d3
        self.compress = nn.Linear(d_model, d1, bias=False)
        self.fc1 = nn.Linear(64 * d1, d3, bias=False)
        self.norm1 = RMSNorm(d3)
        self.fc2 = nn.Linear(d3, n_heads * d3, bias=False)
        self.shared_posenc = shared_posenc  # [4096, d3] shared across all layers

    def forward(self, x_board: torch.Tensor) -> torch.Tensor:
        B = x_board.shape[0]
        g = self.compress(x_board).reshape(B, -1)
        g = F.silu(self.norm1(self.fc1(g)))
        q_gab = self.fc2(g).view(B, self.n_heads, self.d3)
        # [B, H, d3] @ [d3, 4096] -> [B, H, 64, 64]
        return (q_gab @ self.shared_posenc.t()).view(B, self.n_heads, 64, 64)


class PrefixSmolgenAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, gab_d1: int, gab_d3: int, shared_posenc: nn.Parameter):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_gate = nn.Linear(d_model, n_heads, bias=True)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.gab = GeometricAttentionBias(d_model, n_heads, gab_d1, gab_d3, shared_posenc)

        suf_mask = torch.zeros(3, 67, dtype=torch.bool)
        suf_mask[:, :64] = True
        suf_mask[:, 64:] = torch.tril(torch.ones(3, 3, dtype=torch.bool))
        self.register_buffer("suf_mask", suf_mask, persistent=False)

    def _project_qkv(self, x: torch.Tensor):
        B, T, _ = x.shape
        q, k, v = self.wqkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward_prefix(self, x_board: torch.Tensor):
        B, T, D = x_board.shape
        q, k, v = self._project_qkv(x_board)
        bias = self.gab(x_board).to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        gate = torch.sigmoid(self.w_gate(x_board)).transpose(1, 2).unsqueeze(-1)
        out = (out * gate).transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(out), (k, v)

    def forward_suffix(self, x_suf: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor]):
        B, K, S, D = x_suf.shape
        x_flat = x_suf.reshape(B * K, S, D)
        q_s, k_s, v_s = self._project_qkv(x_flat)
        k_pre, v_pre = kv_cache
        k_pre_exp = k_pre.unsqueeze(1).expand(B, K, self.n_heads, 64, self.head_dim).reshape(B * K, self.n_heads, 64, self.head_dim)
        v_pre_exp = v_pre.unsqueeze(1).expand(B, K, self.n_heads, 64, self.head_dim).reshape(B * K, self.n_heads, 64, self.head_dim)
        k_all = torch.cat((k_pre_exp, k_s), dim=2)
        v_all = torch.cat((v_pre_exp, v_s), dim=2)
        out = F.scaled_dot_product_attention(q_s, k_all, v_all, attn_mask=self.suf_mask)
        gate = torch.sigmoid(self.w_gate(x_flat)).transpose(1, 2).unsqueeze(-1)
        out = (out * gate).transpose(1, 2).contiguous().view(B, K, S, D)
        return self.wo(out)


class AuxLossFreeMoE(nn.Module):
    """Fused 2-Einsum Aux-Loss-Free MoE + Shared Expert (zero loops)."""

    def __init__(self, d_model: int, exp_dim: int, n_experts: int = 8, top_k: int = 2, use_sigmoid: bool = False):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.use_sigmoid = use_sigmoid
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(n_experts, dtype=torch.float32))
        self.register_buffer("last_load", torch.full((n_experts,), top_k / n_experts, dtype=torch.float32))
        self.register_buffer("_load_sum", torch.zeros(n_experts, dtype=torch.float32), persistent=False)
        self.register_buffer("_token_count", torch.zeros((), dtype=torch.float32), persistent=False)

        self.w13 = nn.Parameter(torch.empty(n_experts, 2 * exp_dim, d_model))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_model, exp_dim))
        nn.init.normal_(self.w13, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

        self.sh_w13 = nn.Linear(d_model, 2 * exp_dim, bias=False)
        self.sh_w2 = nn.Linear(exp_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        x_flat = x.reshape(-1, orig_shape[-1])
        logits = self.router(x_flat).float()
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
        scores = torch.sigmoid(logits) if self.use_sigmoid else F.softmax(logits, dim=-1)

        _, top_idx = torch.topk(scores + self.expert_bias, self.top_k, dim=-1)
        mask = torch.zeros_like(scores).scatter_(1, top_idx, 1.0)
        route_w = scores * mask
        route_w = (route_w / route_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)

        if self.training:
            self._load_sum.add_(mask.detach().sum(dim=0))
            self._token_count.add_(float(mask.shape[0]))
            self.last_load.copy_(self._load_sum / self._token_count.clamp_min(1.0))

        h13 = torch.einsum("nd,ekd->nek", x_flat, self.w13)
        h_gate, h_up = h13.chunk(2, dim=-1)
        h_act = (F.silu(h_gate) * h_up) * route_w.unsqueeze(-1)
        routed_out = torch.einsum("neh,edh->nd", h_act, self.w2)

        sh_gate, sh_up = self.sh_w13(x_flat).chunk(2, dim=-1)
        shared_out = self.sh_w2(F.silu(sh_gate) * sh_up)
        return (routed_out + shared_out).view(orig_shape), z_loss


class PrefixTransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, shared_posenc: nn.Parameter):
        super().__init__()
        self.res_scale = 6.0 / cfg.n_layers  # alpha = 1 relative to 4M (L=6) baseline (2611.15291)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = PrefixSmolgenAttention(cfg.d_model, cfg.n_heads, cfg.gab_d1, cfg.gab_d3, shared_posenc)
        self.norm2 = RMSNorm(cfg.d_model)
        self.moe = AuxLossFreeMoE(
            cfg.d_model, cfg.exp_dim, cfg.n_experts, cfg.top_k,
            use_sigmoid=getattr(cfg, "moe_use_sigmoid", False),
        )

    def forward_prefix(self, x: torch.Tensor):
        attn_out, kv = self.attn.forward_prefix(self.norm1(x))
        x = x + self.res_scale * attn_out
        moe_out, z_loss = self.moe(self.norm2(x))
        return x + self.res_scale * moe_out, kv, z_loss

    def forward_suffix(self, x_suf: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor]):
        x_suf = x_suf + self.res_scale * self.attn.forward_suffix(self.norm1(x_suf), kv_cache)
        moe_out, z_loss = self.moe(self.norm2(x_suf))
        return x_suf + self.res_scale * moe_out, z_loss


class BilinearPolicyHead(nn.Module):
    """Direct 64x64 bilinear policy head + optional 8x3x4 (96-slot) promotion head."""

    def __init__(self, d_model: int, use_promo_head: bool = False):
        super().__init__()
        self.w_from = nn.Linear(d_model, d_model, bias=False)
        self.w_to = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_model ** -0.5
        self.promo_head = nn.Linear(d_model, 12, bias=False) if use_promo_head else None

    def forward(self, h_board: torch.Tensor) -> torch.Tensor:
        q = self.w_from(h_board)
        k = self.w_to(h_board)
        base = torch.einsum("bid,bjd->bij", q, k).reshape(h_board.shape[0], 4096) * self.scale
        if self.promo_head is None:
            return base
        # Rank 7 squares (48..55) x 3 capture/push directions x 4 promo types (n/b/r/q) = 96 distinct slots
        promo_logits = self.promo_head(h_board[:, 48:56, :]).reshape(h_board.shape[0], 96)
        return torch.cat((base, promo_logits), dim=-1)


class SequentialMTPBlock(nn.Module):
    """Lightweight Depth-1 MTP block: injects ground-truth a1* onto 64 squares to predict a2*."""

    def __init__(self, cfg: ModelConfig, shared_posenc: nn.Parameter):
        super().__init__()
        self.moved_from_emb = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.moved_to_emb = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = PrefixSmolgenAttention(cfg.d_model, cfg.n_heads, cfg.gab_d1, cfg.gab_d3, shared_posenc)
        self.norm2 = RMSNorm(cfg.d_model)
        self.w13 = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.w2 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, h_board: torch.Tensor, pv_a1: torch.Tensor) -> torch.Tensor:
        B, _, D = h_board.shape
        valid = (pv_a1 >= 0).view(B, 1, 1)
        safe_a1 = pv_a1.clamp_min(0).long()
        from_idx = (safe_a1 // 64).view(B, 1, 1).expand(B, 1, D)
        to_idx = (safe_a1 % 64).view(B, 1, 1).expand(B, 1, D)

        delta = torch.zeros_like(h_board)
        delta = delta.scatter_add(1, from_idx, self.moved_from_emb.to(h_board.dtype).expand(B, 1, D) * valid)
        delta = delta.scatter_add(1, to_idx, self.moved_to_emb.to(h_board.dtype).expand(B, 1, D) * valid)

        x = h_board + delta
        attn_out, _ = self.attn.forward_prefix(self.norm1(x))
        x = x + attn_out
        g, u = self.w13(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w2(F.silu(g) * u)


class RaypherChessV1(nn.Module):
    """RAYPHER-CHESS-V1.0: 0-ply Searchless Chess Transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedder = ChessNativeEmbedderV3(cfg.d_model)
        # Single shared GAB posenc template across all layers (Chessformer Figure 4)
        self.shared_posenc = nn.Parameter(torch.randn(4096, cfg.gab_d3) * 0.02)
        self.blocks = nn.ModuleList([PrefixTransformerBlock(cfg, self.shared_posenc) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.value_head = nn.Linear(cfg.d_model, cfg.num_bins, bias=False)
        self.policy_head = (
            BilinearPolicyHead(cfg.d_model, use_promo_head=getattr(cfg, "use_promo_head", False))
            if getattr(cfg, "use_green_head", True)
            else None
        )
        self.mtp_block = SequentialMTPBlock(cfg, self.shared_posenc) if getattr(cfg, "use_mtp", True) else None

    def _run_prefix(self, x_board: torch.Tensor):
        def _step(state, block):
            x, caches, z_sum = state
            x, kv, z = block.forward_prefix(x)
            return x, caches + (kv,), z_sum + z

        return reduce(_step, self.blocks, (x_board, (), x_board.new_zeros((), dtype=torch.float32)))

    def _run_suffix(self, x_suf: torch.Tensor, kv_caches: tuple):
        def _step(state, pair):
            x, z_sum = state
            block, kv = pair
            x, z = block.forward_suffix(x, kv)
            return x, z_sum + z

        return reduce(_step, zip(self.blocks, kv_caches), (x_suf, x_suf.new_zeros((), dtype=torch.float32)))

    def forward_prefix_only(
        self,
        board_ids: torch.Tensor,
        is_black: torch.Tensor,
        castling: torch.Tensor,
        ep_sq: torch.Tensor,
        halfmove: torch.Tensor,
    ):
        x_board = self.embedder.encode_board(board_ids, is_black, castling, ep_sq, halfmove)
        h_board, kv_caches, z_pre = self._run_prefix(x_board)
        h_norm = self.norm_f(h_board)
        logits_a1 = self.policy_head(h_norm) if self.policy_head is not None else None
        return h_board, h_norm, kv_caches, logits_a1, z_pre

    def forward_suffix_only(
        self,
        from_sq: torch.Tensor,
        to_sq: torch.Tensor,
        promo: torch.Tensor,
        is_black: torch.Tensor,
        kv_caches: tuple,
    ):
        x_suf = self.embedder.encode_moves(from_sq, to_sq, promo, is_black)
        h_suf, z_suf = self._run_suffix(x_suf, kv_caches)
        q_state = self.norm_f(h_suf[:, :, 2, :])
        value_logits = self.value_head(q_state)
        return value_logits, z_suf

    def forward(
        self,
        board_ids: torch.Tensor,
        is_black: torch.Tensor,
        castling: torch.Tensor,
        ep_sq: torch.Tensor,
        halfmove: torch.Tensor,
        from_sq: torch.Tensor,
        to_sq: torch.Tensor,
        promo: torch.Tensor,
        pv_a1: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_board, _, kv_caches, logits_a1, z_pre = self.forward_prefix_only(
            board_ids, is_black, castling, ep_sq, halfmove
        )
        value_logits, z_suf = self.forward_suffix_only(from_sq, to_sq, promo, is_black, kv_caches)

        out = {
            "value_logits": value_logits,
            "logits_a1": logits_a1,
            "z_loss": (z_pre + z_suf) / (2.0 * self.cfg.n_layers),
        }
        if pv_a1 is not None and self.mtp_block is not None and self.policy_head is not None:
            h_mtp = self.mtp_block(h_board, pv_a1)
            out["logits_a2"] = self.policy_head(self.norm_f(h_mtp))
        return out
