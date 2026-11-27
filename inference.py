"""RAYPHER-CHESS-V1.0: Zero-Loop 0-Ply Batched Inference (Blue Value + Green Policy)."""

import torch
from loss import HLGaussLoss
from model import RaypherChessV1


@torch.no_grad()
def rank_legal_moves_0ply(
    model: RaypherChessV1,
    hl_gauss: HLGaussLoss,
    board_ids: torch.Tensor,   # [B, 64] uint8
    is_black: torch.Tensor,    # [B] uint8
    castling: torch.Tensor,    # [B] uint8
    ep_sq: torch.Tensor,       # [B] uint8
    halfmove: torch.Tensor,    # [B] uint8
    from_sq: torch.Tensor,     # [B, K] uint8
    to_sq: torch.Tensor,       # [B, K] uint8
    promo: torch.Tensor,       # [B, K] uint8
    valid_mask: torch.Tensor,  # [B, K] bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single batched prefix-cached pass (zero Python loops).
    Returns:
      - best_idx: [B] index into K legal moves (Blue 0-ply argmax)
      - win_probs: [B, K] expected Win% per candidate move
      - green_top_move: [B] argmax over 4096 canonical (from*64 + to) logits
    """
    _, _, kv_caches, logits_a1, _ = model.forward_prefix_only(
        board_ids, is_black, castling, ep_sq, halfmove
    )
    value_logits, _ = model.forward_suffix_only(from_sq, to_sq, promo, is_black, kv_caches)
    win_probs = hl_gauss.expected_win_prob(value_logits)  # [B, K]
    masked_probs = win_probs.masked_fill(~valid_mask, -1.0)
    best_idx = masked_probs.argmax(dim=-1)
    green_top_move = logits_a1.argmax(dim=-1) if logits_a1 is not None else None
    return best_idx, win_probs, green_top_move
