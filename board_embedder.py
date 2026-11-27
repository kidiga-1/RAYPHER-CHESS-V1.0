"""RAYPHER-CHESS-V1.0: Branchless MPS Canonicalizer & Dense 19-Channel Embedder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChessNativeEmbedderV3(nn.Module):
    """
    Zero-loop, branchless MPS module:
    Converts raw HF uint8 board IDs + metadata -> canonical [B, 64, d_model]
    and canonical spatial move tokens [B, K, 3, d_model] (from, to, <|q|>).
    """

    def __init__(self, d_model: int):
        super().__init__()
        # Constant LUTs registered as non-trainable buffers on device
        self.register_buffer("flip_sq_lut", torch.arange(64, dtype=torch.long) ^ 56, persistent=False)
        self.register_buffer(
            "move_flip_lut",
            torch.stack([torch.arange(64, dtype=torch.long), torch.arange(64, dtype=torch.long) ^ 56]),
            persistent=False,
        )
        self.register_buffer(
            "swap_color_lut",
            torch.tensor([0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer("piece_lut", torch.cat([torch.zeros(1, 12), torch.eye(12)]), persistent=False)
        self.register_buffer(
            "castling_lut",
            ((torch.arange(16, dtype=torch.long).unsqueeze(-1) >> torch.arange(4)) & 1).float(),
            persistent=False,
        )
        self.register_buffer("ep_lut", torch.cat([torch.eye(64), torch.zeros(1, 64)]).unsqueeze(-1), persistent=False)

        # Checkerboard square colors: (rank + file) & 1
        sq = torch.arange(64, dtype=torch.long)
        sq_color = (((sq >> 3) + (sq & 7)) & 1).float().view(1, 64, 1)
        self.register_buffer("sq_color", sq_color, persistent=False)

        # Dense 19-dim square feature projection (12 pieces + 4 castling + 1 ep + 1 color + 1 halfmove)
        self.square_proj = nn.Linear(19, d_model, bias=False)
        # Shared learned 2D square coordinates (replaces 1D RoPE to eliminate a1-h8 distance decay)
        self.square_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        # Spatial Action-Value suffix embeddings (replaces 1,968-row UCI table)
        self.role_from = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.role_to = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.promo_emb = nn.Embedding(5, d_model)  # 0=none, 1=n, 2=b, 3=r, 4=q
        self.q_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)

    def encode_board(
        self,
        raw_fen_ids: torch.Tensor,  # [B, 64] uint8 (FEN order a8..h1)
        is_black: torch.Tensor,     # [B]     uint8 (0 or 1)
        castling: torch.Tensor,     # [B]     uint8 (4-bit mask)
        ep_sq: torch.Tensor,        # [B]     uint8 (0..63 or 64)
        halfmove: torch.Tensor,     # [B]     uint8 (0..100)
    ) -> torch.Tensor:
        B = raw_fen_ids.shape[0]
        blk_bool = is_black.bool()
        blk = blk_bool.view(B, 1)
        ids = raw_fen_ids.long()

        # 1. Branchless Canonical Board Alignment (always Friendly Rank 1 at 0..7)
        white_aligned = ids[:, self.flip_sq_lut]
        black_aligned = self.swap_color_lut[ids]
        canon_ids = torch.where(blk, black_aligned, white_aligned)  # [B, 64]

        # 2. 12-dim Piece One-Hot via static LUT
        dtype = self.square_proj.weight.dtype
        pieces_12 = self.piece_lut[canon_ids].to(dtype)

        # 3. Canonical 4-dim Castling Rights via static LUT (swap low 2 bits <-> high 2 bits if Black)
        c = castling.long()
        canon_c = torch.where(blk_bool, ((c & 3) << 2) | ((c >> 2) & 3), c)
        castling_4 = self.castling_lut[canon_c].to(dtype).unsqueeze(1).expand(B, 64, 4)

        # 4. Canonical En-Passant Flag placed directly on target square via static LUT
        ep_l = ep_sq.long()
        canon_ep = torch.where(blk_bool & (ep_l < 64), ep_l ^ 56, ep_l)
        ep_plane = self.ep_lut[canon_ep].to(dtype)

        # 5. Halfmove Clock + Checkerboard Color
        hm_plane = (halfmove.to(dtype) / 100.0).view(B, 1, 1).expand(B, 64, 1)
        color_plane = self.sq_color.to(dtype).expand(B, 64, 1)

        # 6. Concatenate 19 features -> Linear(19, d_model) + Learned 2D Square Pos
        feats_19 = torch.cat([pieces_12, castling_4, ep_plane, color_plane, hm_plane], dim=-1)
        return self.square_proj(feats_19) + self.square_pos  # [B, 64, d_model]

    def encode_moves(
        self,
        from_sq: torch.Tensor,   # [B, K] uint8 (a1=0..h8=63)
        to_sq: torch.Tensor,     # [B, K] uint8 (a1=0..h8=63)
        promo: torch.Tensor,     # [B, K] uint8 (0..4)
        is_black: torch.Tensor,  # [B]    uint8
    ) -> torch.Tensor:
        """Returns [B, K, 3, d_model] suffix tokens: [from_tok, to_tok, <|q|>]."""
        B, K = from_sq.shape
        blk = is_black.long().view(B, 1)
        out_dtype = torch.get_autocast_dtype("mps") if torch.is_autocast_enabled("mps") else self.square_pos.dtype

        # Canonicalize move coordinates for Black-to-move via [2, 64] LUT
        c_from = self.move_flip_lut[blk, from_sq.long()]
        c_to = self.move_flip_lut[blk, to_sq.long()]

        pos_table = self.square_pos.squeeze(0).to(out_dtype)  # [64, d_model]
        tok_from = pos_table[c_from] + self.role_from.to(out_dtype)
        tok_to = pos_table[c_to] + self.role_to.to(out_dtype) + self.promo_emb(promo.long()).to(out_dtype)
        tok_q = self.q_token.squeeze(2).to(out_dtype).expand(B, K, -1)

        return torch.stack((tok_from, tok_to, tok_q), dim=2)  # [B, K, 3, d_model]
