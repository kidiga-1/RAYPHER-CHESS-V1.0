"""RAYPHER-CHESS-V1.0: Zero-Loop HL-Gauss + Soft MultiPV Green Policy + Sequential MTP Loss."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class HLGaussLoss(nn.Module):
    """Zero-loop Histogram Loss with Gaussian smoothing over uniform Win% bins."""

    def __init__(self, num_bins: int = 128, sigma_ratio: float = 0.75, v_min: float = 0.0, v_max: float = 1.0):
        super().__init__()
        bin_width = (v_max - v_min) / num_bins
        self.sigma = bin_width * sigma_ratio
        self.register_buffer("edges", torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float32))
        self.register_buffer(
            "centers",
            torch.linspace(v_min + 0.5 * bin_width, v_max - 0.5 * bin_width, num_bins, dtype=torch.float32),
        )

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        y_f = y.float().unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((self.edges - y_f) / (self.sigma * math.sqrt(2.0))))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(1e-7)
        return probs / probs.sum(dim=-1, keepdim=True)

    def expected_win_prob(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.centers).sum(dim=-1)

    def forward(self, logits: torch.Tensor, y: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        target = self.target_probs(y)
        log_p = F.log_softmax(logits.float(), dim=-1)
        kl = F.kl_div(log_p, target, reduction="none").sum(dim=-1)
        return (kl * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)


class RaypherLoss(nn.Module):
    """HL-Gauss + Soft MultiPV Green Policy (exploratory prior) + Sequential MTP + z-loss."""

    def __init__(
        self,
        num_bins: int = 128,
        green_weight: float = 0.2,
        z_weight: float = 1e-3,
        tau_sf: float = 0.15,
        v_min: float = 0.0,
        v_max: float = 1.0,
        sigma_ratio: float = 0.75,
    ):
        super().__init__()
        self.hl_gauss = HLGaussLoss(num_bins=num_bins, sigma_ratio=sigma_ratio, v_min=v_min, v_max=v_max)
        self.green_weight = green_weight
        self.z_weight = z_weight
        self.tau_sf = tau_sf

    def _soft_green_ce(
        self,
        logits_a1: torch.Tensor,
        cand_from: torch.Tensor,
        cand_to: torch.Tensor,
        is_black: torch.Tensor,
        cand_win_prob: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        cand_promo: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Soft Boltzmann MultiPV target over legal candidate moves (with distinct promo slots)."""
        B, _ = cand_from.shape
        blk = is_black.bool().view(B, 1)
        c_from = torch.where(blk, cand_from.long() ^ 56, cand_from.long())
        c_to = torch.where(blk, cand_to.long() ^ 56, cand_to.long())
        cand_idx = c_from * 64 + c_to  # [B, K]

        if cand_promo is not None and logits_a1.size(-1) == 4192:
            pr = cand_promo.long()
            is_pr = pr > 0
            df = ((c_to & 7) - (c_from & 7) + 1).clamp(0, 2)
            promo_slot = 4096 + (c_from - 48).clamp(0, 7) * 12 + df * 4 + (pr - 1).clamp(0, 3)
            cand_idx = torch.where(is_pr, promo_slot, cand_idx)

        scaled = (cand_win_prob.float() / self.tau_sf).masked_fill(~cand_valid_mask, -1e9)
        pi_k = F.softmax(scaled, dim=-1) * cand_valid_mask.float()

        target = torch.zeros_like(logits_a1, dtype=torch.float32)
        target.scatter_add_(1, cand_idx, pi_k)
        log_p = F.log_softmax(logits_a1.float(), dim=-1)
        return -(target * log_p).sum(dim=-1).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        cand_win_prob: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        pv_a1: torch.Tensor,
        pv_a2: torch.Tensor,
        mtp_weight: float = 0.3,
        cand_from: torch.Tensor | None = None,
        cand_to: torch.Tensor | None = None,
        is_black: torch.Tensor | None = None,
        cand_promo: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l_val = self.hl_gauss(outputs["value_logits"], cand_win_prob, cand_valid_mask)
        l_z = outputs["z_loss"].float()

        logits_a1 = outputs.get("logits_a1")
        logits_a2 = outputs.get("logits_a2")

        if logits_a1 is not None:
            if cand_from is not None and cand_to is not None and is_black is not None:
                l_a1 = self._soft_green_ce(
                    logits_a1, cand_from, cand_to, is_black, cand_win_prob, cand_valid_mask, cand_promo=cand_promo
                )
            else:
                l_a1 = F.cross_entropy(logits_a1.float(), pv_a1.long(), ignore_index=-1)
        else:
            l_a1 = l_val.new_zeros(())

        if logits_a2 is not None:
            pv_a2_target = pv_a2.long()
            pv_a2_target = pv_a2_target.masked_fill(pv_a2_target >= logits_a2.size(-1), -1)
            l_a2 = (
                F.cross_entropy(logits_a2.float(), pv_a2_target, ignore_index=-1)
                if (pv_a2_target >= 0).any()
                else l_val.new_zeros(())
            )
        else:
            l_a2 = l_val.new_zeros(())

        total = l_val + (self.z_weight * l_z)
        if logits_a1 is not None:
            total = total + (self.green_weight * l_a1)
        if logits_a2 is not None:
            total = total + (mtp_weight * l_a2)
        metrics = {
            "loss_total": total.detach(),
            "loss_val": l_val.detach(),
            "loss_a1": l_a1.detach(),
            "loss_a2": l_a2.detach(),
            "loss_z": l_z.detach(),
        }
        return total, metrics
