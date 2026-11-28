"""RAYPHER-CHESS-V1.0: Complete Scion Optimizer (split-QKV Newton-Schulz, shape-batched, fused Adam)."""

import math
import torch
from torch.optim import AdamW


def _ns_step(X: torch.Tensor, a: float = 3.4445, b: float = -4.7750, c: float = 2.0315) -> torch.Tensor:
    A = X @ X.mT
    B = b * A + c * (A @ A)
    return a * X + B @ X


def zeropower_via_newtonschulz5(G: torch.Tensor) -> torch.Tensor:
    """Explicitly unrolled 5-step Newton-Schulz orthogonalization (zero loops)."""
    transposed = G.size(-2) > G.size(-1)
    X = G.bfloat16()
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    X = _ns_step(X)
    X = _ns_step(X)
    X = _ns_step(X)
    X = _ns_step(X)
    X = _ns_step(X)
    if transposed:
        X = X.mT
    return X


class ScionHybridV3:
    """
    Complete Scion Hybrid Optimizer:
    - Slices fused wqkv [3D, D] into 3 separate [D, D] Q/K/V views (2611.15291 Section 3.6.1)
      so Newton-Schulz orthogonalizes Q, K, and V spectra independently while keeping fused forward matmuls.
    - Stacks same-shaped hidden matrices for batched Newton-Schulz.
    - Fused AdamW(weight_decay=0.0) on embeddings, projections, norms, gates, router, GAB, heads.
    - Non-grad DeepSeek-V3 expert_bias sign update.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr_scion: float = 1e-3,
        lr_adam: float = 6e-4,
        momentum: float = 0.95,
        bias_lr: float = 3e-3,
    ):
        self.model = model
        self.lr_scion = lr_scion
        self.momentum = momentum
        self.bias_lr = bias_lr

        scion_keywords = ("wqkv", "wo", "w13", "w2", "sh_w13", "sh_w2")
        self.wqkv_params: list[torch.nn.Parameter] = []
        scion_views: list[torch.Tensor] = []
        adam_params: list[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "wqkv" in name:
                self.wqkv_params.append(p)
                # 3 contiguous [D, D] views for Q, K, V
                scion_views.extend(p.chunk(3, dim=0))
            elif p.ndim >= 2 and any(k in name for k in scion_keywords) and "gab" not in name:
                scion_views.append(p)
            else:
                adam_params.append(p)

        self.other_scion: list[torch.Tensor] = [v for v in scion_views if not any(v._base is p for p in self.wqkv_params)]
        by_shape: dict[tuple[int, ...], list[torch.Tensor]] = {}
        for v in scion_views:
            by_shape.setdefault(tuple(v.shape), []).append(v)

        self.groups: list[list[torch.Tensor]] = list(by_shape.values())
        self.bufs: list[torch.Tensor] = [
            torch.zeros((len(g), *g[0].shape), dtype=torch.float32, device=g[0].device) for g in self.groups
        ]
        self.moes = [m for m in model.modules() if hasattr(m, "expert_bias") and hasattr(m, "last_load")]

        try:
            self.adam = AdamW(adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
        except (RuntimeError, ValueError):
            self.adam = AdamW(adam_params, lr=lr_adam, betas=(0.9, 0.95), weight_decay=0.0)

    def _get_view_grad(self, v: torch.Tensor) -> torch.Tensor:
        if v._base is not None:
            # Slice of wqkv: find parent parameter and offset
            parent = v._base
            if parent.grad is None:
                return torch.zeros_like(v)
            offset = v.storage_offset() - parent.storage_offset()
            rows = v.size(0)
            cols = v.size(1)
            start_row = offset // cols
            return parent.grad[start_row : start_row + rows]
        return v.grad if v.grad is not None else torch.zeros_like(v)

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0) -> None:
        self.adam.step()
        lr = self.lr_scion * lr_scale

        for group, buf in zip(self.groups, self.bufs):
            grads = torch.stack([self._get_view_grad(v) for v in group]).float()
            buf.mul_(self.momentum).add_(grads)
            ortho = zeropower_via_newtonschulz5(buf).float()
            scale = math.sqrt(max(1.0, group[0].size(-2) / group[0].size(-1)))
            torch._foreach_add_(group, list(ortho.unbind(0)), alpha=-lr * scale)

        if self.moes:
            mean_loads = [m._load_sum / m._token_count.clamp_min(1.0) for m in self.moes]
            deltas = [self.bias_lr * torch.sign(m.top_k / m.n_experts - ml) for m, ml in zip(self.moes, mean_loads)]
            torch._foreach_add_([m.expert_bias for m in self.moes], deltas)
            for m in self.moes:
                m.expert_bias.sub_(m.expert_bias.mean())
                m._load_sum.zero_()
                m._token_count.zero_()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.wqkv_params:
            p.grad = None
        for p in self.other_scion:
            p.grad = None

    def state_dict(self) -> dict:
        return {"adam": self.adam.state_dict(), "scion_bufs": [b.detach().cpu() for b in self.bufs]}

    def load_state_dict(self, sd: dict) -> None:
        self.adam.load_state_dict(sd["adam"])
        for b, s in zip(self.bufs, sd["scion_bufs"]):
            b.copy_(s.to(b.device))
