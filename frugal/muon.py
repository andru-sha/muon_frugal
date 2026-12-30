"""
FRUGAL with Muon as both the state-full and the state-free component.

For every 2D "projectable" weight W (attention / MLP Linear layers) with gradient G:

    every `update_gap` steps:  P <- top-r singular vectors of G (GaLore projector, proj_side='std'),
                               r = round(density * min(m, n)); momentum M is reset (reset_statistics=True)

    G_par  = P G                    (projected, low-dimensional, r x n or m x r)
    M      = beta * M + (1 - beta) * G_par           (momentum only in the subspace)
    M_eff  = Nesterov(M, G_par) if nesterov else M
    R      = G - P^T P G            (perpendicular part, no state)

    lmo = 'split':   U = P^T NS(M_eff) + NS(R)       (two Newton-Schulz calls, one per part)
    lmo = 'shared':  U = NS(P^T M_eff + R)           (one Newton-Schulz on the combined update)

    W <- W * (1 - lr * wd) - lr * scale(m, n) * U

Notes
  * P^T NS(M_eff) == NS(P^T M_eff) for a semi-orthogonal P, so in 'split' NS of the state-full part
    is computed in the low-dimensional space (cheaper), which is mathematically identical.
  * density == 1: no projector at all, momentum on the full G, no resets -> exactly Muon.
  * density == 0: no state at all, U = NS(G) -> Muon without momentum (both lmo coincide).
  * Non-projectable params (embeddings, lm_head, norms, biases) are updated with AdamW, as is
    standard for Muon. Their state is counted in `state_bytes()`.
"""

import math
from typing import Dict

import torch
from torch.optim import Optimizer

from .galore_projector import GaLoreProjector


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7, dtype=torch.bfloat16):
    """Quintic Newton-Schulz iteration from Keller Jordan's Muon. Returns approx. U V^T of G = U S V^T."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(dtype)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def muon_scale(shape, mode: str) -> float:
    m, n = shape[0], shape[1]
    if mode == "moonlight":      # match AdamW update RMS (Liu et al., 2025): 0.2 * sqrt(max(m, n))
        return 0.2 * math.sqrt(max(m, n))
    if mode == "keller":         # original Muon: sqrt(max(1, m / n))
        return math.sqrt(max(1.0, m / n))
    if mode == "none":
        return 1.0
    raise ValueError(f"Unknown scale mode {mode}")


class FrugalMuon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 3e-5,
        weight_decay: float = 0.0,
        # muon
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_dtype=torch.bfloat16,
        scale_mode: str = "moonlight",
        # frugal
        density: float = 0.25,
        update_gap: int = 200,
        reset_statistics: bool = True,
        lmo: str = "split",
        proj_side: str = "std",
        proj_type: str = "svd",
        inactive_lr_scale: float = 1.0,
        # adamw for non-matrix params
        adamw_lr: float = None,
        adamw_betas=(0.9, 0.999),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = None,
    ):
        assert 0.0 <= density <= 1.0
        assert lmo in ("split", "shared"), lmo
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
            ns_dtype=ns_dtype, scale_mode=scale_mode, density=density, update_gap=update_gap,
            reset_statistics=reset_statistics, lmo=lmo, proj_side=proj_side, proj_type=proj_type,
            inactive_lr_scale=inactive_lr_scale,
            adamw_lr_ratio=1.0 if adamw_lr is None else adamw_lr / lr,
            adamw_betas=adamw_betas, adamw_eps=adamw_eps,
            adamw_weight_decay=weight_decay if adamw_weight_decay is None else adamw_weight_decay,
            is_proj_params=False,
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["is_proj_params"]:
                for p in group["params"]:
                    assert p.ndim == 2, "projectable params must be 2D matrices"

    # ------------------------------------------------------------------ helpers
    def _rank(self, p, group):
        return round(min(p.shape) * group["density"])

    @torch.no_grad()
    def state_bytes(self) -> Dict[str, int]:
        """Bytes held by optimizer state: momentum / projectors (matrix params) and AdamW moments."""
        out = {"momentum": 0, "projector": 0, "adamw": 0}
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p, {})
                for k, v in st.items():
                    if k == "projector" and v is not None and v.ortho_matrix is not None:
                        mats = v.ortho_matrix if isinstance(v.ortho_matrix, list) else [v.ortho_matrix]
                        out["projector"] += sum(t.numel() * t.element_size() for t in mats)
                    elif torch.is_tensor(v) and v.numel() > 1:
                        key = "momentum" if k == "momentum_buffer" else "adamw"
                        out[key] += v.numel() * v.element_size()
        out["total"] = sum(out.values())
        return out

    # ------------------------------------------------------------------ matrix params
    @torch.no_grad()
    def _muon_frugal_update(self, p, grad, group):
        state = self.state[p]
        beta, nesterov = group["momentum"], group["nesterov"]
        ns = lambda X: zeropower_via_newtonschulz5(X, steps=group["ns_steps"], dtype=group["ns_dtype"])
        r = self._rank(p, group)
        full = min(p.shape)

        if "step" not in state:
            state["step"] = 0

        # ---- p = 0: Muon without momentum (state-free only)
        if r == 0:
            state["step"] += 1
            return ns(grad) * group["inactive_lr_scale"]

        # ---- p = 1: plain Muon (momentum on full gradient, no projector, no resets)
        if r == full:
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf = state["momentum_buffer"]
            buf.lerp_(grad, 1 - beta)
            m_eff = grad.lerp(buf, beta) if nesterov else buf
            state["step"] += 1
            return ns(m_eff)

        # ---- 0 < p < 1: FRUGAL
        if state["step"] % group["update_gap"] == 0:
            if "projector" not in state:
                state["projector"] = GaLoreProjector(group["density"], grad_shape=grad.shape,
                                                     proj_side=group["proj_side"], proj_type=group["proj_type"])
            state["projector"].update_proj(grad)
            if "momentum_buffer" not in state or group["reset_statistics"]:
                state["momentum_buffer"] = torch.zeros_like(state["projector"].project_down(grad))
        proj = state["projector"]
        buf = state["momentum_buffer"]
        state["step"] += 1

        g_par = proj.project_down(grad)                     # P G   (low-dim)
        buf.lerp_(g_par, 1 - beta)                          # momentum only on the parallel part
        m_eff = g_par.lerp(buf, beta) if nesterov else buf
        g_perp = grad - proj.project_up(g_par)              # G - P^T P G

        if group["lmo"] == "split":
            update = proj.project_up(ns(m_eff))             # == NS(P^T M_eff)
            update.add_(ns(g_perp), alpha=group["inactive_lr_scale"])
        else:  # shared
            combined = proj.project_up(m_eff)
            combined.add_(g_perp, alpha=group["inactive_lr_scale"])
            update = ns(combined)
        return update

    # ------------------------------------------------------------------ adamw params
    @torch.no_grad()
    def _adamw_update(self, p, grad, group):
        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        state["step"] += 1
        b1, b2 = group["adamw_betas"]
        state["exp_avg"].lerp_(grad, 1 - b1)
        state["exp_avg_sq"].mul_(b2).addcmul_(grad, grad, value=1 - b2)
        bc1 = 1 - b1 ** state["step"]
        bc2 = 1 - b2 ** state["step"]
        denom = (state["exp_avg_sq"] / bc2).sqrt_().add_(group["adamw_eps"])
        return state["exp_avg"] / bc1 / denom

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if group["is_proj_params"]:
                    update = self._muon_frugal_update(p, grad, group)
                    p.mul_(1 - lr * group["weight_decay"])
                    p.add_(update.to(p.dtype), alpha=-lr * muon_scale(p.shape, group["scale_mode"]))
                else:
                    alr = lr * group["adamw_lr_ratio"]
                    update = self._adamw_update(p, grad, group)
                    p.mul_(1 - alr * group["adamw_weight_decay"])
                    p.add_(update.to(p.dtype), alpha=-alr)
        return loss


def Muon(params, **kwargs):
    """Plain Muon (+AdamW for non-matrix params) == FrugalMuon with density=1."""
    kwargs["density"] = 1.0
    return FrugalMuon(params, **kwargs)
