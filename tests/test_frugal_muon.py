"""Sanity checks for FrugalMuon. Run: python -m pytest tests/test_frugal_muon.py -q (CPU is enough)."""
import math
import torch
import pytest

from frugal.muon import FrugalMuon, zeropower_via_newtonschulz5 as NS, muon_scale

F32 = dict(ns_dtype=torch.float32, weight_decay=0.0)


def make_params(seed=0, shapes=((64, 32), (24, 80))):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(*s, generator=g)) for s in shapes]


def grads_seq(shapes, T, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [[torch.randn(*s, generator=g) for s in shapes] for _ in range(T)]


def run_opt(opt_kwargs, T=7, shapes=((64, 32), (24, 80))):
    ps = make_params(shapes=shapes)
    opt = FrugalMuon([{"params": ps, "is_proj_params": True}], **opt_kwargs)
    for gs in grads_seq(shapes, T):
        for p, g in zip(ps, gs):
            p.grad = g.clone()
        opt.step()
    return [p.detach().clone() for p in ps], opt


def reference_muon(T, lr, beta, momentum=True, shapes=((64, 32), (24, 80)), scale="moonlight"):
    """Independent Muon reference (Keller Jordan's form, nesterov)."""
    ps = [p.detach().clone() for p in make_params(shapes=shapes)]
    bufs = [torch.zeros_like(p) for p in ps]
    for gs in grads_seq(shapes, T):
        for i, (p, g) in enumerate(zip(ps, gs)):
            if momentum:
                bufs[i] = beta * bufs[i] + (1 - beta) * g
                u = (1 - beta) * g + beta * bufs[i]
            else:
                u = g
            p -= lr * muon_scale(p.shape, scale) * NS(u, dtype=torch.float32)
    return ps


@pytest.mark.parametrize("lmo", ["split", "shared"])
def test_density_one_is_muon(lmo):
    out, _ = run_opt(dict(lr=1e-2, density=1.0, lmo=lmo, **F32))
    ref = reference_muon(7, 1e-2, 0.95)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("lmo", ["split", "shared"])
def test_density_zero_is_muon_without_momentum(lmo):
    out, opt = run_opt(dict(lr=1e-2, density=0.0, lmo=lmo, **F32))
    ref = reference_muon(7, 1e-2, 0.95, momentum=False)
    for a, b in zip(out, ref):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    assert opt.state_bytes()["total"] == 0


def test_split_differs_from_shared():
    a, _ = run_opt(dict(lr=1e-2, density=0.25, lmo="split", **F32))
    b, _ = run_opt(dict(lr=1e-2, density=0.25, lmo="shared", **F32))
    assert all((x - y).abs().max() > 1e-4 for x, y in zip(a, b))


@pytest.mark.parametrize("lmo", ["split", "shared"])
def test_matches_explicit_formula(lmo):
    """Re-implement the algorithm with explicit full-size projector matrices (incl. a subspace update)."""
    shapes, T, gap, lr, beta, dens = ((64, 32), (24, 80)), 9, 4, 1e-2, 0.95, 0.25
    out, _ = run_opt(dict(lr=lr, density=dens, lmo=lmo, update_gap=gap, **F32), T=T, shapes=shapes)

    ps = [p.detach().clone() for p in make_params(shapes=shapes)]
    Ms, Ps = [None] * len(ps), [None] * len(ps)
    for t, gs in enumerate(grads_seq(shapes, T)):
        for i, (p, G) in enumerate(zip(ps, gs)):
            m, n = G.shape
            if t % gap == 0:  # new subspace from SVD of the current gradient, reset momentum
                U_, _, Vh = torch.linalg.svd(G, full_matrices=False)
                if m >= n:   # right projector: Pi = V_r V_r^T
                    Vr = Vh[: round(n * dens)].T
                    Ps[i] = Vr @ Vr.T
                else:        # left projector: Pi = U_r U_r^T
                    Ur = U_[:, : round(m * dens)]
                    Ps[i] = Ur @ Ur.T
                Ms[i] = torch.zeros_like(G)
            Pi = Ps[i]
            par = G @ Pi if m >= n else Pi @ G           # P^T P G  (full-size)
            perp = G - par
            Ms[i] = beta * Ms[i] + (1 - beta) * par
            Meff = (1 - beta) * par + beta * Ms[i]
            if lmo == "split":
                U = NS(Meff, dtype=torch.float32) + NS(perp, dtype=torch.float32)
            else:
                U = NS(Meff + perp, dtype=torch.float32)
            p -= lr * muon_scale(p.shape, "moonlight") * U
    for a, b in zip(out, ps):
        torch.testing.assert_close(a, b, rtol=0, atol=2e-5)


def test_state_size_scales_with_density():
    shapes = ((256, 128),)
    sizes = {}
    for d in (0.0, 0.25, 0.5, 1.0):
        _, opt = run_opt(dict(lr=1e-3, density=d, **F32), T=2, shapes=shapes)
        sizes[d] = opt.state_bytes()["momentum"]
    assert sizes[0.0] == 0
    assert sizes[0.25] == 256 * 32 * 4 and sizes[0.5] == 256 * 64 * 4 and sizes[1.0] == 256 * 128 * 4


def test_momentum_reset_every_gap():
    ps = make_params(shapes=((64, 32),))
    opt = FrugalMuon([{"params": ps, "is_proj_params": True}], lr=1e-3, density=0.25, update_gap=3, **F32)
    seq = grads_seq(((64, 32),), 7)
    for t, gs in enumerate(seq):
        ps[0].grad = gs[0]
        opt.step()
        st = opt.state[ps[0]]
        expected_first = 0.05 * st["projector"].project_down(gs[0])
        if t % 3 == 0:  # reset step: momentum == (1 - beta) * P G exactly
            torch.testing.assert_close(st["momentum_buffer"], expected_first)
        else:
            assert (st["momentum_buffer"] - expected_first).abs().max() > 1e-4


def test_tiny_qwen_loss_decreases():
    transformers = pytest.importorskip("transformers")
    from frugal import prepare_proj_params
    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    for lmo in ("split", "shared"):
        torch.manual_seed(0)
        model = transformers.Qwen2ForCausalLM(cfg)
        groups = prepare_proj_params(model)
        opt = FrugalMuon(groups, lr=2e-3, density=0.25, update_gap=10, lmo=lmo, adamw_lr=2e-3)
        x = torch.randint(0, 128, (8, 32), generator=torch.Generator().manual_seed(0))
        losses = []
        for _ in range(30):
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(loss.item())
        assert losses[-1] < losses[0] - 0.5, (lmo, losses[0], losses[-1])
