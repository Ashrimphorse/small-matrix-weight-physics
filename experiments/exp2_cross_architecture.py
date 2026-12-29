"""Experiment 2: Cross-Architecture Validation Across 4 Modern Families (X1-X4).

All sub-experiments run at d=32, N >= 10 seeds per cell, batched PyTorch CUDA:
  2A (X1): Smooth GELU & SiLU + Biased ReLU MLPs (32->32->32->1)
  2B (X2): Deep 4-Layer & 5-Layer MLPs (d=32, ReLU & GELU)
  2C (X3): 4-Block Pre-RMSNorm Residual MLP (SmallResMLP, d=32, ReLU)
  2D (X4): Tiny 2-Layer Self-Attention Transformer (SmallTransformer, d=32, H=2, d_h=16)
           on Task T1 (Z_17 2-token Walsh-Hadamard) and Task T2 (4-token continuous parity)

Outputs: results/exp2_cross_arch.json
"""

from __future__ import annotations

import copy
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = os.path.join(common.RESULTS_DIR, "exp2_cross_arch.json")


# ---------------------------------------------------------------------------
# Fast Batched CUDA Modules for ResMLP & Transformer
# ---------------------------------------------------------------------------

def _rmsnorm_b(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def train_batched_resmlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    d_in: int,
    d_model: int,
    d_hidden: int,
    d_out: int,
    n_blocks: int = 4,
    activation: str = "relu",
    steps: int = 4000,
    lr: float = 4e-3,
    wd: float = 2e-2,
    batch_size: int = 512,
    seed: int = 0,
) -> Dict[str, Any]:
    """Train B independent Pre-RMSNorm SmallResMLPs in parallel on CUDA."""
    b_sz, n_tr, _ = x_tr.shape
    yt = y_tr.unsqueeze(-1) if y_tr.ndim == 2 else y_tr
    torch.manual_seed(seed)
    w_in = (torch.randn(b_sz, d_model, d_in, device=DEVICE) * math.sqrt(1.0 / d_in)).requires_grad_(True)
    w1s = [(torch.randn(b_sz, d_hidden, d_model, device=DEVICE) * math.sqrt(2.0 / d_model)).requires_grad_(True) for _ in range(n_blocks)]
    w2s = [(torch.randn(b_sz, d_model, d_hidden, device=DEVICE) * math.sqrt(1.0 / (d_hidden * n_blocks))).requires_grad_(True) for _ in range(n_blocks)]
    w_out = (torch.randn(b_sz, d_out, d_model, device=DEVICE) * math.sqrt(1.0 / d_model)).requires_grad_(True)
    params = [w_in, w_out] + w1s + w2s
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    use_mb = batch_size < n_tr
    for _ in range(steps):
        if use_mb:
            idx = torch.randint(0, n_tr, (batch_size,), device=DEVICE)
            xb, yb = x_tr[:, idx], yt[:, idx]
        else:
            xb, yb = x_tr, yt
        h = torch.bmm(xb, w_in.transpose(1, 2))
        for l_idx in range(n_blocks):
            hn = _rmsnorm_b(h)
            u = common.apply_activation(torch.bmm(hn, w1s[l_idx].transpose(1, 2)), activation)
            h = h + torch.bmm(u, w2s[l_idx].transpose(1, 2))
        out = torch.bmm(_rmsnorm_b(h), w_out.transpose(1, 2))
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return {
        "W_in": w_in.detach(), "W1": [w.detach() for w in w1s], "W2": [w.detach() for w in w2s],
        "W_out": w_out.detach(), "d_in": d_in, "d_model": d_model, "d_hidden": d_hidden,
        "d_out": d_out, "n_blocks": n_blocks, "activation": activation,
    }


def batched_resmlp_to_module(pack: Dict[str, Any], idx: int, eps: float = 1e-8, dtype: torch.dtype = torch.float32) -> smr.SmallResMLP:
    m = smr.SmallResMLP(
        d_in=pack["d_in"], d_model=pack["d_model"], d_out=pack["d_out"],
        n_blocks=pack["n_blocks"], d_hidden=pack["d_hidden"],
        activation=pack["activation"], bias=False, eps=eps, norm_affine=False, use_final_norm=True,
    ).to(device=DEVICE, dtype=dtype)
    data = {
        "W_in": pack["W_in"][idx].cpu().to(torch.float64).numpy(),
        "W_out": pack["W_out"][idx].cpu().to(torch.float64).numpy(),
        "blocks": [
            {"W1": pack["W1"][l][idx].cpu().to(torch.float64).numpy(),
             "W2": pack["W2"][l][idx].cpu().to(torch.float64).numpy()}
            for l in range(pack["n_blocks"])
        ],
    }
    m.load_weight_blocks(data)
    return m


def eval_resmlp_acc(model: smr.SmallResMLP, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        out = model(x.to(dtype=next(model.parameters()).dtype, device=next(model.parameters()).device))
        yt = y.unsqueeze(-1) if y.ndim == 1 else y
        return float(((out > 0.0).float() == yt.to(out.device)).float().mean().item())


def train_batched_transformer(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    d_out: int,
    seq_len: int,
    vocab_size: Optional[int] = None,
    d_in_cont: Optional[int] = None,
    steps: int = 5000,
    lr: float = 4e-3,
    wd: float = 0.2,
    batch_size: int = 512,
    seed: int = 0,
    eps: float = 1e-8,
) -> Dict[str, Any]:
    """Train B independent Pre-RMSNorm SmallTransformers (discrete or continuous) in parallel."""
    b_sz, n_tr = x_tr.shape[0], x_tr.shape[1]
    d_h = d_model // n_heads
    yt = y_tr.unsqueeze(-1) if y_tr.ndim == 2 else y_tr
    is_discrete = vocab_size is not None
    torch.manual_seed(seed)
    params: List[torch.Tensor] = []
    if is_discrete:
        tok_e = (torch.randn(b_sz, vocab_size, d_model, device=DEVICE) * 0.5).requires_grad_(True)
        w_in = None
        params.append(tok_e)
    else:
        assert d_in_cont is not None
        tok_e = None
        w_in = (torch.randn(b_sz, d_model, d_in_cont, device=DEVICE) * math.sqrt(1.0 / d_in_cont)).requires_grad_(True)
        params.append(w_in)
    pos_e = (torch.randn(b_sz, seq_len, d_model, device=DEVICE) * 0.2).requires_grad_(True)
    params.append(pos_e)

    wq, wk, wv, wo, wf1, wf2 = [], [], [], [], [], []
    for _ in range(n_layers):
        s_a = math.sqrt(1.0 / d_model)
        s_o = math.sqrt(1.0 / (d_model * n_layers))
        q = (torch.randn(b_sz, d_model, d_model, device=DEVICE) * s_a).requires_grad_(True)
        k = (torch.randn(b_sz, d_model, d_model, device=DEVICE) * s_a).requires_grad_(True)
        v = (torch.randn(b_sz, d_model, d_model, device=DEVICE) * s_a).requires_grad_(True)
        o = (torch.randn(b_sz, d_model, d_model, device=DEVICE) * s_o).requires_grad_(True)
        f1 = (torch.randn(b_sz, d_ff, d_model, device=DEVICE) * math.sqrt(2.0 / d_model)).requires_grad_(True)
        f2 = (torch.randn(b_sz, d_model, d_ff, device=DEVICE) * math.sqrt(1.0 / (d_ff * n_layers))).requires_grad_(True)
        wq.append(q); wk.append(k); wv.append(v); wo.append(o); wf1.append(f1); wf2.append(f2)
        params.extend([q, k, v, o, f1, f2])
    w_head = (torch.randn(b_sz, d_out, d_model, device=DEVICE) * math.sqrt(1.0 / d_model)).requires_grad_(True)
    params.append(w_head)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    use_mb = batch_size < n_tr
    b_idx = torch.arange(b_sz, device=DEVICE).unsqueeze(1).unsqueeze(2)
    for _ in range(steps):
        if use_mb:
            idx = torch.randint(0, n_tr, (batch_size,), device=DEVICE)
            xb, yb = x_tr[:, idx], yt[:, idx]
        else:
            xb, yb = x_tr, yt
        if is_discrete:
            # xb: (B, N, T) long
            h = tok_e[b_idx.expand(-1, xb.shape[1], xb.shape[2]), xb] + pos_e.unsqueeze(1)
        else:
            h = torch.einsum("bnti,bmi->bntm", xb, w_in) + pos_e.unsqueeze(1)
        n_s = xb.shape[1]
        for l_idx in range(n_layers):
            hn = _rmsnorm_b(h, eps)
            q = torch.einsum("bntm,bkm->bntk", hn, wq[l_idx]).view(b_sz, n_s, seq_len, n_heads, d_h).permute(0, 1, 3, 2, 4)
            k = torch.einsum("bntm,bkm->bntk", hn, wk[l_idx]).view(b_sz, n_s, seq_len, n_heads, d_h).permute(0, 1, 3, 2, 4)
            v = torch.einsum("bntm,bkm->bntk", hn, wv[l_idx]).view(b_sz, n_s, seq_len, n_heads, d_h).permute(0, 1, 3, 2, 4)
            sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
            at = F.softmax(sc, dim=-1)
            ctx = torch.matmul(at, v).permute(0, 1, 3, 2, 4).contiguous().view(b_sz, n_s, seq_len, d_model)
            h = h + torch.einsum("bntk,bmk->bntm", ctx, wo[l_idx])
            hf = _rmsnorm_b(h, eps)
            u = F.relu(torch.einsum("bntm,bfm->bntf", hf, wf1[l_idx]))
            h = h + torch.einsum("bntf,bmf->bntm", u, wf2[l_idx])
        hp = _rmsnorm_b(h, eps).mean(dim=2)
        out = torch.bmm(hp, w_head.transpose(1, 2))
        loss = F.binary_cross_entropy_with_logits(out, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    return {
        "is_discrete": is_discrete, "vocab_size": vocab_size, "d_in_cont": d_in_cont,
        "d_model": d_model, "n_heads": n_heads, "n_layers": n_layers, "d_ff": d_ff,
        "d_out": d_out, "seq_len": seq_len,
        "token_embed": None if tok_e is None else tok_e.detach(),
        "W_in": None if w_in is None else w_in.detach(),
        "pos_embed": pos_e.detach(),
        "W_Q": [w.detach() for w in wq], "W_K": [w.detach() for w in wk],
        "W_V": [w.detach() for w in wv], "W_O": [w.detach() for w in wo],
        "W_ff1": [w.detach() for w in wf1], "W_ff2": [w.detach() for w in wf2],
        "W_head": w_head.detach(),
    }


def batched_transformer_to_module(
    pack: Dict[str, Any], idx: int, eps: float = 1e-8, dtype: torch.dtype = torch.float32
) -> Tuple[smr.SmallTransformer, Optional[np.ndarray]]:
    v_sz = int(pack["vocab_size"]) if pack["is_discrete"] else int(pack["d_in_cont"])
    m = smr.SmallTransformer(
        vocab_size=v_sz, d_model=pack["d_model"], n_heads=pack["n_heads"],
        n_layers=pack["n_layers"], d_ff=pack["d_ff"], d_out=pack["d_out"],
        max_seq_len=pack["seq_len"], activation="relu", bias=False,
        eps=eps, norm_affine=False, causal=False, pool="mean",
        use_pos_embed=True, use_final_norm=True,
    ).to(device=DEVICE, dtype=dtype)
    w_in_np = None
    if pack["is_discrete"]:
        tok_np = pack["token_embed"][idx].cpu().to(torch.float64).numpy()
    else:
        w_in_np = pack["W_in"][idx].cpu().to(torch.float64).numpy()
        tok_np = w_in_np.T.copy()  # (d_in, d_model) stored cleanly for overlap API
    data = {
        "token_embed": tok_np,
        "pos_embed": pack["pos_embed"][idx].cpu().to(torch.float64).numpy(),
        "W_head": pack["W_head"][idx].cpu().to(torch.float64).numpy(),
        "blocks": [
            {
                "W_Q": pack["W_Q"][l][idx].cpu().to(torch.float64).numpy(),
                "W_K": pack["W_K"][l][idx].cpu().to(torch.float64).numpy(),
                "W_V": pack["W_V"][l][idx].cpu().to(torch.float64).numpy(),
                "W_O": pack["W_O"][l][idx].cpu().to(torch.float64).numpy(),
                "W_ff1": pack["W_ff1"][l][idx].cpu().to(torch.float64).numpy(),
                "W_ff2": pack["W_ff2"][l][idx].cpu().to(torch.float64).numpy(),
            }
            for l in range(pack["n_layers"])
        ],
    }
    m.load_weight_blocks(data)
    return m, w_in_np


def eval_transformer_acc(
    model: smr.SmallTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    w_in_np: Optional[np.ndarray] = None,
) -> float:
    model.eval()
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    with torch.no_grad():
        if w_in_np is None:
            out = model(x.to(dev))
        else:
            wi = torch.tensor(w_in_np, device=dev, dtype=dt)
            emb = torch.matmul(x.to(dev, dtype=dt), wi.T)
            out = model.forward_embeddings(emb, add_pos_embed=True)
        yt = y.unsqueeze(-1) if y.ndim == 1 else y
        return float(((out > 0.0).float() == yt.to(dev)).float().mean().item())


def _raw_attn_htsr_diff(d_a: Dict[str, Any], d_b: Dict[str, Any]) -> float:
    diffs = []
    for ba, bb in zip(d_a["blocks"], d_b["blocks"]):
        for key in ("W_Q", "W_K", "W_V", "W_O"):
            for h in range(d_a["n_heads"]):
                ha = smr.compute_matrix_htsr_baselines(ba[key][h])["alpha_hill"]
                hb = smr.compute_matrix_htsr_baselines(bb[key][h])["alpha_hill"]
                if ha is not None and hb is not None:
                    diffs.append(abs(ha - hb))
    return float(max(diffs)) if diffs else 0.0


def _train_mlp_family_a_transfer(
    init_trunk: Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]],
    x_few: torch.Tensor,
    y_few: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    activation: str,
    bias: bool,
    readout_seed: int,
    steps: int = 400,
    lr: float = 5e-3,
    wd: float = 2e-2,
) -> float:
    ws_np, bs_np = init_trunk
    d = ws_np[0].shape[0]
    w1 = torch.tensor(ws_np[0], dtype=torch.float32, device=DEVICE, requires_grad=True)
    w2 = torch.tensor(ws_np[1], dtype=torch.float32, device=DEVICE, requires_grad=True)
    torch.manual_seed(readout_seed)
    w3 = (torch.randn(1, d, device=DEVICE) * math.sqrt(1.0 / d)).requires_grad_(True)
    with torch.no_grad():
        w3.mul_(math.sqrt(2.0) / torch.linalg.norm(w3, ord="fro").clamp_min(1e-12))
    params = [w1, w2, w3]
    if bias:
        b1 = torch.tensor(bs_np[0], dtype=torch.float32, device=DEVICE, requires_grad=True)
        b2 = torch.tensor(bs_np[1], dtype=torch.float32, device=DEVICE, requires_grad=True)
        b3 = torch.zeros(1, device=DEVICE, requires_grad=True)
        params.extend([b1, b2, b3])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for _ in range(steps):
        h1 = common.apply_activation(x_few @ w1.T + (b1 if bias else 0.0), activation)
        h2 = common.apply_activation(h1 @ w2.T + (b2 if bias else 0.0), activation)
        out = (h2 @ w3.T + (b3 if bias else 0.0)).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, y_few)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        h1 = common.apply_activation(x_te @ w1.T + (b1 if bias else 0.0), activation)
        h2 = common.apply_activation(h1 @ w2.T + (b2 if bias else 0.0), activation)
        out = (h2 @ w3.T + (b3 if bias else 0.0)).squeeze(-1)
        return float(((out > 0.0).float() == y_te).float().mean().item())


# ---------------------------------------------------------------------------
# Sub-Experiment 2A: Smooth GELU, SiLU & Biased ReLU (Criterion X1)
# ---------------------------------------------------------------------------

def run_exp2a() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 2A / X1] Smooth GELU, SiLU & Biased ReLU (d=32, N=10)...")
    d = 32
    n_seeds = 10
    variants = [
        ("gelu", "gelu", False),
        ("silu", "silu", False),
        ("relu_biased", "relu", True),
    ]
    res: Dict[str, Any] = {}

    for vname, act, use_bias in variants:
        torch.manual_seed(51000 + len(vname))
        x_tr = torch.randn(n_seeds, 32000, d, device=DEVICE)
        x_te = torch.randn(n_seeds, 4000, d, device=DEVICE)
        w_star = F.normalize(torch.randn(n_seeds, d, 1, device=DEVICE), dim=1)
        y_lin_tr = (torch.bmm(x_tr, w_star).squeeze(-1) > 0.0).float()
        y_lin_te = (torch.bmm(x_te, w_star).squeeze(-1) > 0.0).float()
        y_q_tr = ((x_tr[:, :, 0::2] * x_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
        y_q_te = ((x_te[:, :, 0::2] * x_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()

        ws_lin, bs_lin = common.train_batched_mlp(x_tr, y_lin_tr, [d, d, d, 1], activation=act, bias=use_bias, steps=3000, lr=8e-3, wd=2e-2, seed=51100, device=DEVICE)
        ws_q, bs_q = common.train_batched_mlp(x_tr, y_q_tr, [d, d, d, 1], activation=act, bias=use_bias, steps=4500, lr=5e-3, wd=2e-2, seed=51200, device=DEVICE)
        lin_acc, _ = common.eval_batched_mlp_acc(ws_lin, bs_lin, x_te, y_lin_te, activation=act)
        q_acc, _ = common.eval_batched_mlp_acc(ws_q, bs_q, x_te, y_q_te, activation=act)

        # Matched-WD random-label memorizers (2 sets for C_core_L1)
        torch.manual_seed(51300)
        xm_tr = torch.randn(2 * n_seeds, 800, d, device=DEVICE)
        ym_tr = torch.randint(0, 2, (2 * n_seeds, 800), device=DEVICE).float()
        ws_mem, bs_mem = common.train_batched_mlp(xm_tr, ym_tr, [d, d, d, 1], activation=act, bias=use_bias, steps=4500, lr=5e-3, wd=2e-2, batch_size=800, seed=51400, device=DEVICE)

        lin_dgs = []
        p4_recs = {m: [] for m in ("intact", "gauge", "Pi_1", "Pi_2", "Q_1")}
        g_diffs = []
        d_scale_breaks = []
        mem_dgs = []

        for s in range(n_seeds):
            wl, bl = common.mlp_tensors_to_np(ws_lin, bs_lin, s)
            lin_dgs.append(smr.diagnose_mlp(wl, biases=bl, activation=act, n_probes=4096, n_rot=24, seed=51500 + s, device=DEVICE))

            wm, bm = common.mlp_tensors_to_np(ws_mem, bs_mem, s)
            mem_dgs.append(smr.diagnose_mlp(wm, biases=bm, activation=act, n_probes=4096, n_rot=24, seed=51600 + s, device=DEVICE))

            wb, bb = common.mlp_tensors_to_np(ws_q, bs_q, s)
            xev = x_te[s].cpu().to(torch.float64).numpy()
            yev = y_q_te[s].cpu().to(torch.float64).numpy()
            if use_bias:
                wg, bg, _ = smr.apply_full_gauge_transform(wb, biases=bb, seed=51700 + s, scale_log10_range=6.0, gamma_log10_range=2.0)
            else:
                # Exact G_perm only for smooth non-homogeneous activations (Thm 3b)
                ones = [np.ones(d), np.ones(d)]
                wg, bg, _ = smr.apply_full_gauge_transform(wb, biases=None, scales=ones, layer_gammas=[1.0, 1.0, 1.0], seed=51700 + s)
                # Verify D_l BREAKS smooth activation accuracy & M4
                wd_bad, _, _ = smr.apply_full_gauge_transform(wb, biases=None, layer_gammas=[1.0, 1.0, 1.0], seed=51750 + s, scale_log10_range=2.0)
                dg_bad = smr.diagnose_mlp(wd_bad, activation=act, n_probes=2048, n_rot=0, seed=51800 + s, probe_seed=77711, device=DEVICE)
                acc_bad = common.eval_single_mlp_np_acc(wd_bad, None, xev, yev, activation=act)
                d_scale_breaks.append({"acc_diff": abs(float(q_acc[s]) - acc_bad), "fnl_diff": None})

            wp1, bp1, _ = smr.apply_one_sided_permutation(wb, layer_idx=1, biases=bb, seed=51810 + s)
            wp2, bp2, _ = smr.apply_one_sided_permutation(wb, layer_idx=2, biases=bb, seed=51820 + s)
            wq1, bq1, _ = smr.apply_paired_orthogonal_rotation(wb, layer_idx=1, biases=bb, seed=51830 + s)

            for m, (w_m, b_m) in (("intact", (wb, bb)), ("gauge", (wg, bg)), ("Pi_1", (wp1, bp1)), ("Pi_2", (wp2, bp2)), ("Q_1", (wq1, bq1))):
                dg = smr.diagnose_mlp(w_m, biases=b_m, activation=act, n_probes=4096, n_rot=24, seed=51900 + s, probe_seed=77711, device=DEVICE)
                p4_recs[m].append({"test_acc": common.eval_single_mlp_np_acc(w_m, b_m, xev, yev, activation=act), **dg})

            di, dgf = p4_recs["intact"][-1], p4_recs["gauge"][-1]
            g_diffs.append(max(
                abs(di["test_acc"] - dgf["test_acc"]),
                abs(di["m1_kappa2_mean"] - dgf["m1_kappa2_mean"]),
                abs(di["m3_Z_align_min"] - dgf["m3_Z_align_min"]),
                abs(di["m4_F_NL"] - dgf["m4_F_NL"]),
                abs(di["m4_E_bend"] - dgf["m4_E_bend"]),
                abs(di["m4_r_bend"] - dgf["m4_r_bend"]),
            ))
            if not use_bias:
                d_scale_breaks[-1]["fnl_diff"] = abs(di["m4_F_NL"] - dg_bad["m4_F_NL"])

        rb_lin = float(np.mean([r["m4_r_bend"] for r in lin_dgs]))
        rb_q = float(np.mean([r["m4_r_bend"] for r in p4_recs["intact"]]))
        rb_mult = rb_q / max(rb_lin, 1e-12)
        rb_p = common.mwu_test([r["m4_r_bend"] for r in p4_recs["intact"]], [r["m4_r_bend"] for r in lin_dgs])["mwu_p"]

        aurocs = {}
        for m in ("Pi_1", "Pi_2", "Q_1"):
            aurocs[f"intact_vs_{m}"] = {
                f: common.exact_auroc_and_p([r.get(f) for r in p4_recs["intact"]], [r.get(f) for r in p4_recs[m]])
                for f in ("m3_Z_align_min", "m4_Z_rot_joint_max", "m4_F_NL", "m4_r_bend_ratio", "S_struct", "htsr_alpha_hill_mean")
            }
        mem_aurocs = {
            f: common.auroc_stats(
                [r.get(f) for r in p4_recs["intact"]],
                [r.get(f) for r in mem_dgs],
                expected_direction=-1 if f == "canon_scale_product" else 1,
            )
            for f in ("m3_Z_align_min", "canon_scale_product", "S_struct", "m4_F_NL")
        }

        # Law 5 PurifyCore transfer on Family A (M=2 -> B3, B3_perp)
        tn = common.kaiming_target_norms([d, d, d, 1])[:2]
        arm_b3 = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        arm_bp = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")}
        for s in range(n_seeds):
            dat = common.make_family_a_seed(d, seed=52000 + 100 * len(vname) + s, n_inst=8000, n_few=280, n_te=3000)
            xi = torch.tensor(dat["X_inst"], device=DEVICE).unsqueeze(0)
            yi = torch.tensor(dat["Y_src_inst"], device=DEVICE).unsqueeze(0)
            ws_pc, bs_pc = common.train_batched_mlp(xi, yi, [d, d, d, 2], activation=act, bias=use_bias, steps=4500, lr=5e-3, wd=2e-2, batch_size=512, seed=52100 + s, device=DEVICE)
            wpc, bpc = common.mlp_tensors_to_np(ws_pc, bs_pc, 0)
            wm_np, bm_np = common.mlp_tensors_to_np(ws_mem, bs_mem, s)

            rg = np.random.default_rng(52200 + s)
            t_scr = (common.match_layer_norms_np([rg.standard_normal((d, d)) * math.sqrt(2.0 / d), rg.standard_normal((d, d)) * math.sqrt(2.0 / d)], tn),
                     ([np.zeros(d), np.zeros(d)] if use_bias else None))
            t_mem = (common.match_layer_norms_np(wm_np[:2], tn), (bm_np[:2] if use_bias else None))
            t_pc = (common.match_layer_norms_np(wpc[:2], tn), (bpc[:2] if use_bias else None))
            t_l1 = (common.match_layer_norms_np([wpc[0].copy(), rg.standard_normal((d, d)) * math.sqrt(2.0 / d)], tn),
                    ([bpc[0].copy(), np.zeros(d)] if use_bias else None))

            xf = torch.tensor(dat["X_few"], device=DEVICE)
            b3f = torch.tensor(dat["B3_few"], device=DEVICE)
            bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
            xt = torch.tensor(dat["X_te"], device=DEVICE)
            b3t = torch.tensor(dat["B3_te"], device=DEVICE)
            bpt = torch.tensor(dat["B3p_te"], device=DEVICE)
            rs = 52300 + s
            for a_n, trk in (("Scratch", t_scr), ("Memorizer", t_mem), ("PurifyCore", t_pc), ("Layer1_Only", t_l1)):
                arm_b3[a_n].append(_train_mlp_family_a_transfer(trk, xf, b3f, xt, b3t, act, use_bias, rs))
                arm_bp[a_n].append(_train_mlp_family_a_transfer(trk, xf, bpf, xt, bpt, act, use_bias, rs))

        pc_vs_scr = common.paired_test(arm_b3["PurifyCore"], arm_b3["Scratch"])
        pc_vs_mem = common.paired_test(arm_b3["PurifyCore"], arm_b3["Memorizer"])
        pc_dspec = float(np.mean(np.array(arm_b3["PurifyCore"]) - np.array(arm_bp["PurifyCore"])))
        res[vname] = {
            "activation": act, "bias": use_bias,
            "p2_linear_acc": common.summarize_array(lin_acc.tolist()),
            "p2_quad_acc": common.summarize_array(q_acc.tolist()),
            "p2_rbend_lin": rb_lin, "p2_rbend_quad": rb_q, "p2_rbend_mult": rb_mult, "p2_rbend_mwu_p": rb_p,
            "gauge_group": "G_full" if use_bias else "G_perm",
            "gauge_max_diff": float(max(g_diffs)),
            "D_scale_breaks_smooth": (
                {"max_acc_diff": float(max(x["acc_diff"] for x in d_scale_breaks)),
                 "max_fnl_diff": float(max(x["fnl_diff"] for x in d_scale_breaks))}
                if not use_bias else None
            ),
            "p4_aurocs": aurocs,
            "p5b_mem_aurocs": mem_aurocs,
            "transfer_family_a": {
                a_n: {
                    "B3_acc": common.summarize_array(arm_b3[a_n]),
                    "B3_perp_acc": common.summarize_array(arm_bp[a_n]),
                    "delta_spec": float(np.mean(np.array(arm_b3[a_n]) - np.array(arm_bp[a_n]))),
                }
                for a_n in ("Scratch", "Memorizer", "PurifyCore", "Layer1_Only")
            },
            "pc_vs_scratch": pc_vs_scr,
            "pc_vs_mem": pc_vs_mem,
            "pc_delta_spec": pc_dspec,
        }
        print(
            f"  [{vname:11s}] P2 rb={rb_mult:.1f}x (p={rb_p:.1e}) | g_diff={max(g_diffs):.1e} | "
            f"Pi1={aurocs['intact_vs_Pi_1']['m3_Z_align_min']['auroc']:.3f} "
            f"Pi2={aurocs['intact_vs_Pi_2']['S_struct']['auroc']:.3f} "
            f"Q1={aurocs['intact_vs_Q_1']['m4_Z_rot_joint_max']['auroc']:.3f} | "
            f"mem |Za|={mem_aurocs['m3_Z_align_min']['auroc_signed']:.3f} | "
            f"PC-Scr={pc_vs_scr['diff_mean']:+.3f} (p={pc_vs_scr['wilcoxon_p']:.1e}) dspec={pc_dspec:+.3f}"
        )

    # Evaluate Criterion X1
    x1_pass = True
    x1_kill = False
    for vn, vv in res.items():
        if vv["p2_rbend_mult"] < 5.0 or vv["p2_rbend_mwu_p"] >= 0.001:
            x1_pass = False
        if vv["gauge_max_diff"] >= 1e-12:
            x1_pass = False
        if vv["gauge_max_diff"] > 1e-8:
            x1_kill = True
        for m in ("Pi_1", "Pi_2", "Q_1"):
            best_a = max(vv["p4_aurocs"][f"intact_vs_{m}"][f]["auroc"] for f in ("m3_Z_align_min", "m4_Z_rot_joint_max", "S_struct"))
            if best_a < 0.90:
                x1_pass = False
            if best_a < 0.80:
                x1_kill = True
        if vv["pc_vs_scratch"]["diff_mean"] < 0.08 or vv["pc_vs_scratch"]["wilcoxon_p"] >= 0.01 or vv["pc_delta_spec"] < 0.10:
            x1_pass = False
        if vv["pc_vs_scratch"]["diff_mean"] < 0.04:
            x1_kill = True

    verdict = "REFUTED" if x1_kill else ("CORROBORATED" if x1_pass else "PARTIAL")
    print(f"[Exp 2A / X1] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {"criterion": "X1", "verdict": verdict, "elapsed_sec": time.time() - t0, "variants": res}


# ---------------------------------------------------------------------------
# Sub-Experiment 2B: Deep 4-Layer & 5-Layer MLPs (Criterion X2)
# ---------------------------------------------------------------------------

def run_exp2b() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 2B / X2] Deep 4-Layer & 5-Layer MLPs (d=32, ReLU & GELU, N=10)...")
    d = 32
    n_seeds = 10
    configs = [
        ("L4_relu", [32, 32, 32, 32, 1], "relu"),
        ("L4_gelu", [32, 32, 32, 32, 1], "gelu"),
        ("L5_relu", [32, 32, 32, 32, 32, 1], "relu"),
        ("L5_gelu", [32, 32, 32, 32, 32, 1], "gelu"),
    ]
    res: Dict[str, Any] = {}

    for cname, dims, act in configs:
        n_layers = len(dims) - 1
        torch.manual_seed(61000 + n_layers * 10 + (1 if act == "gelu" else 0))
        x_tr = torch.randn(n_seeds, 32000, d, device=DEVICE)
        x_te = torch.randn(n_seeds, 4000, d, device=DEVICE)
        y_tr = ((x_tr[:, :, 0::2] * x_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
        y_te = ((x_te[:, :, 0::2] * x_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()
        ws, _ = common.train_batched_mlp(x_tr, y_tr, dims, activation=act, steps=5500, lr=4e-3, wd=2e-2, seed=61100 + n_layers, device=DEVICE)
        accs, _ = common.eval_batched_mlp_acc(ws, None, x_te, y_te, activation=act)

        torch.manual_seed(61200 + n_layers)
        xm = torch.randn(n_seeds, 800, d, device=DEVICE)
        ym = torch.randint(0, 2, (n_seeds, 800), device=DEVICE).float()
        ws_mem, _ = common.train_batched_mlp(xm, ym, dims, activation=act, steps=5000, lr=4e-3, wd=2e-2, batch_size=800, seed=61300 + n_layers, device=DEVICE)

        int_dgs, g_diffs, mem_dgs = [], [], []
        pi_dgs = {l: [] for l in range(1, n_layers)}
        q_dgs = {l: [] for l in range(1, n_layers)}

        for s in range(n_seeds):
            wb, _ = common.mlp_tensors_to_np(ws, None, s)
            wm, _ = common.mlp_tensors_to_np(ws_mem, None, s)
            if act == "relu":
                wg, _, _ = smr.apply_full_gauge_transform(wb, seed=61400 + s, scale_log10_range=6.0, gamma_log10_range=2.0)
            else:
                wg, _, _ = smr.apply_full_gauge_transform(wb, scales=[np.ones(d)] * (n_layers - 1), layer_gammas=[1.0] * n_layers, seed=61400 + s)

            di = smr.diagnose_mlp(wb, activation=act, n_probes=4096, n_rot=24, seed=61500 + s, probe_seed=66611, device=DEVICE)
            dg = smr.diagnose_mlp(wg, activation=act, n_probes=4096, n_rot=24, seed=61500 + s, probe_seed=66611, device=DEVICE)
            dm = smr.diagnose_mlp(wm, activation=act, n_probes=4096, n_rot=24, seed=61600 + s, device=DEVICE)
            int_dgs.append(di); mem_dgs.append(dm)
            g_diffs.append(max(
                abs(di["m1_kappa2_mean"] - dg["m1_kappa2_mean"]),
                abs(di["m3_Z_align_min"] - dg["m3_Z_align_min"]),
                abs(di["m4_F_NL"] - dg["m4_F_NL"]),
                abs(di["m4_E_bend"] - dg["m4_E_bend"]),
                abs(di["m4_r_bend"] - dg["m4_r_bend"]),
            ))
            for l_idx in range(1, n_layers):
                wp, _, _ = smr.apply_one_sided_permutation(wb, layer_idx=l_idx, seed=61700 + 10 * l_idx + s)
                wq, _, _ = smr.apply_paired_orthogonal_rotation(wb, layer_idx=l_idx, seed=61800 + 10 * l_idx + s)
                pi_dgs[l_idx].append(smr.diagnose_mlp(wp, activation=act, n_probes=4096, n_rot=24, seed=61500 + s, probe_seed=66611, device=DEVICE))
                q_dgs[l_idx].append(smr.diagnose_mlp(wq, activation=act, n_probes=4096, n_rot=24, seed=61500 + s, probe_seed=66611, device=DEVICE))

        pi_aurocs = {}
        q_aurocs = {}
        for l_idx in range(1, n_layers):
            pi_aurocs[f"Pi_{l_idx}"] = {
                "valid_qap_interface": l_idx < n_layers - 1,
                "Z_align_min": common.exact_auroc_and_p([r["m3_Z_align_min"] for r in int_dgs], [r["m3_Z_align_min"] for r in pi_dgs[l_idx]]),
                "Z_align_max": common.exact_auroc_and_p([r["m3_Z_align_max"] for r in int_dgs], [r["m3_Z_align_max"] for r in pi_dgs[l_idx]]),
                "S_struct": common.exact_auroc_and_p([r["S_struct"] for r in int_dgs], [r["S_struct"] for r in pi_dgs[l_idx]]),
                "F_NL": common.exact_auroc_and_p([r["m4_F_NL"] for r in int_dgs], [r["m4_F_NL"] for r in pi_dgs[l_idx]]),
            }
            q_aurocs[f"Q_{l_idx}"] = {
                "Z_rot_joint_layer": common.exact_auroc_and_p([r[f"m4_l{l_idx}_Z_rot_joint"] for r in int_dgs], [r[f"m4_l{l_idx}_Z_rot_joint"] for r in q_dgs[l_idx]]),
                "Z_rot_joint_max": common.exact_auroc_and_p([r["m4_Z_rot_joint_max"] for r in int_dgs], [r["m4_Z_rot_joint_max"] for r in q_dgs[l_idx]]),
                "S_struct": common.exact_auroc_and_p([r["S_struct"] for r in int_dgs], [r["S_struct"] for r in q_dgs[l_idx]]),
            }

        mem_sep = {
            f: common.auroc_stats(
                [r[f] for r in int_dgs],
                [r[f] for r in mem_dgs],
                expected_direction=-1 if f == "canon_scale_product" else 1,
            )
            for f in ("m3_Z_align_min", "m3_Z_align_RMS", "canon_scale_product", "S_struct")
        }
        res[cname] = {
            "dims": dims, "activation": act,
            "intact_test_acc": common.summarize_array(accs.tolist()),
            "n_valid_interfaces": int(int_dgs[0]["m3_n_valid_interfaces"]),
            "gauge_max_diff": float(max(g_diffs)),
            "pi_detection": pi_aurocs,
            "q_detection": q_aurocs,
            "mem_separation": mem_sep,
        }
        valid_pi_str = " ".join(
            f"Pi{l}(min={pi_aurocs[f'Pi_{l}']['Z_align_min']['auroc']:.3f},max={pi_aurocs[f'Pi_{l}']['Z_align_max']['auroc']:.3f})"
            for l in range(1, n_layers - 1)
        )
        q_str = " ".join(
            f"Q{l}(zj={q_aurocs[f'Q_{l}']['Z_rot_joint_layer']['auroc']:.3f},S={q_aurocs[f'Q_{l}']['S_struct']['auroc']:.3f})"
            for l in range(1, n_layers)
        )
        print(
            f"  [{cname:7s}] acc={np.mean(accs):.3f} g_diff={max(g_diffs):.1e} | {valid_pi_str} | {q_str} | "
            f"mem(Zmin={mem_sep['m3_Z_align_min']['auroc_signed']:.3f},Zrms={mem_sep['m3_Z_align_RMS']['auroc_signed']:.3f})"
        )

    x2_pass = True
    x2_kill = False
    for cn, cv in res.items():
        if cv["gauge_max_diff"] >= 1e-12:
            x2_pass = False
        for pk, pv in cv["pi_detection"].items():
            if pv["valid_qap_interface"]:
                a_min = pv["Z_align_min"]["auroc"]
                a_max = pv["Z_align_max"]["auroc"]
                if a_min < 0.90 or (a_min - a_max) < 0.20:
                    x2_pass = False
                if a_min < 0.80:
                    x2_kill = True
        for qk, qv in cv["q_detection"].items():
            best_q = max(qv["Z_rot_joint_layer"]["auroc"], qv["S_struct"]["auroc"])
            if best_q < 0.85:
                x2_pass = False
        if max(cv["mem_separation"]["m3_Z_align_min"]["auroc_signed"], cv["mem_separation"]["m3_Z_align_RMS"]["auroc_signed"]) < 0.90:
            x2_pass = False

    verdict = "REFUTED" if x2_kill else ("CORROBORATED" if x2_pass else "PARTIAL")
    print(f"[Exp 2B / X2] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {"criterion": "X2", "verdict": verdict, "elapsed_sec": time.time() - t0, "configs": res}


# ---------------------------------------------------------------------------
# Sub-Experiment 2C: 4-Block Pre-RMSNorm ResMLP (Criterion X3)
# ---------------------------------------------------------------------------

def run_exp2c() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 2C / X3] 4-Block Pre-RMSNorm ResMLP (d=32, ReLU, N=10)...")
    d = 32
    n_blocks = 4
    n_seeds = 10

    torch.manual_seed(71000)
    x_tr = torch.randn(n_seeds, 32000, d, device=DEVICE)
    x_te = torch.randn(n_seeds, 4000, d, device=DEVICE)
    y_tr = ((x_tr[:, :, 0::2] * x_tr[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    y_te = ((x_te[:, :, 0::2] * x_te[:, :, 1::2]).sum(dim=-1) > 0.0).float()
    pack = train_batched_resmlp(x_tr, y_tr, d, d, d, 1, n_blocks=n_blocks, activation="relu", steps=4000, lr=4e-3, wd=2e-2, seed=71100)

    torch.manual_seed(71200)
    xm = torch.randn(n_seeds, 800, d, device=DEVICE)
    ym = torch.randint(0, 2, (n_seeds, 800), device=DEVICE).float()
    pack_mem = train_batched_resmlp(xm, ym, d, d, d, 1, n_blocks=n_blocks, activation="relu", steps=4500, lr=4e-3, wd=2e-2, batch_size=800, seed=71300)

    g_diffs = {"P_res": [], "Q_res": [], "within_blk_DG_P": [], "global_c_scale": []}
    int_dgs, mem_dgs, int_accs = [], [], []
    int_blk_zr = {b: [] for b in range(n_blocks)}
    brk_res = {b: [] for b in range(n_blocks)}
    brk_pi = {b: [] for b in range(n_blocks)}
    brk_q = {b: [] for b in range(n_blocks)}

    for s in range(n_seeds):
        mod = batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64)
        mod_mem = batched_resmlp_to_module(pack_mem, s, eps=1e-12, dtype=torch.float64)
        raw = mod.extract_weight_blocks()
        acc_i = eval_resmlp_acc(mod, x_te[s], y_te[s])
        int_accs.append(acc_i)

        di = smr.diagnose_resmlp(mod, n_probes=1024, seed=71400 + s, device=DEVICE)
        dm = smr.diagnose_resmlp(mod_mem, n_probes=1024, seed=71500 + s, device=DEVICE)
        int_dgs.append(di); mem_dgs.append(dm)

        # (1) Global P_res
        raw_p, _ = smr.apply_residual_block_permutation(raw, block_idx=None, seed=71600 + s)
        mod_p = batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64); mod_p.load_weight_blocks(raw_p)
        dp = smr.diagnose_resmlp(mod_p, n_probes=1024, seed=71400 + s, device=DEVICE)
        g_diffs["P_res"].append(max(
            abs(acc_i - eval_resmlp_acc(mod_p, x_te[s], y_te[s])),
            abs(di["m1_kappa2_mean"] - dp["m1_kappa2_mean"]),
            abs(di["m3_Z_align_min"] - dp["m3_Z_align_min"]),
            abs(di["m3_res_Z_comp_min"] - dp["m3_res_Z_comp_min"]),
            abs(di["m4_E_bend"] - dp["m4_E_bend"]),
            abs(di["m4_F_NL"] - dp["m4_F_NL"]),
        ))

        # (2) Global Q_res in O(32)
        rng = np.random.default_rng(71700 + s)
        q_res = common.sample_haar_ortho_np(d, rng)
        raw_q = common.apply_global_ortho_resmlp(raw, q_res)
        mod_q = batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64); mod_q.load_weight_blocks(raw_q)
        dq = smr.diagnose_resmlp(mod_q, n_probes=1024, seed=71400 + s, device=DEVICE)
        # Functional check: acc identical on same x (since Q_res acts internally on residual stream!)
        g_diffs["Q_res"].append(max(
            abs(acc_i - eval_resmlp_acc(mod_q, x_te[s], y_te[s])),
            abs(di["m1_kappa2_mean"] - dq["m1_kappa2_mean"]),
            abs(di["m3_block_Z_align_min"] - dq["m3_block_Z_align_min"]),
            abs(di["m3_res_Z_comp_min"] - dq["m3_res_Z_comp_min"]),
            abs(di["m4_E_bend"] - dq["m4_E_bend"]),
            abs(di["m4_F_NL"] - dq["m4_F_NL"]),
        ))

        # (3) Within-block (P_hid, D_hid)
        raw_wb = copy.deepcopy(raw)
        for bi in range(n_blocks):
            p_h = rng.permutation(d)
            d_h = np.power(10.0, rng.uniform(-2.0, 2.0, size=d))
            raw_wb["blocks"][bi]["W1"] = (d_h[:, None] * raw_wb["blocks"][bi]["W1"])[p_h, :]
            raw_wb["blocks"][bi]["W2"] = (raw_wb["blocks"][bi]["W2"] / d_h[None, :])[:, p_h]
        mod_wb = batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64); mod_wb.load_weight_blocks(raw_wb)
        dwb = smr.diagnose_resmlp(mod_wb, n_probes=1024, seed=71400 + s, device=DEVICE)
        g_diffs["within_blk_DG_P"].append(max(
            abs(acc_i - eval_resmlp_acc(mod_wb, x_te[s], y_te[s])),
            abs(di["m1_kappa2_mean"] - dwb["m1_kappa2_mean"]),
            abs(di["m3_block_Z_align_min"] - dwb["m3_block_Z_align_min"]),
            abs(di["m3_res_Z_comp_min"] - dwb["m3_res_Z_comp_min"]),
            abs(di["m4_E_bend"] - dwb["m4_E_bend"]),
            abs(di["m4_F_NL"] - dwb["m4_F_NL"]),
        ))

        # (4) Global residual scalar c = 3.7 (W_in, W2_l *= c)
        c_val = 3.7
        raw_c = copy.deepcopy(raw)
        raw_c["W_in"] = c_val * raw_c["W_in"]
        for bi in range(n_blocks):
            raw_c["blocks"][bi]["W2"] = c_val * raw_c["blocks"][bi]["W2"]
        mod_c = batched_resmlp_to_module(pack, s, eps=1e-12, dtype=torch.float64); mod_c.load_weight_blocks(raw_c)
        dc = smr.diagnose_resmlp(mod_c, n_probes=1024, seed=71400 + s, device=DEVICE)
        g_diffs["global_c_scale"].append(max(
            abs(acc_i - eval_resmlp_acc(mod_c, x_te[s], y_te[s])),
            abs(di["m1_kappa2_mean"] - dc["m1_kappa2_mean"]),
            abs(di["m3_res_Z_comp_min"] - dc["m3_res_Z_comp_min"]),
            abs(di["m4_F_NL"] - dc["m4_F_NL"]),
        ))

        # Surgical disruptions per block
        for bi in range(n_blocks):
            # Intact block Z_rot_joint
            zr_i = common.compute_resmlp_block_z_rot_joint(mod, bi, n_probes=512, n_rot=12, seed=71800 + 10 * bi + s, device=DEVICE)
            int_blk_zr[bi].append(zr_i["Z_rot_joint"])

            # Broken_ResPerm(bi)
            rp, _ = smr.apply_residual_block_permutation(raw, block_idx=bi, mode="input", seed=71900 + 10 * bi + s)
            mp = batched_resmlp_to_module(pack, s, eps=1e-12); mp.load_weight_blocks(rp)
            dpb = smr.diagnose_resmlp(mp, n_probes=512, compute_m4=False, device=DEVICE)
            dpb["test_acc"] = eval_resmlp_acc(mp, x_te[s], y_te[s])
            brk_res[bi].append(dpb)

            # Broken_BlockPi(bi)
            rpi = copy.deepcopy(raw)
            ph = rng.permutation(d)
            rpi["blocks"][bi]["W2"] = rpi["blocks"][bi]["W2"][:, ph]
            mpi = batched_resmlp_to_module(pack, s, eps=1e-12); mpi.load_weight_blocks(rpi)
            dpib = smr.diagnose_resmlp(mpi, n_probes=512, compute_m4=False, device=DEVICE)
            dpib["test_acc"] = eval_resmlp_acc(mpi, x_te[s], y_te[s])
            brk_pi[bi].append(dpib)

            # Broken_BlockQ(bi)
            rq = copy.deepcopy(raw)
            qh = common.sample_haar_ortho_np(d, rng)
            rq["blocks"][bi]["W1"] = qh @ rq["blocks"][bi]["W1"]
            rq["blocks"][bi]["W2"] = rq["blocks"][bi]["W2"] @ qh.T
            mq = batched_resmlp_to_module(pack, s, eps=1e-12); mq.load_weight_blocks(rq)
            zrq = common.compute_resmlp_block_z_rot_joint(mq, bi, n_probes=512, n_rot=12, seed=71800 + 10 * bi + s, device=DEVICE)
            brk_q[bi].append({"Z_rot_joint": zrq["Z_rot_joint"], "test_acc": eval_resmlp_acc(mq, x_te[s], y_te[s])})

    disrupt = {}
    for bi in range(n_blocks):
        if_name = f"m3_res_{'in_to_b1' if bi == 0 else f'b{bi}_to_b{bi + 1}'}_Z_comp"
        disrupt[f"block{bi + 1}"] = {
            "Broken_ResPerm_Z_comp_iface": common.exact_auroc_and_p([r[if_name] for r in int_dgs], [r[if_name] for r in brk_res[bi]]),
            "Broken_ResPerm_Z_comp_min": common.exact_auroc_and_p([r["m3_res_Z_comp_min"] for r in int_dgs], [r["m3_res_Z_comp_min"] for r in brk_res[bi]]),
            "Broken_ResPerm_acc_mean": float(np.mean([r["test_acc"] for r in brk_res[bi]])),
            "Broken_BlockPi_Z_align_blk": common.exact_auroc_and_p([r[f"m3_b{bi + 1}_Z_align"] for r in int_dgs], [r[f"m3_b{bi + 1}_Z_align"] for r in brk_pi[bi]]),
            "Broken_BlockPi_Z_align_min": common.exact_auroc_and_p([r["m3_block_Z_align_min"] for r in int_dgs], [r["m3_block_Z_align_min"] for r in brk_pi[bi]]),
            "Broken_BlockPi_acc_mean": float(np.mean([r["test_acc"] for r in brk_pi[bi]])),
            "Broken_BlockQ_Z_rot_joint": common.exact_auroc_and_p(int_blk_zr[bi], [r["Z_rot_joint"] for r in brk_q[bi]]),
            "Broken_BlockQ_acc_mean": float(np.mean([r["test_acc"] for r in brk_q[bi]])),
        }

    # Law 5 PurifyCore transfer on Family A (M=2 -> B3, B3_perp)
    arm_b3 = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore")}
    arm_bp = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore")}
    for s in range(n_seeds):
        dat = common.make_family_a_seed(d, seed=72000 + s, n_inst=8000, n_few=280, n_te=3000)
        xi = torch.tensor(dat["X_inst"], device=DEVICE).unsqueeze(0)
        yi = torch.tensor(dat["Y_src_inst"], device=DEVICE).unsqueeze(0)
        pc_pack = train_batched_resmlp(xi, yi, d, d, d, 2, n_blocks=n_blocks, steps=4500, lr=4e-3, wd=2e-2, seed=72100 + s)
        mod_pc = batched_resmlp_to_module(pc_pack, 0)
        mod_mem = batched_resmlp_to_module(pack_mem, s)

        def _ft_res(base_mod: Optional[smr.SmallResMLP], xf_t: torch.Tensor, yf_t: torch.Tensor, xt_t: torch.Tensor, yt_t: torch.Tensor, rseed: int) -> float:
            torch.manual_seed(rseed)
            m = smr.SmallResMLP(d, d, 1, n_blocks=n_blocks, d_hidden=d, activation="relu", bias=False, norm_affine=False, use_final_norm=True).to(DEVICE)
            if base_mod is not None:
                blk_d = base_mod.extract_weight_blocks()
                blk_d["W_out"] = np.random.default_rng(rseed).standard_normal((1, d)) * math.sqrt(1.0 / d)
                m.load_weight_blocks(blk_d)
                smr.apply_layer_k_reset(m, k=n_blocks + 1, match_kaiming_norm=True, seed=rseed, inplace=True)
            else:
                smr.apply_layer_k_reset(m, k=0, match_kaiming_norm=True, seed=rseed, inplace=True)
            # Exact norm match ALL linear layers to Kaiming norms
            common.match_module_linear_norms(m)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=2e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=450)
            for _ in range(450):
                loss = F.binary_cross_entropy_with_logits(m(xf_t).squeeze(-1), yf_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            return eval_resmlp_acc(m, xt_t, yt_t)

        xf = torch.tensor(dat["X_few"], device=DEVICE)
        b3f = torch.tensor(dat["B3_few"], device=DEVICE)
        bpf = torch.tensor(dat["B3p_few"], device=DEVICE)
        xt = torch.tensor(dat["X_te"], device=DEVICE)
        b3t = torch.tensor(dat["B3_te"], device=DEVICE)
        bpt = torch.tensor(dat["B3p_te"], device=DEVICE)
        rs = 72200 + s
        for a_n, bm in (("Scratch", None), ("Memorizer", mod_mem), ("PurifyCore", mod_pc)):
            arm_b3[a_n].append(_ft_res(bm, xf, b3f, xt, b3t, rs))
            arm_bp[a_n].append(_ft_res(bm, xf, bpf, xt, bpt, rs))

    mem_sep = {
        f: common.exact_auroc_and_p([r.get(f) for r in int_dgs], [r.get(f) for r in mem_dgs])
        for f in ("m3_block_Z_align_min", "m3_res_Z_comp_min", "m3_res_Z_comp_max", "S_struct")
    }
    pc_vs_scr = common.paired_test(arm_b3["PurifyCore"], arm_b3["Scratch"])
    pc_vs_mem = common.paired_test(arm_b3["PurifyCore"], arm_b3["Memorizer"])
    pc_dspec = float(np.mean(np.array(arm_b3["PurifyCore"]) - np.array(arm_bp["PurifyCore"])))
    max_g = {k: float(max(v)) for k, v in g_diffs.items()}
    print(f"  [ResMLP] acc={np.mean(int_accs):.3f} | gauge max: { {k: f'{v:.1e}' for k, v in max_g.items()} }")
    for bk, bv in disrupt.items():
        print(
            f"    {bk}: ResPerm(Zcomp={bv['Broken_ResPerm_Z_comp_iface']['auroc']:.3f}) "
            f"BlkPi(Zblk={bv['Broken_BlockPi_Z_align_blk']['auroc']:.3f}) "
            f"BlkQ(Zrj={bv['Broken_BlockQ_Z_rot_joint']['auroc']:.3f})"
        )
    print(f"    mem sep: Zblk={mem_sep['m3_block_Z_align_min']['auroc_signed']:.3f} Zcomp={mem_sep['m3_res_Z_comp_max']['auroc_signed']:.3f} | PC-Scr={pc_vs_scr['diff_mean']:+.3f} dspec={pc_dspec:+.3f}")

    # Evaluate X3 (strict pre-declared signed AUROCs — zero post-hoc sign flipping)
    g_ok = all(v < 1e-11 for v in max_g.values())
    g_kill = any(v > 1e-8 for v in max_g.values())
    det_ok = all(
        disrupt[f"block{b + 1}"]["Broken_ResPerm_Z_comp_iface"]["auroc_signed"] >= 0.90
        and disrupt[f"block{b + 1}"]["Broken_BlockPi_Z_align_blk"]["auroc_signed"] >= 0.90
        and disrupt[f"block{b + 1}"]["Broken_BlockQ_Z_rot_joint"]["auroc_signed"] >= 0.85
        for b in range(n_blocks)
    )
    det_kill = any(disrupt[f"block{b + 1}"]["Broken_ResPerm_Z_comp_iface"]["auroc_signed"] < 0.80 for b in range(n_blocks))
    tr_ok = pc_vs_scr["diff_mean"] >= 0.08 and pc_vs_scr["wilcoxon_p"] < 0.01 and pc_dspec >= 0.10
    tr_kill = pc_vs_scr["diff_mean"] < 0.04
    verdict = "REFUTED" if (g_kill or det_kill or tr_kill) else ("CORROBORATED" if (g_ok and det_ok and tr_ok) else "PARTIAL")
    print(f"[Exp 2C / X3] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "X3", "verdict": verdict, "elapsed_sec": time.time() - t0,
        "intact_test_acc": common.summarize_array(int_accs),
        "gauge_max_diffs": max_g,
        "surgical_disruption": disrupt,
        "mem_separation": mem_sep,
        "transfer_family_a": {
            a_n: {
                "B3_acc": common.summarize_array(arm_b3[a_n]),
                "B3_perp_acc": common.summarize_array(arm_bp[a_n]),
                "delta_spec": float(np.mean(np.array(arm_b3[a_n]) - np.array(arm_bp[a_n]))),
            }
            for a_n in ("Scratch", "Memorizer", "PurifyCore")
        },
        "pc_vs_scratch": pc_vs_scr, "pc_vs_mem": pc_vs_mem, "pc_delta_spec": pc_dspec,
    }


# ---------------------------------------------------------------------------
# Sub-Experiment 2D: Tiny 2-Layer Self-Attention Transformer (Criterion X4)
# ---------------------------------------------------------------------------

def _eval_transformer_task(task: str) -> Dict[str, Any]:
    n_seeds = 10
    is_t1 = (task == "T1_Z17")
    p = 17
    seq_len = 2 if is_t1 else 4
    d_in_cont = None if is_t1 else 16
    n_src_out = 3 if is_t1 else 2

    # Build batched data for all 10 seeds
    x_inst_l, y_inst_l, x_te_l, y_te_l, datasets = [], [], [], [], []
    for s in range(n_seeds):
        if is_t1:
            dat = common.make_family_b_seed(32, seed=81000 + s, p_override=p, src_frac=0.75, few_frac=0.35)
            x_inst_l.append(dat["tokens_inst"]); y_inst_l.append(dat["Y_src_inst"])
            x_te_l.append(dat["tokens_te"]); y_te_l.append(dat["Y_src_te"])
        else:
            dat = common.make_task_t2_sequence_seed(seed=82000 + s, seq_len=4, d_in=16, r_sub=4, n_inst=8000, n_few=400, n_te=3000)
            x_inst_l.append(dat["X_inst"]); y_inst_l.append(dat["Y_src_inst"])
            x_te_l.append(dat["X_te"]); y_te_l.append(dat["Y_src_te"])
        datasets.append(dat)

    if is_t1:
        x_inst = torch.tensor(np.stack(x_inst_l), dtype=torch.long, device=DEVICE)
        x_te = torch.tensor(np.stack(x_te_l), dtype=torch.long, device=DEVICE)
        bs_src, steps_src, wd_src = int(x_inst.shape[1]), 6000, 0.35
    else:
        x_inst = torch.tensor(np.stack(x_inst_l), dtype=torch.float32, device=DEVICE)
        x_te = torch.tensor(np.stack(x_te_l), dtype=torch.float32, device=DEVICE)
        bs_src, steps_src, wd_src = 512, 4500, 0.02
    y_inst = torch.tensor(np.stack(y_inst_l), dtype=torch.float32, device=DEVICE)
    y_te = torch.tensor(np.stack(y_te_l), dtype=torch.float32, device=DEVICE)

    # Train tiny (d=32, H=2, d_h=16, d_ff=32) and wide (d=128, H=4, d_h=32, d_ff=128)
    tiny_pack = train_batched_transformer(
        x_inst, y_inst, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=n_src_out,
        seq_len=seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont,
        steps=steps_src, lr=4e-3, wd=wd_src, batch_size=bs_src, seed=83000 + (0 if is_t1 else 100),
    )
    wide_pack = train_batched_transformer(
        x_inst, y_inst, d_model=128, n_heads=4, n_layers=2, d_ff=128, d_out=n_src_out,
        seq_len=seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont,
        steps=(4000 if is_t1 else 3000), lr=2e-3, wd=wd_src, batch_size=bs_src, seed=83500 + (0 if is_t1 else 100),
    )

    # Matched-WD random-label sequence memorizers (2 sets for C_core_Emb pairs!)
    mem_x = torch.cat([x_inst, x_inst], dim=0)
    torch.manual_seed(84000 + (0 if is_t1 else 100))
    if is_t1:
        mem_y = torch.randint(0, 2, (2 * n_seeds, x_inst.shape[1], n_src_out), device=DEVICE).float()
        mem_steps, mem_bs, mem_wd = 4500, int(x_inst.shape[1]), 0.02
    else:
        mem_x = mem_x[:, :800, :]
        mem_y = torch.randint(0, 2, (2 * n_seeds, 800, n_src_out), device=DEVICE).float()
        mem_steps, mem_bs, mem_wd = 4000, 800, 0.02
    mem_pack = train_batched_transformer(
        mem_x, mem_y, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=n_src_out,
        seq_len=seq_len, vocab_size=(p if is_t1 else None), d_in_cont=d_in_cont,
        steps=mem_steps, lr=4e-3, wd=mem_wd, batch_size=mem_bs, seed=84100 + (0 if is_t1 else 100),
    )

    tiny_diags, wide_diags, mem_diags = [], [], []
    tiny_accs, wide_accs = [], []
    g_diffs_local, g_diffs_qres, raw_htsr_diffs = [], [], []
    brk = {k: [] for k in ("HeadQK", "HeadVO", "ResAttnFFN", "FFN_Pi", "FFN_Q")}
    int_ffn_zr = []

    for s in range(n_seeds):
        mt, wit = batched_transformer_to_module(tiny_pack, s, eps=1e-12, dtype=torch.float64)
        mw, wiw = batched_transformer_to_module(wide_pack, s, eps=1e-12, dtype=torch.float64)
        mm, wim = batched_transformer_to_module(mem_pack, s, eps=1e-12, dtype=torch.float64)
        acc_t = eval_transformer_acc(mt, x_te[s], y_te[s], w_in_np=wit)
        acc_w = eval_transformer_acc(mw, x_te[s], y_te[s], w_in_np=wiw)
        tiny_accs.append(acc_t); wide_accs.append(acc_w)

        dt = smr.diagnose_transformer(mt, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=True, device=DEVICE)
        dw = smr.diagnose_transformer(mw, seq_len=seq_len, n_probes=128, seed=85000 + s, compute_m4=False, device=DEVICE)
        dm = smr.diagnose_transformer(mm, seq_len=seq_len, n_probes=256, seed=85100 + s, compute_m4=True, device=DEVICE)
        tiny_diags.append(dt); wide_diags.append(dw); mem_diags.append(dm)

        # (i) Exact GL(16)^2 x S_2 x FFN-(P, D) gauge invariance (pointwise identical f!)
        raw_t = mt.extract_weight_blocks()
        rg = np.random.default_rng(85200 + s)
        d_g = copy.deepcopy(raw_t)
        for li in range(2):
            for hi in range(2):
                d_g, _ = smr.apply_attention_head_gl_gauge(d_g, li, hi, seed=85300 + 10 * li + hi + s, cond_scale=10.0)
            d_g, _ = smr.apply_attention_head_permutation(d_g, li, seed=85400 + 10 * li + s)
            pf = rg.permutation(32)
            df = np.power(10.0, rg.uniform(-2.0, 2.0, size=32))
            d_g["blocks"][li]["W_ff1"] = (df[:, None] * d_g["blocks"][li]["W_ff1"])[pf, :]
            d_g["blocks"][li]["W_ff2"] = (d_g["blocks"][li]["W_ff2"] / df[None, :])[:, pf]
        mg = copy.deepcopy(mt); mg.load_weight_blocks(d_g)
        dg = smr.diagnose_transformer(mg, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=True, device=DEVICE)
        raw_htsr_diffs.append(_raw_attn_htsr_diff(raw_t, d_g))
        g_diffs_local.append(max(
            abs(acc_t - eval_transformer_acc(mg, x_te[s], y_te[s], w_in_np=wit)),
            abs(dt["attn_qk_kappa2_mean"] - dg["attn_qk_kappa2_mean"]),
            abs(dt["attn_vo_kappa2_mean"] - dg["attn_vo_kappa2_mean"]),
            abs(dt["m3_Z_comp_min"] - dg["m3_Z_comp_min"]),
            abs(dt["ffn_m3_Z_align_min"] - dg["ffn_m3_Z_align_min"]),
            abs(dt["m4_F_NL"] - dg["m4_F_NL"]),
            abs(dt["m4_E_bend"] - dg["m4_E_bend"]),
        ))

        # (ii) Global Q_res in O(32) on top of GL x S_H x FFN
        q_res = common.sample_haar_ortho_np(32, rg)
        d_q = common.apply_global_ortho_transformer(d_g, q_res)
        mq = copy.deepcopy(mt); mq.load_weight_blocks(d_q)
        wi_q = (q_res @ wit) if wit is not None else None
        dq = smr.diagnose_transformer(mq, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=False, device=DEVICE)
        g_diffs_qres.append(max(
            abs(acc_t - eval_transformer_acc(mq, x_te[s], y_te[s], w_in_np=wi_q)),
            abs(dt["attn_qk_kappa2_mean"] - dq["attn_qk_kappa2_mean"]),
            abs(dt["attn_vo_kappa2_mean"] - dq["attn_vo_kappa2_mean"]),
            abs(dt["m3_Z_comp_min"] - dq["m3_Z_comp_min"]),
            abs(dt["ffn_m3_Z_align_min"] - dq["ffn_m3_Z_align_min"]),
        ))

        # Surgical disruptions
        zr_i = common.compute_transformer_ffn_z_rot_joint(mt, 0, seq_len=seq_len, n_probes=128, n_rot=12, seed=85500 + s, device=DEVICE)
        int_ffn_zr.append(zr_i["Z_rot_joint"])

        # 1) HeadQK broken perm
        d_qk, _ = smr.apply_attention_broken_permutation(raw_t, 0, 0, circuit="qk", seed=85600 + s)
        m_qk = copy.deepcopy(mt); m_qk.load_weight_blocks(d_qk)
        dqk = smr.diagnose_transformer(m_qk, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=True, device=DEVICE)
        dqk["test_acc"] = eval_transformer_acc(m_qk, x_te[s], y_te[s], w_in_np=wit)
        brk["HeadQK"].append(dqk)

        # 2) HeadVO broken perm
        d_vo, _ = smr.apply_attention_broken_permutation(raw_t, 0, 0, circuit="vo", seed=85700 + s)
        m_vo = copy.deepcopy(mt); m_vo.load_weight_blocks(d_vo)
        dvo = smr.diagnose_transformer(m_vo, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=True, device=DEVICE)
        dvo["test_acc"] = eval_transformer_acc(m_vo, x_te[s], y_te[s], w_in_np=wit)
        brk["HeadVO"].append(dvo)

        # 3) ResAttnFFN broken residual perm entering L1 FFN
        d_rf = copy.deepcopy(raw_t)
        pr = rg.permutation(32)
        d_rf["blocks"][0]["W_ff1"] = d_rf["blocks"][0]["W_ff1"][:, pr]
        m_rf = copy.deepcopy(mt); m_rf.load_weight_blocks(d_rf)
        drf = smr.diagnose_transformer(m_rf, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=True, device=DEVICE)
        drf["test_acc"] = eval_transformer_acc(m_rf, x_te[s], y_te[s], w_in_np=wit)
        brk["ResAttnFFN"].append(drf)

        # 4) FFN_Pi
        d_fp = copy.deepcopy(raw_t)
        pf = rg.permutation(32)
        d_fp["blocks"][0]["W_ff2"] = d_fp["blocks"][0]["W_ff2"][:, pf]
        m_fp = copy.deepcopy(mt); m_fp.load_weight_blocks(d_fp)
        dfp = smr.diagnose_transformer(m_fp, seq_len=seq_len, n_probes=256, seed=85000 + s, compute_m4=False, device=DEVICE)
        dfp["test_acc"] = eval_transformer_acc(m_fp, x_te[s], y_te[s], w_in_np=wit)
        brk["FFN_Pi"].append(dfp)

        # 5) FFN_Q
        d_fq = copy.deepcopy(raw_t)
        qf = common.sample_haar_ortho_np(32, rg)
        d_fq["blocks"][0]["W_ff1"] = qf @ d_fq["blocks"][0]["W_ff1"]
        d_fq["blocks"][0]["W_ff2"] = d_fq["blocks"][0]["W_ff2"] @ qf.T
        m_fq = copy.deepcopy(mt); m_fq.load_weight_blocks(d_fq)
        zrfq = common.compute_transformer_ffn_z_rot_joint(m_fq, 0, seq_len=seq_len, n_probes=128, n_rot=12, seed=85500 + s, device=DEVICE)
        brk["FFN_Q"].append({"Z_rot_joint": zrfq["Z_rot_joint"], "test_acc": eval_transformer_acc(m_fq, x_te[s], y_te[s], w_in_np=wit)})

    # Head-level superposition flattening (tiny d_h=16 vs wide d_h=32)
    flat_tests = {
        k: common.paired_test([r[k] for r in tiny_diags], [r[k] for r in wide_diags])
        for k in ("attn_qk_PR_ratio_mean", "attn_vo_PR_ratio_mean", "attn_qk_kappa2_mean", "attn_vo_kappa2_mean")
    }

    # Surgical detection AUROCs
    det_feats = ("m3_Z_comp_min", "attn_vo_ffn_Z_comp_min", "attn_k_comp_Z_min", "attn_v_comp_Z_min", "m3_Z_align_min", "ffn_m3_Z_align_min", "m4_F_NL", "m4_r_bend_ratio", "m4_E_bend")
    surg_aurocs = {}
    for bk in ("HeadQK", "HeadVO", "ResAttnFFN", "FFN_Pi"):
        surg_aurocs[bk] = {
            "acc_mean": float(np.mean([r["test_acc"] for r in brk[bk]])),
            "aurocs": {
                f: common.exact_auroc_and_p([r.get(f) for r in tiny_diags], [r.get(f) for r in brk[bk]])
                for f in det_feats if all(r.get(f) is not None for r in brk[bk])
            },
        }
    surg_aurocs["FFN_Q"] = {
        "acc_mean": float(np.mean([r["test_acc"] for r in brk["FFN_Q"]])),
        "aurocs": {"ffn_Z_rot_joint": common.exact_auroc_and_p(int_ffn_zr, [r["Z_rot_joint"] for r in brk["FFN_Q"]])},
    }

    # Memorizer separation
    mem_sep = {
        f: common.exact_auroc_and_p([r.get(f) for r in tiny_diags], [r.get(f) for r in mem_diags])
        for f in ("m3_Z_comp_max", "m3_Z_align_min", "ffn_m3_Z_align_min", "m4_F_NL", "m4_r_bend_ratio")
    }

    # Law 5 PurifyCore transfer onto unseen zero-correlated B3 vs B3_perp
    arm_b3 = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore")}
    arm_bp = {a: [] for a in ("Scratch", "Memorizer", "PurifyCore")}
    for s in range(n_seeds):
        dat = datasets[s]
        mt, wit = batched_transformer_to_module(tiny_pack, s)
        mm, wim = batched_transformer_to_module(mem_pack, s)

        def _ft_tr(base_m: Optional[smr.SmallTransformer], base_wi: Optional[np.ndarray], xf: np.ndarray, yf: np.ndarray, xt: np.ndarray, yt: np.ndarray, rseed: int) -> float:
            torch.manual_seed(rseed)
            v_sz = p if is_t1 else 16
            m = smr.SmallTransformer(
                vocab_size=v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=1,
                max_seq_len=seq_len, activation="relu", bias=False, norm_affine=False,
                causal=False, pool="mean", use_pos_embed=True, use_final_norm=True,
            ).to(DEVICE)
            wi_param = None
            if base_m is not None:
                blk_d = base_m.extract_weight_blocks()
                blk_d["W_head"] = np.random.default_rng(rseed).standard_normal((1, 32)) * math.sqrt(1.0 / 32)
                m.load_weight_blocks(blk_d)
                if not is_t1:
                    wi_param = torch.tensor(base_wi, dtype=torch.float32, device=DEVICE, requires_grad=True)
            else:
                smr.apply_layer_k_reset(m, k=0, match_kaiming_norm=True, seed=rseed, inplace=True)
                if not is_t1:
                    wi_param = (torch.randn(32, 16, device=DEVICE) * math.sqrt(2.0 / 16)).requires_grad_(True)
            common.match_module_linear_norms(m)
            params = list(m.parameters()) + ([wi_param] if wi_param is not None else [])
            if is_t1:
                xf_t = torch.tensor(xf, dtype=torch.long, device=DEVICE)
                xt_t = torch.tensor(xt, dtype=torch.long, device=DEVICE)
                steps_ft, wd_ft = 400, 0.3
            else:
                xf_t = torch.tensor(xf, dtype=torch.float32, device=DEVICE)
                xt_t = torch.tensor(xt, dtype=torch.float32, device=DEVICE)
                steps_ft, wd_ft = 400, 0.02
            yf_t = torch.tensor(yf, dtype=torch.float32, device=DEVICE)
            yt_t = torch.tensor(yt, dtype=torch.float32, device=DEVICE)
            opt = torch.optim.AdamW(params, lr=4e-3, weight_decay=wd_ft)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_ft)
            for _ in range(steps_ft):
                if is_t1:
                    out = m(xf_t).squeeze(-1)
                else:
                    out = m.forward_embeddings(torch.matmul(xf_t, wi_param.T), add_pos_embed=True).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(out, yf_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                if is_t1:
                    to = m(xt_t).squeeze(-1)
                else:
                    to = m.forward_embeddings(torch.matmul(xt_t, wi_param.T), add_pos_embed=True).squeeze(-1)
                return float(((to > 0.0).float() == yt_t).float().mean().item())

        xf_d = dat["tokens_few"] if is_t1 else dat["X_few"]
        xt_d = dat["tokens_few_te"] if is_t1 else dat["X_te"]
        rs = 86000 + s
        for a_n, bm, bwi in (("Scratch", None, None), ("Memorizer", mm, wim), ("PurifyCore", mt, wit)):
            arm_b3[a_n].append(_ft_tr(bm, bwi, xf_d, dat["B3_few"], xt_d, dat["B3_te"], rs))
            arm_bp[a_n].append(_ft_tr(bm, bwi, xf_d, dat["B3p_few"], xt_d, dat["B3p_te"], rs))

    pc_vs_scr = common.paired_test(arm_b3["PurifyCore"], arm_b3["Scratch"])
    pc_vs_mem = common.paired_test(arm_b3["PurifyCore"], arm_b3["Memorizer"])
    pc_dspec = float(np.mean(np.array(arm_b3["PurifyCore"]) - np.array(arm_bp["PurifyCore"])))
    max_g_loc = float(max(g_diffs_local))
    max_g_q = float(max(g_diffs_qres))
    print(
        f"  [{task}] tiny_acc={np.mean(tiny_accs):.3f} wide_acc={np.mean(wide_accs):.3f} | "
        f"PR/d_h QK t={np.mean([r['attn_qk_PR_ratio_mean'] for r in tiny_diags]):.3f} vs w={np.mean([r['attn_qk_PR_ratio_mean'] for r in wide_diags]):.3f} "
        f"VO t={np.mean([r['attn_vo_PR_ratio_mean'] for r in tiny_diags]):.3f} vs w={np.mean([r['attn_vo_PR_ratio_mean'] for r in wide_diags]):.3f} | "
        f"g_loc={max_g_loc:.1e} g_Qres={max_g_q:.1e} rawHTSR_diff={max(raw_htsr_diffs):.2f}"
    )
    print(
        f"    surg best (signed): QK={max(v['auroc_signed'] for v in surg_aurocs['HeadQK']['aurocs'].values()):.3f} "
        f"VO={max(v['auroc_signed'] for v in surg_aurocs['HeadVO']['aurocs'].values()):.3f} "
        f"ResAF={max(v['auroc_signed'] for v in surg_aurocs['ResAttnFFN']['aurocs'].values()):.3f} "
        f"FFN_Pi={max(v['auroc_signed'] for v in surg_aurocs['FFN_Pi']['aurocs'].values()):.3f} "
        f"FFN_Q={surg_aurocs['FFN_Q']['aurocs']['ffn_Z_rot_joint']['auroc_signed']:.3f} | "
        f"PC-Scr={pc_vs_scr['diff_mean']:+.3f} (p={pc_vs_scr['wilcoxon_p']:.1e}) dspec={pc_dspec:+.3f}"
    )
    return {
        "task": task,
        "joint_bayes_max": float(max(d["joint_bayes_B3"] for d in datasets)),
        "tiny_test_acc": common.summarize_array(tiny_accs),
        "wide_test_acc": common.summarize_array(wide_accs),
        "head_flattening_tiny_vs_wide": flat_tests,
        "tiny_PR_qk_mean": float(np.mean([r["attn_qk_PR_ratio_mean"] for r in tiny_diags])),
        "wide_PR_qk_mean": float(np.mean([r["attn_qk_PR_ratio_mean"] for r in wide_diags])),
        "tiny_PR_vo_mean": float(np.mean([r["attn_vo_PR_ratio_mean"] for r in tiny_diags])),
        "wide_PR_vo_mean": float(np.mean([r["attn_vo_PR_ratio_mean"] for r in wide_diags])),
        "gauge_GL_SH_FFN_max_diff": max_g_loc,
        "gauge_full_Qres_max_diff": max_g_q,
        "raw_attn_htsr_hill_diff_under_GL": float(max(raw_htsr_diffs)),
        "surgical_detection": surg_aurocs,
        "mem_separation": mem_sep,
        "transfer_B3": {
            a_n: {
                "B3_acc": common.summarize_array(arm_b3[a_n]),
                "B3_perp_acc": common.summarize_array(arm_bp[a_n]),
                "delta_spec": float(np.mean(np.array(arm_b3[a_n]) - np.array(arm_bp[a_n]))),
            }
            for a_n in ("Scratch", "Memorizer", "PurifyCore")
        },
        "pc_vs_scratch": pc_vs_scr, "pc_vs_mem": pc_vs_mem, "pc_delta_spec": pc_dspec,
    }


def run_exp2d() -> Dict[str, Any]:
    t0 = time.time()
    print("\n[Exp 2D / X4] Tiny 2-Layer Self-Attention Transformer (d=32, H=2, d_h=16, N=10)...")
    t1 = _eval_transformer_task("T1_Z17")
    t2 = _eval_transformer_task("T2_ContSeq")

    x4_pass = True
    x4_kill = False
    for tv in (t1, t2):
        flat_ok = (
            tv["tiny_PR_qk_mean"] > tv["wide_PR_qk_mean"]
            and tv["head_flattening_tiny_vs_wide"]["attn_qk_PR_ratio_mean"]["wilcoxon_p"] < 0.01
            and tv["tiny_PR_vo_mean"] > tv["wide_PR_vo_mean"]
            and tv["head_flattening_tiny_vs_wide"]["attn_vo_PR_ratio_mean"]["wilcoxon_p"] < 0.01
        )
        g_ok = tv["gauge_GL_SH_FFN_max_diff"] < 1e-10 and tv["gauge_full_Qres_max_diff"] < 1e-10
        g_kill = tv["gauge_GL_SH_FFN_max_diff"] > 1e-7 or tv["gauge_full_Qres_max_diff"] > 1e-7
        det_best = [max(v["auroc_signed"] for v in tv["surgical_detection"][k]["aurocs"].values()) for k in ("HeadQK", "HeadVO", "ResAttnFFN", "FFN_Pi", "FFN_Q")]
        det_ok = all(a >= 0.88 for a in det_best)
        det_kill = any(a < 0.75 for a in det_best)
        tr_ok = tv["pc_vs_scratch"]["diff_mean"] >= 0.08 and tv["pc_vs_scratch"]["wilcoxon_p"] < 0.01 and tv["pc_delta_spec"] >= 0.08
        tr_kill = tv["pc_vs_scratch"]["diff_mean"] < 0.04
        if not (flat_ok and g_ok and det_ok and tr_ok):
            x4_pass = False
        if g_kill or det_kill or tr_kill:
            x4_kill = True

    verdict = "REFUTED" if x4_kill else ("CORROBORATED" if x4_pass else "PARTIAL")
    print(f"[Exp 2D / X4] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {"criterion": "X4", "verdict": verdict, "elapsed_sec": time.time() - t0, "T1_Z17": t1, "T2_ContSeq": t2}


def main() -> None:
    t_all = time.time()
    print(f"=== Experiment 2 (X1-X4) on {torch.cuda.get_device_name(0)} ===")
    out = {
        "experiment": "exp2_cross_architecture",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "exp2a_X1": run_exp2a(),
        "exp2b_X2": run_exp2b(),
        "exp2c_X3": run_exp2c(),
        "exp2d_X4": run_exp2d(),
    }
    out["total_elapsed_sec"] = time.time() - t_all
    common.save_json_strict(OUT_PATH, out)
    print(f"\nSaved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("exp2a_X1", "exp2b_X2", "exp2c_X3", "exp2d_X4")})


if __name__ == "__main__":
    main()
