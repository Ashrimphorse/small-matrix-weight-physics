"""Suite 1 (v0.2.0-rev): Real Vision Benchmarks (V1) & Real LoRA Adapters (V3).

Real public datasets (loaded via external SMR_DATA_DIR cache, zero torchvision):
  - Fashion-MNIST (60k train / 10k test, 28x28 grayscale)
  - CIFAR-10 (50k train / 10k test, 32x32x3 RGB)
  - Tiny-Shakespeare (for V3 causal Char-GPT LoRA backbone)

Audit-hardened revision:
  - V1-A: STRICTLY matched (steps, lr, wd, batch_size) between Generalizer and
          random_label_memorizer in every (dataset, arch) cell, plus a compact
          partial label-noise sweep (FMNIST_ResMLP, 0%/20%/40%, 5 seeds each, full
          60k dataset, identical recipe).
  - V1-B: Single pre-declared primary metric per test, Holm-Bonferroni adjusted
          p-values on secondary metrics, and paired Wilcoxon p_paired on every
          paired surgical disruption. CIFAR-10 ViT uses n_probes=128.
  - V1-C: 100% class- and image-disjoint Fashion-MNIST transfer:
          source={0:T-shirt, 1:Trouser, 2:Pullover, 4:Coat} -> unseen target={3:Dress, 6:Shirt}
          (explicit disjointness assertions), pre-registered primary arm PurifyCore_k2,
          and Bonferroni-adjusted p-values across all 3 transfer arms.
  - V3:   STRICTLY matched (steps, lr, wd, batch_size) for Healthy/Orth/Memorizer
          LoRA adapters in BOTH Vision and Text; rank-matched spectral surrogate
          (U_rand S V_rand^T, exact matched eta_F & kappa2) alongside analytical
          Gaussian null sanity check; genuine Text orthogonal-task LoRA control
          (permuted-token reversed synthetic corpus on frozen SmallCharGPT);
          C_LoRA_global (norm-weighted), C_LoRA_mean, and C_LoRA_subspace_mean
          for both same_vs_orth and same_vs_mem (tagged same_task_disjoint_split).

Outputs: results/v2/exp_v2_1_vision_lora.json
"""

from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parent
RESULTS_V2 = REPO_ROOT / "results" / "v2"
RESULTS_V2.mkdir(parents=True, exist_ok=True)
for p in (str(SCRIPT_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common  # noqa: E402
import datasets as ds  # noqa: E402
import small_matrix_rmt as smr  # noqa: E402

DEVICE = common.get_device()
OUT_PATH = RESULTS_V2 / "exp_v2_1_vision_lora.json"


# ---------------------------------------------------------------------------
# Fast Single-Model & Batched Vision Trainers (MLP, ResMLP, ViT)
# ---------------------------------------------------------------------------

def _eval_cls_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            logits = model(x[i:i + bs])
            pred = logits.argmax(dim=-1)
            correct += int((pred == y[i:i + bs]).sum().item())
            total += int(y[i:i + bs].shape[0])
    return float(correct / max(total, 1))


def _eval_cls_loss_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, binary_out: bool = False, bs: int = 512) -> Tuple[float, float]:
    model.eval()
    tot_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            logits = model(x[i:i + bs])
            yb = y[i:i + bs]
            if binary_out:
                dl = logits[:, 0] - logits[:, 1]
                loss = F.binary_cross_entropy_with_logits(dl, yb.float(), reduction="sum")
                pred = (dl > 0.0).long()
            else:
                loss = F.cross_entropy(logits, yb, reduction="sum")
                pred = logits.argmax(dim=-1)
            tot_loss += float(loss.item())
            correct += int((pred == yb).sum().item())
            total += int(yb.shape[0])
    return float(tot_loss / max(total, 1)), float(correct / max(total, 1))


def _train_cls_model(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
) -> nn.Module:
    torch.manual_seed(seed)
    model = model.to(DEVICE)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    n_tr = x_tr.shape[0]
    bs = min(batch_size, n_tr)
    for _ in range(steps):
        if bs < n_tr:
            idx = torch.randint(0, n_tr, (bs,), device=DEVICE)
            xb, yb = x_tr[idx], y_tr[idx]
        else:
            xb, yb = x_tr, y_tr
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


def _train_batched_mlp_ce(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    dims: Sequence[int],
    activation: str,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
    n_models: int,
) -> List[smr.SmallMLP]:
    """Train n_models independent SmallMLPs in parallel with cross-entropy."""
    torch.manual_seed(seed)
    n_tr = x_tr.shape[0]
    n_layers = len(dims) - 1
    ws: List[torch.Tensor] = []
    bs_list: List[torch.Tensor] = []
    params: List[torch.Tensor] = []
    for l_idx in range(n_layers):
        sc = math.sqrt(2.0 / dims[l_idx]) if l_idx < n_layers - 1 else math.sqrt(1.0 / dims[l_idx])
        w = (torch.randn(n_models, dims[l_idx + 1], dims[l_idx], device=DEVICE) * sc).requires_grad_(True)
        b = torch.zeros(n_models, dims[l_idx + 1], device=DEVICE, requires_grad=True)
        ws.append(w)
        bs_list.append(b)
        params.extend([w, b])

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    bs = min(batch_size, n_tr)
    is_shared_y = (y_tr.ndim == 1)

    for _ in range(steps):
        idx = torch.randint(0, n_tr, (bs,), device=DEVICE) if bs < n_tr else torch.arange(n_tr, device=DEVICE)
        xb = x_tr[idx].unsqueeze(0).expand(n_models, -1, -1)
        yb = y_tr[idx].unsqueeze(0).expand(n_models, -1) if is_shared_y else y_tr[:, idx]
        h = xb
        for l_idx in range(n_layers):
            h = torch.bmm(h, ws[l_idx].transpose(1, 2)) + bs_list[l_idx].unsqueeze(1)
            if l_idx < n_layers - 1:
                h = common.apply_activation(h, activation)
        loss = F.cross_entropy(h.reshape(-1, dims[-1]), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    models: List[smr.SmallMLP] = []
    for s in range(n_models):
        m = smr.SmallMLP(dims, activation=activation, bias=True).to(DEVICE)
        m.load_weights(
            [w[s].detach().cpu().double().numpy() for w in ws],
            [b[s].detach().cpu().double().numpy() for b in bs_list],
        )
        m.eval()
        models.append(m)
    return models


def _attach_holm_secondary(
    metric_dict: Dict[str, Dict[str, Any]],
    primary_key: str,
    p_field: str = "mwu_p",
) -> Dict[str, Dict[str, Any]]:
    """Mark primary metric and add Holm-Bonferroni adjusted p across secondary metrics."""
    sec_p = {k: v.get(p_field) for k, v in metric_dict.items() if k != primary_key}
    adj = common.holm_bonferroni(sec_p)
    for k, v in metric_dict.items():
        v["role"] = "primary" if k == primary_key else "secondary"
        v["holm_p_secondary"] = None if k == primary_key else adj[k]
    return metric_dict


def _make_surg_bundle(
    intact_dgs: List[Dict[str, Any]],
    broken_dgs: List[Dict[str, Any]],
    metric_keys: Sequence[str],
    primary_key: str,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for m in metric_keys:
        iv = [r[m] for r in intact_dgs]
        bv = [r[m] for r in broken_dgs]
        au = common.auroc_stats(iv, bv, expected_direction=+1)
        pw = common.paired_wilcoxon_stats(iv, bv, direction=+1)
        au["p_paired"] = pw["p_paired"]
        au["p_paired_one_sided"] = pw["p_paired_one_sided"]
        au["win_frac_paired"] = pw["win_frac"]
        au["diff_mean_paired"] = pw["diff_mean"]
        au["diff_median_paired"] = pw["diff_median"]
        out[m] = au
    return _attach_holm_secondary(out, primary_key, p_field="p_paired")


# ---------------------------------------------------------------------------
# V1-A & V1-B: Real Vision Generalizer vs random_label_memorizer + Surgical
# ---------------------------------------------------------------------------

def _v1_mlp_cell(
    name: str,
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    d: int,
    n_seeds: int = 10,
    n_mem: int = 1000,
    steps: int = 2800,
    lr: float = 4e-3,
    wd: float = 0.02,
    batch_size: int = 512,
    seed_base: int = 10000,
) -> Dict[str, Any]:
    dims = [d, d, d, 10]
    assert n_mem >= batch_size, "n_mem must be >= batch_size for exact matched batch_size"
    print(f"\n[V1-MLP] {name} (dims={dims}, N={n_seeds}, n_mem={n_mem}, matched steps={steps} lr={lr} wd={wd} bs={batch_size})...")
    gen_mods = _train_batched_mlp_ce(z_tr, y_tr, dims, "relu", steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base, n_models=n_seeds)

    rng = np.random.default_rng(seed_base + 500)
    idx_m = torch.tensor(rng.choice(z_tr.shape[0], size=n_mem, replace=False), device=DEVICE)
    z_mem = z_tr[idx_m]
    y_mem_all = torch.tensor(rng.integers(0, 10, size=(n_seeds, n_mem)), dtype=torch.long, device=DEVICE)
    mem_mods = _train_batched_mlp_ce(z_mem, y_mem_all, dims, "relu", steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + 600, n_models=n_seeds)

    gen_accs, mem_tr_accs, mem_te_accs = [], [], []
    gen_dgs, mem_dgs, pi1_dgs, q1_dgs = [], [], [], []
    for s in range(n_seeds):
        gen_accs.append(_eval_cls_acc(gen_mods[s], z_te, y_te))
        mem_tr_accs.append(_eval_cls_acc(mem_mods[s], z_mem, y_mem_all[s]))
        mem_te_accs.append(_eval_cls_acc(mem_mods[s], z_te, y_te))

        wg, bg = gen_mods[s].extract_weights()
        wm, bm = mem_mods[s].extract_weights()
        gen_dgs.append(smr.diagnose_mlp(wg, biases=bg, activation="relu", n_probes=2048, n_rot=16, seed=seed_base + s, device=DEVICE))
        mem_dgs.append(smr.diagnose_mlp(wm, biases=bm, activation="relu", n_probes=2048, n_rot=16, seed=seed_base + 100 + s, device=DEVICE))

        wp, bp, _ = smr.apply_one_sided_permutation(wg, biases=bg, layer_idx=1, seed=seed_base + 200 + s)
        wq, bq, _ = smr.apply_paired_orthogonal_rotation(wg, biases=bg, layer_idx=1, seed=seed_base + 300 + s)
        pi1_dgs.append(smr.diagnose_mlp(wp, biases=bp, activation="relu", n_probes=2048, n_rot=16, seed=seed_base + s, device=DEVICE))
        q1_dgs.append(smr.diagnose_mlp(wq, biases=bq, activation="relu", n_probes=2048, n_rot=16, seed=seed_base + s, device=DEVICE))

    mem_sep = _attach_holm_secondary(
        {
            "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in gen_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
            "m3_Z_align_min": common.auroc_stats([r["m3_Z_align_min"] for r in gen_dgs], [r["m3_Z_align_min"] for r in mem_dgs], expected_direction=+1),
            "canon_scale_product": common.auroc_stats([r["canon_scale_product"] for r in gen_dgs], [r["canon_scale_product"] for r in mem_dgs], expected_direction=-1),
            "S_struct": common.auroc_stats([r["S_struct"] for r in gen_dgs], [r["S_struct"] for r in mem_dgs], expected_direction=+1),
        },
        primary_key="m4_dirichlet_wh",
    )
    surg = {
        "Pi_1": _make_surg_bundle(gen_dgs, pi1_dgs, ("m3_Z_align_min", "S_struct"), primary_key="m3_Z_align_min"),
        "Q_1": _make_surg_bundle(gen_dgs, q1_dgs, ("m4_l1_Z_rot_joint", "m4_Z_rot_joint_min", "S_struct"), primary_key="m4_l1_Z_rot_joint"),
    }
    print(
        f"  [{name}] gen_te={np.mean(gen_accs):.3f} mem_tr={np.mean(mem_tr_accs):.3f} mem_te={np.mean(mem_te_accs):.3f} | "
        f"Mem(prim D_WH={mem_sep['m4_dirichlet_wh']['auroc_signed']:.3f}, Z={mem_sep['m3_Z_align_min']['auroc_signed']:.3f}, path={mem_sep['canon_scale_product']['auroc_signed']:.3f}, S={mem_sep['S_struct']['auroc_signed']:.3f}) | "
        f"Pi1(Z={surg['Pi_1']['m3_Z_align_min']['auroc_signed']:.3f}, p_pair={surg['Pi_1']['m3_Z_align_min']['p_paired']:.2e}) "
        f"Q1(l1_zr={surg['Q_1']['m4_l1_Z_rot_joint']['auroc_signed']:.3f}, zr_min={surg['Q_1']['m4_Z_rot_joint_min']['auroc_signed']:.3f}, p_pair={surg['Q_1']['m4_l1_Z_rot_joint']['p_paired']:.2e})"
    )
    return {
        "cell": name,
        "dims": dims,
        "n_seeds": n_seeds,
        "n_gen": int(z_tr.shape[0]),
        "n_mem": n_mem,
        "memorizer_type": "random_label_memorizer",
        "optimization_recipe": {
            "steps": steps, "lr": lr, "wd": wd, "batch_size": batch_size,
            "matched_exactly": True,
        },
        "primary_metrics": {
            "mem_separation": "m4_dirichlet_wh",
            "Pi_1": "m3_Z_align_min",
            "Q_1": "m4_l1_Z_rot_joint",
        },
        "gen_test_acc": common.summarize_array(gen_accs),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "mem_test_acc": common.summarize_array(mem_te_accs),
        "mem_separation": mem_sep,
        "surgical_detection": surg,
        "means_gen_vs_mem": {
            k: {
                "gen": float(np.mean([r[k] for r in gen_dgs if r[k] is not None])),
                "mem": float(np.mean([r[k] for r in mem_dgs if r[k] is not None])),
            }
            for k in ("m3_Z_align_min", "m4_dirichlet_wh", "canon_scale_product", "S_struct")
        },
    }


def _v1_resmlp_cell(
    name: str,
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    d: int,
    d_hidden: int,
    n_seeds: int = 10,
    n_mem: int = 2000,
    steps: int = 2000,
    lr: float = 4e-3,
    wd: float = 0.02,
    batch_size: int = 512,
    seed_base: int = 12000,
) -> Dict[str, Any]:
    assert n_mem >= batch_size, "n_mem must be >= batch_size for exact matched batch_size"
    print(f"\n[V1-ResMLP] {name} (d={d}, d_hid={d_hidden}, B=4, N={n_seeds}, n_mem={n_mem}, matched steps={steps} lr={lr} wd={wd} bs={batch_size})...")
    rng = np.random.default_rng(seed_base + 500)
    idx_m = torch.tensor(rng.choice(z_tr.shape[0], size=n_mem, replace=False), device=DEVICE)
    z_mem = z_tr[idx_m]

    gen_accs, mem_tr_accs, mem_te_accs = [], [], []
    gen_dgs, mem_dgs, blkq_dgs, resperm_dgs = [], [], [], []
    for s in range(n_seeds):
        y_mem = torch.tensor(rng.integers(0, 10, size=n_mem), dtype=torch.long, device=DEVICE)
        mg = smr.SmallResMLP(d, d, 10, n_blocks=4, d_hidden=d_hidden, activation="relu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True)
        mm = smr.SmallResMLP(d, d, 10, n_blocks=4, d_hidden=d_hidden, activation="relu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True)
        mg = _train_cls_model(mg, z_tr, y_tr, steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + s)
        mm = _train_cls_model(mm, z_mem, y_mem, steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + 100 + s)

        gen_accs.append(_eval_cls_acc(mg, z_te, y_te))
        mem_tr_accs.append(_eval_cls_acc(mm, z_mem, y_mem))
        mem_te_accs.append(_eval_cls_acc(mm, z_te, y_te))

        gen_dgs.append(smr.diagnose_resmlp(mg, n_probes=512, n_rot=10, seed=seed_base + s, device=DEVICE, dtype="float32"))
        mem_dgs.append(smr.diagnose_resmlp(mm, n_probes=512, n_rot=10, seed=seed_base + 100 + s, device=DEVICE, dtype="float32"))

        raw = mg.extract_weight_blocks()
        raw_bq = copy.deepcopy(raw)
        for bi in range(4):
            qh = common.sample_haar_ortho_np(d_hidden, rng)
            raw_bq["blocks"][bi]["W1"] = qh @ raw_bq["blocks"][bi]["W1"]
            raw_bq["blocks"][bi]["W2"] = raw_bq["blocks"][bi]["W2"] @ qh.T
        mbq = copy.deepcopy(mg)
        mbq.load_weight_blocks(raw_bq)
        blkq_dgs.append(smr.diagnose_resmlp(mbq, n_probes=512, n_rot=10, seed=seed_base + s, device=DEVICE, dtype="float32"))

        raw_rp = copy.deepcopy(raw)
        for bi in range(4):
            pr = rng.permutation(d)
            raw_rp["blocks"][bi]["W1"] = raw_rp["blocks"][bi]["W1"][:, pr]
        mrp = copy.deepcopy(mg)
        mrp.load_weight_blocks(raw_rp)
        resperm_dgs.append(smr.diagnose_resmlp(mrp, n_probes=512, n_rot=10, seed=seed_base + s, device=DEVICE, dtype="float32"))

    mem_sep = _attach_holm_secondary(
        {
            "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in gen_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
            "res_rho_sum": common.auroc_stats([r["res_rho_sum"] for r in gen_dgs], [r["res_rho_sum"] for r in mem_dgs], expected_direction=-1),
            "res_stream_energy_ratio": common.auroc_stats([r["res_stream_energy_ratio"] for r in gen_dgs], [r["res_stream_energy_ratio"] for r in mem_dgs], expected_direction=-1),
            "res_jac_stream_amp": common.auroc_stats([r["res_jac_stream_amp"] for r in gen_dgs], [r["res_jac_stream_amp"] for r in mem_dgs], expected_direction=-1),
            "S_struct_res": common.auroc_stats([r["S_struct_res"] for r in gen_dgs], [r["S_struct_res"] for r in mem_dgs], expected_direction=+1),
        },
        primary_key="m4_dirichlet_wh",
    )
    surg = {
        "BlkQ": _make_surg_bundle(gen_dgs, blkq_dgs, ("m4_Z_rot_joint_min", "S_struct_res"), primary_key="m4_Z_rot_joint_min"),
        "ResPerm": _make_surg_bundle(gen_dgs, resperm_dgs, ("S_struct_res", "m3_res_Z_align_min"), primary_key="S_struct_res"),
    }
    print(
        f"  [{name}] gen_te={np.mean(gen_accs):.3f} mem_tr={np.mean(mem_tr_accs):.3f} mem_te={np.mean(mem_te_accs):.3f} | "
        f"Mem(prim D_WH={mem_sep['m4_dirichlet_wh']['auroc_signed']:.3f}, rho={mem_sep['res_rho_sum']['auroc_signed']:.3f}, stream={mem_sep['res_stream_energy_ratio']['auroc_signed']:.3f}, S={mem_sep['S_struct_res']['auroc_signed']:.3f}) | "
        f"BlkQ(zr_min={surg['BlkQ']['m4_Z_rot_joint_min']['auroc_signed']:.3f}, S={surg['BlkQ']['S_struct_res']['auroc_signed']:.3f}) "
        f"ResP(S={surg['ResPerm']['S_struct_res']['auroc_signed']:.3f})"
    )
    return {
        "cell": name,
        "d_model": d,
        "d_hidden": d_hidden,
        "n_seeds": n_seeds,
        "n_gen": int(z_tr.shape[0]),
        "n_mem": n_mem,
        "memorizer_type": "random_label_memorizer",
        "optimization_recipe": {
            "steps": steps, "lr": lr, "wd": wd, "batch_size": batch_size,
            "matched_exactly": True,
        },
        "primary_metrics": {
            "mem_separation": "m4_dirichlet_wh",
            "BlkQ": "m4_Z_rot_joint_min",
            "ResPerm": "S_struct_res",
        },
        "gen_test_acc": common.summarize_array(gen_accs),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "mem_test_acc": common.summarize_array(mem_te_accs),
        "mem_separation": mem_sep,
        "surgical_detection": surg,
        "means_gen_vs_mem": {
            k: {
                "gen": float(np.mean([r[k] for r in gen_dgs])),
                "mem": float(np.mean([r[k] for r in mem_dgs])),
            }
            for k in ("m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio", "S_struct_res")
        },
    }


def _v1_partial_label_noise_sweep(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    d: int = 32,
    d_hidden: int = 64,
    noise_levels: Sequence[float] = (0.0, 0.2, 0.4),
    n_seeds: int = 5,
    steps: int = 2000,
    lr: float = 4e-3,
    wd: float = 0.02,
    batch_size: int = 512,
    seed_base: int = 12800,
) -> Dict[str, Any]:
    """Honest test: partial symmetric label noise (0%, 20%, 40%) on FULL dataset & identical recipe."""
    print(f"\n[V1-NoiseSweep] FMNIST_ResMLP_d{d} (FULL N={z_tr.shape[0]}, noise={list(noise_levels)}, {n_seeds} seeds, steps={steps} lr={lr} wd={wd} bs={batch_size})...")
    y_tr_np = y_tr.cpu().numpy()
    by_noise: Dict[str, Any] = {}
    all_noise_x: List[float] = []
    all_dwh: List[float] = []
    all_s: List[float] = []
    all_rho: List[float] = []
    all_stream: List[float] = []
    dgs_by_noise: Dict[float, List[Dict[str, Any]]] = {}

    for nl in noise_levels:
        dgs: List[Dict[str, Any]] = []
        tr_clean_accs, tr_noisy_accs, te_accs = [], [], []
        for s in range(n_seeds):
            rng = np.random.default_rng(seed_base + int(round(nl * 1000)) + s)
            if nl > 0.0:
                y_n_np = y_tr_np.copy()
                flip = rng.random(y_n_np.shape[0]) < nl
                shifts = rng.integers(1, 10, size=int(np.sum(flip)))
                y_n_np[flip] = (y_n_np[flip] + shifts) % 10
                y_n = torch.tensor(y_n_np, dtype=torch.long, device=DEVICE)
            else:
                y_n = y_tr
            m = smr.SmallResMLP(d, d, 10, n_blocks=4, d_hidden=d_hidden, activation="relu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True)
            m = _train_cls_model(m, z_tr, y_n, steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + s)
            tr_clean_accs.append(_eval_cls_acc(m, z_tr, y_tr))
            tr_noisy_accs.append(_eval_cls_acc(m, z_tr, y_n))
            te_accs.append(_eval_cls_acc(m, z_te, y_te))
            dg = smr.diagnose_resmlp(m, n_probes=512, n_rot=10, seed=seed_base + 50 + s, device=DEVICE, dtype="float32")
            dgs.append(dg)
            all_noise_x.append(float(nl))
            all_dwh.append(float(dg["m4_dirichlet_wh"]))
            all_s.append(float(dg["S_struct_res"]))
            all_rho.append(float(dg["res_rho_sum"]))
            all_stream.append(float(dg["res_stream_energy_ratio"]))
        dgs_by_noise[float(nl)] = dgs
        key = f"noise_{int(round(nl * 100))}pct"
        by_noise[key] = {
            "noise_frac": float(nl),
            "train_acc_clean": common.summarize_array(tr_clean_accs),
            "train_acc_noisy": common.summarize_array(tr_noisy_accs),
            "test_acc": common.summarize_array(te_accs),
            "m4_dirichlet_wh": common.summarize_array([r["m4_dirichlet_wh"] for r in dgs]),
            "S_struct_res": common.summarize_array([r["S_struct_res"] for r in dgs]),
            "res_rho_sum": common.summarize_array([r["res_rho_sum"] for r in dgs]),
            "res_stream_energy_ratio": common.summarize_array([r["res_stream_energy_ratio"] for r in dgs]),
        }
        print(
            f"  [{key}] te={np.mean(te_accs):.3f} tr_clean={np.mean(tr_clean_accs):.3f} tr_noisy={np.mean(tr_noisy_accs):.3f} | "
            f"D_WH={np.mean([r['m4_dirichlet_wh'] for r in dgs]):.3f} S_res={np.mean([r['S_struct_res'] for r in dgs]):.3f} "
            f"rho={np.mean([r['res_rho_sum'] for r in dgs]):.3f} stream={np.mean([r['res_stream_energy_ratio'] for r in dgs]):.3f}"
        )

    def _cmp_pair(nl_hi: float) -> Dict[str, Any]:
        d0 = dgs_by_noise[0.0]
        dh = dgs_by_noise[nl_hi]
        specs = (
            ("m4_dirichlet_wh", -1),
            ("S_struct_res", +1),
            ("res_rho_sum", -1),
            ("res_stream_energy_ratio", -1),
        )
        res: Dict[str, Dict[str, Any]] = {}
        for mk, direc in specs:
            v0 = [r[mk] for r in d0]
            vh = [r[mk] for r in dh]
            au = common.auroc_stats(v0, vh, expected_direction=direc)
            pw = common.paired_wilcoxon_stats(v0, vh, direction=direc)
            au["p_paired"] = pw["p_paired"]
            au["win_frac_paired"] = pw["win_frac"]
            res[mk] = au
        return _attach_holm_secondary(res, primary_key="m4_dirichlet_wh", p_field="p_paired")

    cmp_20 = _cmp_pair(0.2)
    cmp_40 = _cmp_pair(0.4)
    spearman = {
        "m4_dirichlet_wh": common.spearman_pair(all_noise_x, all_dwh),
        "S_struct_res": common.spearman_pair(all_noise_x, all_s),
        "res_rho_sum": common.spearman_pair(all_noise_x, all_rho),
        "res_stream_energy_ratio": common.spearman_pair(all_noise_x, all_stream),
    }
    print(
        f"  [Noise 0v40] D_WH(AUC={cmp_40['m4_dirichlet_wh']['auroc_signed']:.3f}, p_pair={cmp_40['m4_dirichlet_wh']['p_paired']:.3f}) "
        f"S_res(AUC={cmp_40['S_struct_res']['auroc_signed']:.3f}) rho(AUC={cmp_40['res_rho_sum']['auroc_signed']:.3f}) "
        f"| Spearman(noise, D_WH)={spearman['m4_dirichlet_wh']['rho']:+.3f} (p={spearman['m4_dirichlet_wh']['p']:.3f})"
    )
    return {
        "dataset": "fashion_mnist_pca32_full_60000",
        "arch": "SmallResMLP_4Blk_d32",
        "n_train": int(z_tr.shape[0]),
        "n_seeds": n_seeds,
        "noise_levels": [float(x) for x in noise_levels],
        "optimization_recipe": {"steps": steps, "lr": lr, "wd": wd, "batch_size": batch_size, "matched_exactly": True},
        "by_noise": by_noise,
        "clean_vs_20pct": cmp_20,
        "clean_vs_40pct": cmp_40,
        "spearman_vs_noise_rate": spearman,
    }


def _v1_vit_cell(
    name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    img_size: int,
    patch_size: int,
    in_chans: int,
    d_model: int = 32,
    n_heads: int = 2,
    n_layers: int = 2,
    d_ff: int = 64,
    n_seeds: int = 8,
    n_mem: int = 1500,
    steps: int = 2400,
    lr: float = 3e-3,
    wd: float = 0.02,
    batch_size: int = 256,
    diag_n_probes: int = 128,
    diag_n_rot: int = 4,
    seed_base: int = 14000,
) -> Dict[str, Any]:
    assert n_mem >= batch_size, "n_mem must be >= batch_size for exact matched batch_size"
    n_patches = (img_size // patch_size) ** 2
    in_flat = n_patches * in_chans * patch_size * patch_size
    print(
        f"\n[V1-ViT] {name} (img={img_size}, p={patch_size}, T={n_patches}, d_flat={in_flat}, n_probes={diag_n_probes}, "
        f"n_rot={diag_n_rot}, N={n_seeds}, n_mem={n_mem}, matched steps={steps} lr={lr} wd={wd} bs={batch_size})..."
    )
    rng = np.random.default_rng(seed_base + 500)
    idx_m = torch.tensor(rng.choice(x_tr.shape[0], size=n_mem, replace=False), device=DEVICE)
    x_mem = x_tr[idx_m]

    gen_accs, mem_tr_accs, mem_te_accs = [], [], []
    gen_dgs, mem_dgs = [], []
    brk: Dict[str, List[Dict[str, Any]]] = {"HeadQK": [], "HeadVO": [], "FFN_Pi": [], "FFN_Q": []}

    for s in range(n_seeds):
        t_s = time.time()
        y_mem = torch.tensor(rng.integers(0, 10, size=n_mem), dtype=torch.long, device=DEVICE)
        mg = smr.SmallViT(img_size=img_size, patch_size=patch_size, in_chans=in_chans, n_classes=10,
                          d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                          activation="gelu", bias=False, eps=1e-10, norm_affine=True, pool="mean", use_final_norm=True)
        mm = smr.SmallViT(img_size=img_size, patch_size=patch_size, in_chans=in_chans, n_classes=10,
                          d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                          activation="gelu", bias=False, eps=1e-10, norm_affine=True, pool="mean", use_final_norm=True)
        mg = _train_cls_model(mg, x_tr, y_tr, steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + s)
        mm = _train_cls_model(mm, x_mem, y_mem, steps=steps, lr=lr, wd=wd, batch_size=batch_size, seed=seed_base + 100 + s)

        ga = _eval_cls_acc(mg, x_te, y_te, bs=512)
        mta = _eval_cls_acc(mm, x_mem, y_mem, bs=512)
        mte = _eval_cls_acc(mm, x_te, y_te, bs=512)
        gen_accs.append(ga)
        mem_tr_accs.append(mta)
        mem_te_accs.append(mte)

        di = smr.diagnose_transformer(mg, seq_len=n_patches, n_probes=diag_n_probes, n_rot=diag_n_rot, seed=seed_base + s, compute_m4=True, device=DEVICE, dtype="float32")
        dm = smr.diagnose_transformer(mm, seq_len=n_patches, n_probes=diag_n_probes, n_rot=diag_n_rot, seed=seed_base + 100 + s, compute_m4=True, device=DEVICE, dtype="float32")
        gen_dgs.append(di)
        mem_dgs.append(dm)

        raw = mg.extract_weight_blocks()
        d_qk, _ = smr.apply_attention_broken_permutation(raw, 0, 0, circuit="qk", seed=seed_base + 200 + s)
        m_qk = copy.deepcopy(mg)
        m_qk.load_weight_blocks(d_qk)
        brk["HeadQK"].append(smr.diagnose_transformer(m_qk, seq_len=n_patches, n_probes=diag_n_probes, n_rot=0, seed=seed_base + s, compute_m4=True, device=DEVICE, dtype="float32"))

        d_vo, _ = smr.apply_attention_broken_permutation(raw, 0, 0, circuit="vo", seed=seed_base + 300 + s)
        m_vo = copy.deepcopy(mg)
        m_vo.load_weight_blocks(d_vo)
        brk["HeadVO"].append(smr.diagnose_transformer(m_vo, seq_len=n_patches, n_probes=diag_n_probes, n_rot=0, seed=seed_base + s, compute_m4=True, device=DEVICE, dtype="float32"))

        d_fp = copy.deepcopy(raw)
        d_fp["blocks"][0]["W_ff2"] = d_fp["blocks"][0]["W_ff2"][:, rng.permutation(d_ff)]
        m_fp = copy.deepcopy(mg)
        m_fp.load_weight_blocks(d_fp)
        brk["FFN_Pi"].append(smr.diagnose_transformer(m_fp, seq_len=n_patches, n_probes=diag_n_probes, n_rot=0, seed=seed_base + s, compute_m4=False, device=DEVICE, dtype="float32"))

        d_fq = copy.deepcopy(raw)
        qf = common.sample_haar_ortho_np(d_ff, rng)
        d_fq["blocks"][0]["W_ff1"] = qf @ d_fq["blocks"][0]["W_ff1"]
        d_fq["blocks"][0]["W_ff2"] = d_fq["blocks"][0]["W_ff2"] @ qf.T
        m_fq = copy.deepcopy(mg)
        m_fq.load_weight_blocks(d_fq)
        brk["FFN_Q"].append(smr.diagnose_transformer(m_fq, seq_len=n_patches, n_probes=diag_n_probes, n_rot=diag_n_rot, seed=seed_base + s, compute_m4=True, device=DEVICE, dtype="float32"))

        if s == 0 or s == n_seeds - 1:
            print(f"    seed {s}: gen_te={ga:.3f} mem_tr={mta:.3f} D_WH(g/m)={di['m4_dirichlet_wh']:.2f}/{dm['m4_dirichlet_wh']:.2f} ({time.time() - t_s:.1f}s)")

    mem_sep = _attach_holm_secondary(
        {
            "m4_dirichlet_wh": common.auroc_stats([r["m4_dirichlet_wh"] for r in gen_dgs], [r["m4_dirichlet_wh"] for r in mem_dgs], expected_direction=-1),
            "res_rho_tot_sum": common.auroc_stats([r["res_rho_tot_sum"] for r in gen_dgs], [r["res_rho_tot_sum"] for r in mem_dgs], expected_direction=-1),
            "res_stream_energy_ratio": common.auroc_stats([r["res_stream_energy_ratio"] for r in gen_dgs], [r["res_stream_energy_ratio"] for r in mem_dgs], expected_direction=-1),
            "attn_qk_s4_min": common.auroc_stats([r["attn_qk_s4_min"] for r in gen_dgs], [r["attn_qk_s4_min"] for r in mem_dgs], expected_direction=-1),
            "S_struct_trf": common.auroc_stats([r["S_struct_trf"] for r in gen_dgs], [r["S_struct_trf"] for r in mem_dgs], expected_direction=+1),
        },
        primary_key="m4_dirichlet_wh",
    )
    surg = {
        "HeadQK": _make_surg_bundle(gen_dgs, brk["HeadQK"], ("attn_qk_E_min", "attn_qk_s4_min", "attn_head_sharp_min", "attn_qk_fro_rel_min"), primary_key="attn_qk_E_min"),
        "HeadVO": _make_surg_bundle(gen_dgs, brk["HeadVO"], ("attn_vo_E_min", "attn_vo_s4_min", "attn_head_out_energy_min", "attn_vo_fro_rel_min"), primary_key="attn_vo_E_min"),
        "FFN_Pi": _make_surg_bundle(gen_dgs, brk["FFN_Pi"], ("ffn_m3_Z_align_min",), primary_key="ffn_m3_Z_align_min"),
        "FFN_Q": _make_surg_bundle(gen_dgs, brk["FFN_Q"], ("m4_Z_rot_joint_min", "l1_ffn_Z_rot_joint", "S_struct_trf"), primary_key="m4_Z_rot_joint_min"),
    }
    print(
        f"  [{name}] gen_te={np.mean(gen_accs):.3f} mem_tr={np.mean(mem_tr_accs):.3f} | "
        f"Mem(prim D_WH={mem_sep['m4_dirichlet_wh']['auroc_signed']:.3f}, rho={mem_sep['res_rho_tot_sum']['auroc_signed']:.3f}, qk_s4={mem_sep['attn_qk_s4_min']['auroc_signed']:.3f}, S={mem_sep['S_struct_trf']['auroc_signed']:.3f}) | "
        f"QK(E={surg['HeadQK']['attn_qk_E_min']['auroc_signed']:.3f}) VO(E={surg['HeadVO']['attn_vo_E_min']['auroc_signed']:.3f}) "
        f"FFN_Pi={surg['FFN_Pi']['ffn_m3_Z_align_min']['auroc_signed']:.3f} "
        f"FFN_Q(zr_min={surg['FFN_Q']['m4_Z_rot_joint_min']['auroc_signed']:.3f}, l1={surg['FFN_Q']['l1_ffn_Z_rot_joint']['auroc_signed']:.3f}, S={surg['FFN_Q']['S_struct_trf']['auroc_signed']:.3f})"
    )
    return {
        "cell": name,
        "img_size": img_size,
        "patch_size": patch_size,
        "n_patches": n_patches,
        "input_flat_dim": in_flat,
        "diag_n_probes": diag_n_probes,
        "diag_n_rot": diag_n_rot,
        "probe_to_dim_ratio": float(diag_n_probes / in_flat),
        "d_model": d_model,
        "n_seeds": n_seeds,
        "n_gen": int(x_tr.shape[0]),
        "n_mem": n_mem,
        "memorizer_type": "random_label_memorizer",
        "optimization_recipe": {
            "steps": steps, "lr": lr, "wd": wd, "batch_size": batch_size,
            "matched_exactly": True,
        },
        "primary_metrics": {
            "mem_separation": "m4_dirichlet_wh",
            "HeadQK": "attn_qk_E_min",
            "HeadVO": "attn_vo_E_min",
            "FFN_Pi": "ffn_m3_Z_align_min",
            "FFN_Q": "m4_Z_rot_joint_min",
        },
        "gen_test_acc": common.summarize_array(gen_accs),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "mem_test_acc": common.summarize_array(mem_te_accs),
        "mem_separation": mem_sep,
        "surgical_detection": surg,
        "means_gen_vs_mem": {
            k: {
                "gen": float(np.mean([r[k] for r in gen_dgs])),
                "mem": float(np.mean([r[k] for r in mem_dgs])),
            }
            for k in ("m4_dirichlet_wh", "res_rho_tot_sum", "res_stream_energy_ratio", "attn_qk_s4_min", "S_struct_trf")
        },
    }


def _v1_fmnist_superclass_transfer(
    z_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    z_te_np: np.ndarray,
    y_te_np: np.ndarray,
    n_seeds: int = 10,
    seed_base: int = 16000,
) -> Dict[str, Any]:
    """V1-C: 100% Class- and Image-Disjoint Fashion-MNIST Superclass Transfer."""
    print(f"\n[V1-C] Disjoint Fashion-MNIST Superclass Transfer (src={{0,1,2,4}} -> unseen tgt={{3:Dress, 6:Shirt}}, N={n_seeds}, d=32, 4L ReLU)...")
    d = 32
    src_classes = (0, 1, 2, 4)  # T-shirt(0), Trouser(1), Pullover(2), Coat(4)
    tgt_classes = (3, 6)        # Strictly unseen Dress(3) vs Shirt(6)
    fw_classes = (5, 7)         # Orthogonal Footwear control: Sandal(5) vs Sneaker(7)

    # Hard disjointness guarantees (zero class overlap AND zero training-image overlap!)
    assert set(src_classes).isdisjoint(set(tgt_classes)), "Source/target class overlap!"
    assert set(fw_classes).isdisjoint(set(src_classes)), "Footwear/source class overlap!"
    assert set(fw_classes).isdisjoint(set(tgt_classes)), "Footwear/target class overlap!"

    src_idx = np.where(np.isin(y_tr_np, src_classes))[0]
    fw_idx = np.where(np.isin(y_tr_np, fw_classes))[0]
    b3_tr_idx = np.where(np.isin(y_tr_np, tgt_classes))[0]
    b3_te_mask = np.isin(y_te_np, tgt_classes)

    assert set(src_idx.tolist()).isdisjoint(set(b3_tr_idx.tolist())), "Source/target image overlap!"
    assert set(fw_idx.tolist()).isdisjoint(set(b3_tr_idx.tolist())), "Footwear/target image overlap!"

    x_src = torch.tensor(z_tr_np[src_idx], dtype=torch.float32, device=DEVICE)
    y_s_raw = y_tr_np[src_idx]
    # Orthogonal balanced binary tasks on {0, 1, 2, 4}:
    #   B1: {0:T-shirt, 2:Pullover} vs {1:Trouser, 4:Coat}
    #   B2: {0:T-shirt, 1:Trouser} vs {2:Pullover, 4:Coat}
    b1_src = torch.tensor(np.isin(y_s_raw, [1, 4]).astype(np.float32), device=DEVICE)
    b2_src = torch.tensor(np.isin(y_s_raw, [2, 4]).astype(np.float32), device=DEVICE)
    y_src_2 = torch.stack([b1_src, b2_src], dim=1)

    x_fw = torch.tensor(z_tr_np[fw_idx], dtype=torch.float32, device=DEVICE)
    y_fw = torch.tensor((y_tr_np[fw_idx] == 7).astype(np.float32), device=DEVICE)

    x_b3_pool = torch.tensor(z_tr_np[b3_tr_idx], dtype=torch.float32, device=DEVICE)
    y_b3_pool = torch.tensor((y_tr_np[b3_tr_idx] == 6).astype(np.float32), device=DEVICE)
    x_b3_te = torch.tensor(z_te_np[b3_te_mask], dtype=torch.float32, device=DEVICE)
    y_b3_te = torch.tensor((y_te_np[b3_te_mask] == 6).astype(np.float32), device=DEVICE)

    primary_arm = "PurifyCore_k2"
    purify_arms = ("Layer1_Only", "PurifyCore_k2", "PurifyCore_All")
    arms_b3 = {a: [] for a in ("Scratch", "Memorizer", *purify_arms)}
    arms_shuf = {a: [] for a in ("Scratch", "Memorizer", *purify_arms)}
    z_same_l1, z_orth_l1, z_mem_l1 = [], [], []
    k_same, k_orth, k_mem = [], [], []
    max_norm_diff = 0.0

    for s in range(n_seeds):
        rng = np.random.default_rng(seed_base + s)

        def _fit_bin(x_d: torch.Tensor, y_d: torch.Tensor, out_d: int, sd: int, steps: int = 1800) -> smr.SmallMLP:
            torch.manual_seed(sd)
            m = smr.SmallMLP([d, d, d, d, out_d], activation="relu", bias=False).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)
            n_d = x_d.shape[0]
            bs = min(512, n_d)
            for _ in range(steps):
                idx = torch.randint(0, n_d, (bs,), device=DEVICE)
                yb = y_d[idx].unsqueeze(-1) if y_d.ndim == 1 else y_d[idx]
                loss = F.binary_cross_entropy_with_logits(m(x_d[idx]), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            m.eval()
            return m

        m_pc = _fit_bin(x_src, y_src_2, 2, seed_base + 100 + s)
        m_b1 = _fit_bin(x_src, b1_src, 1, seed_base + 200 + s)
        m_b2 = _fit_bin(x_src, b2_src, 1, seed_base + 300 + s)
        m_fw = _fit_bin(x_fw, y_fw, 1, seed_base + 400 + s)

        idx_m = torch.tensor(rng.choice(x_src.shape[0], size=800, replace=False), device=DEVICE)
        y_m = torch.tensor(rng.integers(0, 2, size=800), dtype=torch.float32, device=DEVICE)
        m_mem = _fit_bin(x_src[idx_m], y_m, 1, seed_base + 500 + s, steps=1800)

        ck_s = smr.compute_probe_cka_overlap(m_b1, m_b2, activation="relu", n_probes=1024, n_null=24, seed=seed_base + 600 + s, retain_frac=0.50, device=DEVICE)
        ck_o = smr.compute_probe_cka_overlap(m_b1, m_fw, activation="relu", n_probes=1024, n_null=24, seed=seed_base + 610 + s, retain_frac=0.50, device=DEVICE)
        ck_m = smr.compute_probe_cka_overlap(m_b1, m_mem, activation="relu", n_probes=1024, n_null=24, seed=seed_base + 620 + s, retain_frac=0.50, device=DEVICE)
        z_same_l1.append(ck_s["z_core_per_layer"][0])
        z_orth_l1.append(ck_o["z_core_per_layer"][0])
        z_mem_l1.append(ck_m["z_core_per_layer"][0])
        k_same.append(int(ck_s["k_star_pred"]))
        k_orth.append(int(ck_o["k_star_pred"]))
        k_mem.append(int(ck_m["k_star_pred"]))

        # Few-shot target split (balanced 32 unseen images: 16 Shirt(6), 16 Dress(3))
        i_pos = np.where((y_b3_pool.cpu().numpy() > 0.5))[0]
        i_neg = np.where((y_b3_pool.cpu().numpy() < 0.5))[0]
        few_idx = np.concatenate([rng.choice(i_pos, 16, replace=False), rng.choice(i_neg, 16, replace=False)])
        rng.shuffle(few_idx)
        xf = x_b3_pool[torch.tensor(few_idx, device=DEVICE)]
        yf = y_b3_pool[torch.tensor(few_idx, device=DEVICE)]
        yf_shuf = torch.tensor(rng.permutation(yf.cpu().numpy()), device=DEVICE)
        y_te_shuf = torch.tensor(rng.permutation(y_b3_te.cpu().numpy()), device=DEVICE)

        torch.manual_seed(seed_base + 700 + s)
        m_ref = smr.SmallMLP([d, d, d, d, 1], activation="relu", bias=False).to(DEVICE)
        with torch.no_grad():
            for lin in m_ref.linears:
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
                cur = float(torch.linalg.norm(lin.weight.double()).item())
                lin.weight.mul_(math.sqrt(2.0 * float(lin.weight.shape[0])) / cur)

        w_pc, _ = m_pc.extract_weights()
        m_pc1 = smr.SmallMLP([d, d, d, d, 1], activation="relu", bias=False).to(DEVICE)
        w_hd = np.random.default_rng(seed_base + 800 + s).standard_normal((1, d)) * math.sqrt(2.0 / d)
        m_pc1.load_weights([w.cpu().double().numpy() for w in w_pc[:-1]] + [w_hd])

        configs = [
            ("Scratch", m_pc1, 0),
            ("Memorizer", m_mem, 3),
            ("Layer1_Only", m_pc1, 1),
            ("PurifyCore_k2", m_pc1, 2),
            ("PurifyCore_All", m_pc1, 3),
        ]
        for arm_name, src_m, k_keep in configs:
            for dst_dict, y_few_arm, y_te_arm in ((arms_b3, yf, y_b3_te), (arms_shuf, yf_shuf, y_te_shuf)):
                m_init = smr.apply_layer_k_reset(src_m, k=k_keep, match_kaiming_norm=True, seed=seed_base + 900 + s, inplace=False).to(DEVICE)
                nm = smr.match_all_parameter_norms(m_init, m_ref, include_biases=False, include_norms=False, inplace=True)
                assert nm["max_rel_diff"] < 1e-6, f"Norm match failed: {nm['max_rel_diff']}"
                max_norm_diff = max(max_norm_diff, nm["max_rel_diff"])
                opt = torch.optim.AdamW(m_init.parameters(), lr=4e-3, weight_decay=0.02)
                for _ in range(250):
                    loss = F.binary_cross_entropy_with_logits(m_init(xf).squeeze(-1), y_few_arm)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                m_init.eval()
                with torch.no_grad():
                    acc = float(((m_init(x_b3_te).squeeze(-1) > 0.0).float() == y_te_arm).float().mean().item())
                dst_dict[arm_name].append(acc)

    vs_scr_all = {a: common.paired_test(arms_b3[a], arms_b3["Scratch"]) for a in purify_arms}
    vs_mem_all = {a: common.paired_test(arms_b3[a], arms_b3["Memorizer"]) for a in purify_arms}
    bonf_scr = {a: (None if v["wilcoxon_p"] is None else float(min(1.0, 3.0 * v["wilcoxon_p"]))) for a, v in vs_scr_all.items()}
    holm_scr = common.holm_bonferroni({a: v["wilcoxon_p"] for a, v in vs_scr_all.items()})
    bonf_mem = {a: (None if v["wilcoxon_p"] is None else float(min(1.0, 3.0 * v["wilcoxon_p"]))) for a, v in vs_mem_all.items()}
    for a in purify_arms:
        vs_scr_all[a]["bonferroni_p_3arms"] = bonf_scr[a]
        vs_scr_all[a]["holm_p_3arms"] = holm_scr[a]
        vs_mem_all[a]["bonferroni_p_3arms"] = bonf_mem[a]

    prim_vs_scr = vs_scr_all[primary_arm]
    prim_vs_mem = vs_mem_all[primary_arm]
    shuf_gain = float(np.mean(arms_shuf[primary_arm]) - 0.5)
    print(
        f"  [Disjoint FMNIST Transfer] B3(Shirt 6 vs Dress 3): "
        + " ".join(f"{a}={np.mean(arms_b3[a]):.3f}" for a in arms_b3)
        + f" | prim({primary_arm})-Scr={prim_vs_scr['diff_mean']:+.3f} (p={prim_vs_scr['wilcoxon_p']:.2e}, bonf={prim_vs_scr['bonferroni_p_3arms']:.2e}) | shuf_gain={shuf_gain:+.3f}"
    )
    print(
        f"    Probe-CKA Z(1): Same(B1,B2)={np.mean(z_same_l1):.2f} vs Footwear={np.mean(z_orth_l1):.2f} vs Mem={np.mean(z_mem_l1):.2f} "
        f"| k*same={k_same} k*fw={k_orth} k*mem={k_mem}"
    )
    return {
        "n_seeds": n_seeds,
        "source_classes": list(src_classes),
        "target_classes": list(tgt_classes),
        "footwear_control_classes": list(fw_classes),
        "source_task_B1": "{0:T-shirt, 2:Pullover} vs {1:Trouser, 4:Coat}",
        "source_task_B2": "{0:T-shirt, 1:Trouser} vs {2:Pullover, 4:Coat}",
        "target_task_B3": "{6:Shirt} vs {3:Dress}",
        "classes_strictly_disjoint": True,
        "train_images_strictly_disjoint": True,
        "n_src_train_images": int(src_idx.size),
        "n_tgt_train_pool_images": int(b3_tr_idx.size),
        "primary_arm": primary_arm,
        "norm_match_max_rel_diff": max_norm_diff,
        "arms_B3": {a: common.summarize_array(v) for a, v in arms_b3.items()},
        "arms_B3_shuffled": {a: common.summarize_array(v) for a, v in arms_shuf.items()},
        "all_arms_vs_scratch": vs_scr_all,
        "all_arms_vs_memorizer": vs_mem_all,
        "primary_vs_scratch": prim_vs_scr,
        "primary_vs_memorizer": prim_vs_mem,
        "shuffled_gain_vs_chance": shuf_gain,
        "probe_cka": {
            "Z1_same_mean": float(np.mean(z_same_l1)),
            "Z1_footwear_mean": float(np.mean(z_orth_l1)),
            "Z1_mem_mean": float(np.mean(z_mem_l1)),
            "k_star_same": k_same,
            "k_star_footwear": k_orth,
            "k_star_mem": k_mem,
        },
    }


def run_v1(fm: Dict[str, Any], cf: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    fm_p32 = ds.fit_pca_features(fm["X_train"], fm["X_test"], n_components=32)
    cf_p64 = ds.fit_pca_features(cf["X_train"], cf["X_test"], n_components=64)

    fm_ztr32 = torch.tensor(fm_p32["Z_train"], device=DEVICE)
    fm_zte32 = torch.tensor(fm_p32["Z_test"], device=DEVICE)
    fm_ytr = torch.tensor(fm["y_train"], dtype=torch.long, device=DEVICE)
    fm_yte = torch.tensor(fm["y_test"], dtype=torch.long, device=DEVICE)
    fm_xtr = torch.tensor(fm["X_train"], device=DEVICE)
    fm_xte = torch.tensor(fm["X_test"], device=DEVICE)

    cf_ztr64 = torch.tensor(cf_p64["Z_train"], device=DEVICE)
    cf_zte64 = torch.tensor(cf_p64["Z_test"], device=DEVICE)
    cf_ytr = torch.tensor(cf["y_train"], dtype=torch.long, device=DEVICE)
    cf_yte = torch.tensor(cf["y_test"], dtype=torch.long, device=DEVICE)
    cf_xtr = torch.tensor(cf["X_train"], device=DEVICE)
    cf_xte = torch.tensor(cf["X_test"], device=DEVICE)

    fm_mlp = _v1_mlp_cell("FMNIST_MLP_d32", fm_ztr32, fm_ytr, fm_zte32, fm_yte, d=32, n_seeds=10, n_mem=1000, steps=2800, lr=4e-3, wd=0.02, batch_size=512, seed_base=10000)
    fm_res = _v1_resmlp_cell("FMNIST_ResMLP_d32", fm_ztr32, fm_ytr, fm_zte32, fm_yte, d=32, d_hidden=64, n_seeds=10, n_mem=2000, steps=2000, lr=4e-3, wd=0.02, batch_size=512, seed_base=11000)
    fm_vit = _v1_vit_cell("FMNIST_ViT_d32", fm_xtr, fm_ytr, fm_xte, fm_yte, img_size=28, patch_size=4, in_chans=1, d_model=32, n_heads=2, n_layers=2, d_ff=64, n_seeds=8, n_mem=1500, steps=2200, lr=3e-3, wd=0.02, batch_size=256, diag_n_probes=128, diag_n_rot=8, seed_base=12000)

    cf_mlp = _v1_mlp_cell("CIFAR10_MLP_d64", cf_ztr64, cf_ytr, cf_zte64, cf_yte, d=64, n_seeds=10, n_mem=2000, steps=2800, lr=4e-3, wd=0.02, batch_size=512, seed_base=13000)
    cf_res = _v1_resmlp_cell("CIFAR10_ResMLP_d64", cf_ztr64, cf_ytr, cf_zte64, cf_yte, d=64, d_hidden=64, n_seeds=10, n_mem=2000, steps=2000, lr=4e-3, wd=0.02, batch_size=512, seed_base=14000)
    cf_vit = _v1_vit_cell("CIFAR10_ViT_d32", cf_xtr, cf_ytr, cf_xte, cf_yte, img_size=32, patch_size=4, in_chans=3, d_model=32, n_heads=2, n_layers=2, d_ff=64, n_seeds=8, n_mem=1500, steps=2400, lr=3e-3, wd=0.02, batch_size=256, diag_n_probes=128, diag_n_rot=4, seed_base=15000)

    noise_sweep = _v1_partial_label_noise_sweep(fm_ztr32, fm_ytr, fm_zte32, fm_yte, d=32, d_hidden=64, noise_levels=(0.0, 0.2, 0.4), n_seeds=5, steps=2000, lr=4e-3, wd=0.02, batch_size=512, seed_base=12800)
    fm_tr = _v1_fmnist_superclass_transfer(fm_p32["Z_train"], fm["y_train"], fm_p32["Z_test"], fm["y_test"], n_seeds=10, seed_base=16000)

    # STRICT single pre-declared primary metric gates (ZERO best-of-k!)
    mem_cell_primary = {
        "FMNIST_MLP": fm_mlp["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
        "FMNIST_ResMLP": fm_res["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
        "FMNIST_ViT": fm_vit["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
        "CIFAR10_MLP": cf_mlp["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
        "CIFAR10_ResMLP": cf_res["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
        "CIFAR10_ViT": cf_vit["mem_separation"]["m4_dirichlet_wh"]["auroc_signed"],
    }
    mem_ok = all(v >= 0.85 for v in mem_cell_primary.values())
    mem_kill = sum(1 for v in mem_cell_primary.values() if v < 0.70) >= 2

    surg_ok_mlp = all(
        c["surgical_detection"]["Pi_1"]["m3_Z_align_min"]["auroc_signed"] >= 0.85
        and c["surgical_detection"]["Q_1"]["m4_l1_Z_rot_joint"]["auroc_signed"] >= 0.85
        for c in (fm_mlp, cf_mlp)
    )
    surg_ok_resmlp = all(
        c["surgical_detection"]["BlkQ"]["m4_Z_rot_joint_min"]["auroc_signed"] >= 0.85
        and c["surgical_detection"]["ResPerm"]["S_struct_res"]["auroc_signed"] >= 0.85
        for c in (fm_res, cf_res)
    )
    surg_ok_vit = all(
        c["surgical_detection"]["HeadQK"]["attn_qk_E_min"]["auroc_signed"] >= 0.85
        and c["surgical_detection"]["HeadVO"]["attn_vo_E_min"]["auroc_signed"] >= 0.85
        and c["surgical_detection"]["FFN_Pi"]["ffn_m3_Z_align_min"]["auroc_signed"] >= 0.85
        and c["surgical_detection"]["FFN_Q"]["m4_Z_rot_joint_min"]["auroc_signed"] >= 0.85
        for c in (fm_vit, cf_vit)
    )
    surg_kill = (
        any(c["surgical_detection"]["Pi_1"]["m3_Z_align_min"]["auroc_signed"] < 0.70 for c in (fm_mlp, cf_mlp))
        or any(c["surgical_detection"]["HeadVO"]["attn_vo_E_min"]["auroc_signed"] < 0.70 for c in (fm_vit, cf_vit))
    )
    tr_ok = (
        fm_tr["primary_vs_scratch"]["diff_mean"] >= 0.03
        and fm_tr["primary_vs_scratch"]["wilcoxon_p"] < 0.01
        and abs(fm_tr["shuffled_gain_vs_chance"]) < 0.02
    )

    if mem_kill or surg_kill:
        verdict = "REFUTED"
    elif mem_ok and surg_ok_mlp and surg_ok_resmlp and surg_ok_vit and tr_ok:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"\n[V1 Real Vision] Verdict={verdict} (mem_ok={mem_ok}, mlp={surg_ok_mlp}, res={surg_ok_resmlp}, vit={surg_ok_vit}, tr={tr_ok}, {time.time() - t0:.1f}s)")
    return {
        "criterion": "V1",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "memorizer_type": "random_label_memorizer",
        "optimization_matched_all_cells": True,
        "pca_explained_variance": {
            "fmnist_pca32": fm_p32["explained_variance_ratio"],
            "cifar10_pca64": cf_p64["explained_variance_ratio"],
        },
        "FMNIST_MLP_d32": fm_mlp,
        "FMNIST_ResMLP_d32": fm_res,
        "FMNIST_ViT_d32": fm_vit,
        "CIFAR10_MLP_d64": cf_mlp,
        "CIFAR10_ResMLP_d64": cf_res,
        "CIFAR10_ViT_d32": cf_vit,
        "v1_partial_label_noise_sweep": noise_sweep,
        "FMNIST_superclass_transfer": fm_tr,
        "gate_checks": {
            "mem_cell_primary_D_WH": mem_cell_primary,
            "mem_ok": mem_ok,
            "mem_kill": mem_kill,
            "surg_ok_mlp": surg_ok_mlp,
            "surg_ok_resmlp": surg_ok_resmlp,
            "surg_ok_vit": surg_ok_vit,
            "surg_kill": surg_kill,
            "transfer_ok": tr_ok,
        },
    }


# ---------------------------------------------------------------------------
# V3: Real LoRA Adapters (r in {8, 16, 32}, Theorem 3f)
# ---------------------------------------------------------------------------

def _raw_lora_factor_diff(model_a: nn.Module, model_b: nn.Module) -> float:
    pa = smr.extract_lora_pairs(model_a)
    pb = smr.extract_lora_pairs(model_b)
    diffs = []
    for a, b in zip(pa, pb):
        ra = float(np.linalg.norm(a["B"]) / max(np.linalg.norm(a["A"]), 1e-30))
        rb = float(np.linalg.norm(b["B"]) / max(np.linalg.norm(b["A"]), 1e-30))
        diffs.append(abs(ra - rb))
    return float(max(diffs)) if diffs else 0.0


def _lora_gl_invariance_check(model: nn.Module, cond_scale: float = 1e3, seed: int = 0) -> Tuple[float, float]:
    """Floating-point check of GL(r) invariance (true by construction on DeltaW=BA)."""
    da = smr.diagnose_lora_model(model)
    m_g = copy.deepcopy(model)
    idx = 0
    for mod in m_g.modules():
        if isinstance(mod, smr.LoRALinear):
            bn, an, _ = smr.apply_lora_gl_gauge(mod.lora_B.detach(), mod.lora_A.detach(), seed=seed + idx, cond_scale=cond_scale)
            with torch.no_grad():
                mod.lora_B.copy_(torch.tensor(bn, device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.lora_A.copy_(torch.tensor(an, device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            idx += 1
    db = smr.diagnose_lora_model(m_g)
    keys = ("kappa2_mean", "delta_kappa2_null_mean", "PR_ratio_mean", "norm_ratio_mean", "spectral_ratio_mean", "cos_base_mean", "Z_base_mean", "lora_cross_Z_comp_mean")
    inv_diff = max(
        abs(da[k] - db[k]) for k in keys if da.get(k) is not None and db.get(k) is not None
    )
    raw_diff = _raw_lora_factor_diff(model, m_g)
    return float(inv_diff), float(raw_diff)


def _train_lora_cls(
    backbone: nn.Module,
    rank: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seed: int,
    target_names: Sequence[str],
    binary_out: bool = False,
) -> nn.Module:
    torch.manual_seed(seed)
    m = copy.deepcopy(backbone).to(DEVICE)
    smr.attach_lora_to_model(m, rank=rank, alpha=2.0 * rank, target_names=target_names, freeze_base=True)
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    n_tr = x_tr.shape[0]
    bs = min(batch_size, n_tr)
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (bs,), device=DEVICE) if bs < n_tr else torch.arange(n_tr, device=DEVICE)
        logits = m(x_tr[idx])
        if binary_out:
            loss = F.binary_cross_entropy_with_logits(logits[:, 0] - logits[:, 1], y_tr[idx].float())
        else:
            loss = F.cross_entropy(logits, y_tr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    return m


def _make_gaussian_null_lora(backbone: nn.Module, rank: int, target_names: Sequence[str], ref_lora: nn.Module, seed: int) -> nn.Module:
    """Analytical Thm 3f null sanity check: iid Gaussian B, A matching ref Frobenius norm."""
    torch.manual_seed(seed)
    m = copy.deepcopy(backbone).to(DEVICE)
    smr.attach_lora_to_model(m, rank=rank, alpha=2.0 * rank, target_names=target_names, freeze_base=True)
    ref_pairs = smr.extract_lora_pairs(ref_lora)
    idx = 0
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, smr.LoRALinear):
                target_fro = float(ref_pairs[idx]["fro_DeltaW"]) if "fro_DeltaW" in ref_pairs[idx] else float(np.linalg.norm(ref_pairs[idx]["DeltaW"]))
                nn.init.normal_(mod.lora_A, 0.0, 1.0)
                nn.init.normal_(mod.lora_B, 0.0, 1.0)
                cur = float(torch.linalg.norm(mod.delta_weight().double()).item())
                if cur > 1e-12:
                    sc = math.sqrt(max(target_fro, 1e-6) / cur)
                    mod.lora_A.mul_(sc)
                    mod.lora_B.mul_(sc)
                idx += 1
    m.eval()
    return m


def _sample_haar_stiefel_np(rows: int, cols: int, rng: np.random.Generator) -> np.ndarray:
    """Sample Haar-uniform orthonormal columns of shape (rows, cols) with rows >= cols."""
    z = rng.standard_normal((rows, cols))
    q, r = np.linalg.qr(z, mode="reduced")
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return q * sgn[None, :]


def _make_spectral_surrogate_lora(backbone: nn.Module, rank: int, target_names: Sequence[str], ref_lora: nn.Module, seed: int) -> nn.Module:
    """Rank-matched spectral surrogate U_rand diag(S) V_rand^T of ref_lora.

    Preserves EXACT singular values, kappa2, AND eta_F of every Healthy adapter
    while destroying base-weight alignment and cross-layer composition alignment.
    """
    m = copy.deepcopy(backbone).to(DEVICE)
    smr.attach_lora_to_model(m, rank=rank, alpha=2.0 * rank, target_names=target_names, freeze_base=True)
    ref_pairs = smr.extract_lora_pairs(ref_lora)
    rng = np.random.default_rng(seed)
    idx = 0
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, smr.LoRALinear):
                dw_ref = np.asarray(ref_pairs[idx]["DeltaW"], dtype=np.float64)
                d_out, d_in = dw_ref.shape
                u_s, s_vals, vt_s = np.linalg.svd(dw_ref, full_matrices=False)
                r_eff = int(mod.lora_A.shape[0])
                sv = np.zeros(r_eff, dtype=np.float64)
                sv[:min(r_eff, s_vals.size)] = s_vals[:min(r_eff, s_vals.size)]
                u_rand = _sample_haar_stiefel_np(d_out, r_eff, rng)
                v_rand = _sample_haar_stiefel_np(d_in, r_eff, rng)
                scale = float(mod.scaling) if float(mod.scaling) > 1e-12 else 1.0
                sq = np.sqrt(np.maximum(sv / scale, 0.0))
                b_new = u_rand * sq[None, :]
                a_new = sq[:, None] * v_rand.T
                mod.lora_B.copy_(torch.tensor(b_new, device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                mod.lora_A.copy_(torch.tensor(a_new, device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                idx += 1
    m.eval()
    return m


def _sample_lm_batch(ids: torch.Tensor, batch_size: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = ids.shape[0] - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), device=ids.device)
    offsets = torch.arange(seq_len, device=ids.device)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    return ids[idx], ids[idx + 1]


def _eval_lm_loss_acc(model: smr.SmallCharGPT, ids: torch.Tensor, seq_len: int, bs: int = 128, n_batches: int = 4, seed: int = 999) -> Tuple[float, float]:
    model.eval()
    g = torch.Generator(device=ids.device)
    g.manual_seed(seed)
    max_start = ids.shape[0] - seq_len - 1
    offsets = torch.arange(seq_len, device=ids.device)
    tot_loss, tot_corr, tot_tok = 0.0, 0, 0
    with torch.no_grad():
        for _ in range(n_batches):
            starts = torch.randint(0, max_start, (bs,), generator=g, device=ids.device)
            idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
            xb, yb = ids[idx], ids[idx + 1]
            logits = model(xb)
            tot_loss += float(F.cross_entropy(logits.reshape(-1, model.vocab_size), yb.reshape(-1), reduction="sum").item())
            tot_corr += int((logits.argmax(dim=-1) == yb).sum().item())
            tot_tok += int(yb.numel())
    return float(tot_loss / max(tot_tok, 1)), float(tot_corr / max(tot_tok, 1))


def _train_lora_lm(
    backbone: smr.SmallCharGPT,
    rank: int,
    train_ids: torch.Tensor,
    steps: int,
    lr: float,
    wd: float,
    batch_size: int,
    seq_len: int,
    seed: int,
    shuffled_mem: bool = False,
    n_mem_seqs: int = 512,
) -> Tuple[smr.SmallCharGPT, Dict[str, float]]:
    torch.manual_seed(seed)
    m = copy.deepcopy(backbone).to(DEVICE)
    smr.attach_lora_to_model(m, rank=rank, alpha=2.0 * rank, target_names=("q_proj", "k_proj", "v_proj", "o_proj", "ff1", "ff2"), freeze_base=True)
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    mem_pair = None
    if shuffled_mem:
        x_mem, _ = _sample_lm_batch(train_ids, n_mem_seqs, seq_len)
        y_mem = torch.randint(0, m.vocab_size, x_mem.shape, device=DEVICE)
        mem_pair = (x_mem, y_mem)
    last_loss = 0.0
    for _ in range(steps):
        if mem_pair is not None:
            xm, ym = mem_pair
            idx = torch.randint(0, n_mem_seqs, (min(batch_size, n_mem_seqs),), device=DEVICE)
            xb, yb = xm[idx], ym[idx]
        else:
            xb, yb = _sample_lm_batch(train_ids, batch_size, seq_len)
        logits = m(xb)
        loss = F.cross_entropy(logits.reshape(-1, m.vocab_size), yb.reshape(-1))
        last_loss = float(loss.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    stats_out: Dict[str, float] = {"final_batch_loss": last_loss}
    if mem_pair is not None:
        xm, ym = mem_pair
        with torch.no_grad():
            ml = F.cross_entropy(m(xm).reshape(-1, m.vocab_size), ym.reshape(-1))
            ma = (m(xm).argmax(dim=-1) == ym).float().mean()
        stats_out["mem_train_loss"] = float(ml.item())
        stats_out["mem_train_acc"] = float(ma.item())
    return m, stats_out


def _v3_vision_lora(fm: Dict[str, Any]) -> Dict[str, Any]:
    steps, lr, wd, bs = 550, 3.5e-3, 0.02, 256
    print(f"\n[V3-Vision] Frozen Fashion-MNIST SmallResMLP (d=64) LoRA (r in {{8,16,32}}, N=8, matched steps={steps} lr={lr} wd={wd} bs={bs})...")
    p64 = ds.fit_pca_features(fm["X_train"], fm["X_test"], n_components=64)
    z_tr = torch.tensor(p64["Z_train"], device=DEVICE)
    z_te = torch.tensor(p64["Z_test"], device=DEVICE)
    y_tr = torch.tensor(fm["y_train"], dtype=torch.long, device=DEVICE)
    y_te = torch.tensor(fm["y_test"], dtype=torch.long, device=DEVICE)

    base = smr.SmallResMLP(64, 64, 10, n_blocks=3, d_hidden=64, activation="gelu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True)
    base = _train_cls_model(base, z_tr, y_tr, steps=1800, lr=4e-3, wd=0.02, batch_size=512, seed=30000)
    base_acc = _eval_cls_acc(base, z_te, y_te)
    print(f"  Frozen backbone test acc = {base_acc:.3f}")

    g_mask = np.isin(fm["y_train"], [0, 2, 3, 4, 6])
    g_idx = np.where(g_mask)[0]
    rng0 = np.random.default_rng(30001)
    rng0.shuffle(g_idx)
    g1_idx, g2_idx = g_idx[:len(g_idx) // 2], g_idx[len(g_idx) // 2:]
    fw_idx = np.where(np.isin(fm["y_train"], [5, 7, 8, 9]))[0]

    z_g1, y_g1 = z_tr[torch.tensor(g1_idx, device=DEVICE)], torch.tensor(np.isin(fm["y_train"][g1_idx], [3, 4]).astype(np.int64), device=DEVICE)
    z_g2, y_g2 = z_tr[torch.tensor(g2_idx, device=DEVICE)], torch.tensor(np.isin(fm["y_train"][g2_idx], [3, 4]).astype(np.int64), device=DEVICE)
    z_fw, y_fw = z_tr[torch.tensor(fw_idx, device=DEVICE)], torch.tensor(np.isin(fm["y_train"][fw_idx], [8, 9]).astype(np.int64), device=DEVICE)

    target_names = ("w1", "w2")
    n_seeds = 8
    by_rank: Dict[str, Any] = {}
    for r in (8, 16, 32):
        inv_diffs, raw_diffs, surr_eta_diffs, surr_k2_diffs = [], [], [], []
        h_tr_accs, m_tr_accs, m_tr_losses, o_tr_accs = [], [], [], []
        h_dgs, m_dgs, n_dgs, ss_dgs = [], [], [], []
        ov_g_same, ov_g_orth, ov_g_mem = [], [], []
        ov_m_same, ov_m_orth, ov_m_mem = [], [], []
        ov_s_same, ov_s_orth, ov_s_mem = [], [], []

        for s in range(n_seeds):
            rng = np.random.default_rng(31000 + 100 * r + s)
            mh1 = _train_lora_cls(base, r, z_g1, y_g1, steps=steps, lr=lr, wd=wd, batch_size=bs, seed=31000 + 100 * r + s, target_names=target_names, binary_out=True)
            mh2 = _train_lora_cls(base, r, z_g2, y_g2, steps=steps, lr=lr, wd=wd, batch_size=bs, seed=31100 + 100 * r + s, target_names=target_names, binary_out=True)
            m_orth = _train_lora_cls(base, r, z_fw, y_fw, steps=steps, lr=lr, wd=wd, batch_size=bs, seed=31200 + 100 * r + s, target_names=target_names, binary_out=True)

            mem_idx = torch.tensor(rng.choice(z_g1.shape[0], size=1200, replace=False), device=DEVICE)
            y_mem = torch.tensor(rng.integers(0, 2, size=1200), dtype=torch.long, device=DEVICE)
            m_mem = _train_lora_cls(base, r, z_g1[mem_idx], y_mem, steps=steps, lr=lr, wd=wd, batch_size=bs, seed=31300 + 100 * r + s, target_names=target_names, binary_out=True)
            m_null = _make_gaussian_null_lora(base, r, target_names, mh1, seed=31400 + 100 * r + s)
            m_surr = _make_spectral_surrogate_lora(base, r, target_names, mh1, seed=31450 + 100 * r + s)

            _, hta = _eval_cls_loss_acc(mh1, z_g1, y_g1, binary_out=True)
            _, ota = _eval_cls_loss_acc(m_orth, z_fw, y_fw, binary_out=True)
            mtl, mta = _eval_cls_loss_acc(m_mem, z_g1[mem_idx], y_mem, binary_out=True)
            h_tr_accs.append(hta)
            o_tr_accs.append(ota)
            m_tr_losses.append(mtl)
            m_tr_accs.append(mta)

            if s < 3:
                idiff, rdiff = _lora_gl_invariance_check(copy.deepcopy(mh1).double(), cond_scale=1e3, seed=31500 + 100 * r + s)
                inv_diffs.append(idiff)
                raw_diffs.append(rdiff)

            dh = smr.diagnose_lora_model(mh1)
            dm = smr.diagnose_lora_model(m_mem)
            dn = smr.diagnose_lora_model(m_null)
            ds_r = smr.diagnose_lora_model(m_surr)
            h_dgs.append(dh)
            m_dgs.append(dm)
            n_dgs.append(dn)
            ss_dgs.append(ds_r)
            surr_eta_diffs.append(abs(dh["norm_ratio_mean"] - ds_r["norm_ratio_mean"]))
            surr_k2_diffs.append(abs(dh["kappa2_mean"] - ds_r["kappa2_mean"]))

            c_s = smr.compute_lora_concept_overlap(mh1, mh2)
            c_o = smr.compute_lora_concept_overlap(mh1, m_orth)
            c_m = smr.compute_lora_concept_overlap(mh1, m_mem)
            ov_g_same.append(c_s["C_LoRA_global"]); ov_m_same.append(c_s["C_LoRA_mean"]); ov_s_same.append(c_s["C_LoRA_subspace_mean"])
            ov_g_orth.append(c_o["C_LoRA_global"]); ov_m_orth.append(c_o["C_LoRA_mean"]); ov_s_orth.append(c_o["C_LoRA_subspace_mean"])
            ov_g_mem.append(c_m["C_LoRA_global"]); ov_m_mem.append(c_m["C_LoRA_mean"]); ov_s_mem.append(c_m["C_LoRA_subspace_mean"])

        sep_hm = _attach_holm_secondary(
            {
                "norm_ratio_mean": common.auroc_stats([d["norm_ratio_mean"] for d in h_dgs], [d["norm_ratio_mean"] for d in m_dgs], expected_direction=-1),
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in m_dgs], expected_direction=+1),
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in m_dgs], expected_direction=+1),
            },
            primary_key="norm_ratio_mean",
        )
        sep_hn = _attach_holm_secondary(
            {
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in n_dgs], expected_direction=+1),
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in n_dgs], expected_direction=+1),
                "lora_cross_Z_comp_abs": common.auroc_stats([abs(d["lora_cross_Z_comp_mean"]) for d in h_dgs if d["lora_cross_Z_comp_mean"] is not None], [abs(d["lora_cross_Z_comp_mean"]) for d in n_dgs if d["lora_cross_Z_comp_mean"] is not None], expected_direction=+1),
            },
            primary_key="delta_kappa2_null_mean",
        )
        sep_h_surr = _attach_holm_secondary(
            {
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in ss_dgs], expected_direction=+1),
                "lora_cross_Z_comp_abs": common.auroc_stats([abs(d["lora_cross_Z_comp_mean"]) for d in h_dgs if d["lora_cross_Z_comp_mean"] is not None], [abs(d["lora_cross_Z_comp_mean"]) for d in ss_dgs if d["lora_cross_Z_comp_mean"] is not None], expected_direction=+1),
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in ss_dgs], expected_direction=+1),
                "norm_ratio_mean": common.auroc_stats([d["norm_ratio_mean"] for d in h_dgs], [d["norm_ratio_mean"] for d in ss_dgs], expected_direction=-1),
            },
            primary_key="Z_base_abs",
        )
        ov_so = _attach_holm_secondary(
            {
                "C_LoRA_subspace_mean": common.auroc_stats(ov_s_same, ov_s_orth, expected_direction=+1),
                "C_LoRA_global": common.auroc_stats(ov_g_same, ov_g_orth, expected_direction=+1),
                "C_LoRA_mean": common.auroc_stats(ov_m_same, ov_m_orth, expected_direction=+1),
            },
            primary_key="C_LoRA_subspace_mean",
        )
        ov_sm = _attach_holm_secondary(
            {
                "C_LoRA_subspace_mean": common.auroc_stats(ov_s_same, ov_s_mem, expected_direction=+1),
                "C_LoRA_global": common.auroc_stats(ov_g_same, ov_g_mem, expected_direction=+1),
                "C_LoRA_mean": common.auroc_stats(ov_m_same, ov_m_mem, expected_direction=+1),
            },
            primary_key="C_LoRA_subspace_mean",
        )
        max_gm_diff = float(max(abs(a - b) for a, b in zip(ov_g_same + ov_g_orth + ov_g_mem, ov_m_same + ov_m_orth + ov_m_mem)))
        print(
            f"  [r={r:2d}] h_tr={np.mean(h_tr_accs):.3f} m_tr={np.mean(m_tr_accs):.3f} (loss={np.mean(m_tr_losses):.3f}) | "
            f"H-vs-M(etaF={sep_hm['norm_ratio_mean']['auroc_signed']:.3f}, dk2={sep_hm['delta_kappa2_null_mean']['auroc_signed']:.3f}, Zb={sep_hm['Z_base_abs']['auroc_signed']:.3f}) | "
            f"H-vs-Surr(Zb={sep_h_surr['Z_base_abs']['auroc_signed']:.3f}, Zc={sep_h_surr['lora_cross_Z_comp_abs']['auroc_signed']:.3f}, etaDiff={max(surr_eta_diffs):.1e}) | "
            f"OV(subS/O={ov_so['C_LoRA_subspace_mean']['auroc_signed']:.3f}, subS/M={ov_sm['C_LoRA_subspace_mean']['auroc_signed']:.3f}, |glob-mean|={max_gm_diff:.2e})"
        )
        by_rank[f"r={r}"] = {
            "rank": r,
            "n_seeds": n_seeds,
            "gl_max_inv_diff": float(max(inv_diffs)),
            "gl_invariance_note": "by_construction_fp_check (all diagnostics are functions of DeltaW = BA)",
            "raw_factor_ratio_max_diff": float(max(raw_diffs)),
            "spectral_surrogate_max_eta_F_diff": float(max(surr_eta_diffs)),
            "spectral_surrogate_max_kappa2_diff": float(max(surr_k2_diffs)),
            "healthy_train_acc": common.summarize_array(h_tr_accs),
            "orth_train_acc": common.summarize_array(o_tr_accs),
            "mem_train_acc": common.summarize_array(m_tr_accs),
            "mem_train_loss": common.summarize_array(m_tr_losses),
            "healthy_vs_mem": sep_hm,
            "healthy_vs_gaussian_null": sep_hn,
            "healthy_vs_gaussian_null_label": "Thm 3f analytical null sanity check",
            "healthy_vs_spectral_surrogate": sep_h_surr,
            "overlap_pair_type": "same_task_disjoint_split",
            "overlap_same_vs_orth": ov_so,
            "overlap_same_vs_mem": ov_sm,
            "max_abs_C_LoRA_global_minus_mean": max_gm_diff,
            "overlap_means": {
                "C_LoRA_global": {"same": float(np.mean(ov_g_same)), "orth": float(np.mean(ov_g_orth)), "mem": float(np.mean(ov_g_mem))},
                "C_LoRA_mean": {"same": float(np.mean(ov_m_same)), "orth": float(np.mean(ov_m_orth)), "mem": float(np.mean(ov_m_mem))},
                "C_LoRA_subspace": {"same": float(np.mean(ov_s_same)), "orth": float(np.mean(ov_s_orth)), "mem": float(np.mean(ov_s_mem))},
            },
            "means_H_vs_M_vs_Surr": {
                k: {
                    "healthy": float(np.mean([d[k] for d in h_dgs if d[k] is not None])),
                    "mem": float(np.mean([d[k] for d in m_dgs if d[k] is not None])),
                    "surrogate": float(np.mean([d[k] for d in ss_dgs if d[k] is not None])),
                }
                for k in ("norm_ratio_mean", "delta_kappa2_null_mean", "kappa2_mean", "Z_base_mean", "lora_cross_Z_comp_mean")
            },
        }
    return {
        "backbone_test_acc": base_acc,
        "optimization_recipe": {"steps": steps, "lr": lr, "wd": wd, "batch_size": bs, "matched_exactly": True},
        "by_rank": by_rank,
    }


def _v3_text_lora(sh: Dict[str, Any]) -> Dict[str, Any]:
    steps, lr, wd, bs, seq_len, n_mem_seqs = 600, 3e-3, 0.02, 16, 16, 16
    eval_seq_len = 64
    print(f"\n[V3-Text] Frozen Tiny-Shakespeare SmallCharGPT (d=64, H=4) LoRA (r in {{8,16,32}}, N=6, matched steps={steps} lr={lr} wd={wd} bs={bs} sl={seq_len} n_mem={n_mem_seqs})...")
    tr_ids = torch.tensor(sh["train_ids"], dtype=torch.long, device=DEVICE)
    val_ids = torch.tensor(sh["val_ids"], dtype=torch.long, device=DEVICE)
    v_sz = int(sh["vocab_size"])

    half = tr_ids.shape[0] // 2
    ids_pre = tr_ids[:half]
    ids_q3 = tr_ids[half:half + (tr_ids.shape[0] - half) // 2]
    ids_q4 = tr_ids[half + (tr_ids.shape[0] - half) // 2:]

    # Genuine orthogonal-task corpus on the exact same frozen backbone & vocab_size:
    # deterministic random token bijection applied to reversed sequence!
    rng_perm = np.random.default_rng(32999)
    tok_perm = torch.tensor(rng_perm.permutation(v_sz), dtype=torch.long, device=DEVICE)
    ids_orth_tr = tok_perm[torch.flip(ids_q3, dims=[0])]
    ids_orth_val = tok_perm[torch.flip(val_ids, dims=[0])]

    torch.manual_seed(32000)
    base = smr.SmallCharGPT(vocab_size=v_sz, d_model=64, n_heads=4, n_layers=2, d_ff=64, max_seq_len=eval_seq_len, activation="gelu").to(DEVICE)
    opt = torch.optim.AdamW(base.parameters(), lr=3e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1500, eta_min=3e-4)
    for _ in range(1500):
        xb, yb = _sample_lm_batch(ids_pre, 64, eval_seq_len)
        loss = F.cross_entropy(base(xb).reshape(-1, v_sz), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    base.eval()
    base_ce, _ = _eval_lm_loss_acc(base, val_ids, seq_len=eval_seq_len, bs=128, n_batches=8, seed=999)
    base_ppl = float(math.exp(min(base_ce, 20.0)))
    base_orth_ce, _ = _eval_lm_loss_acc(base, ids_orth_val, seq_len=eval_seq_len, bs=128, n_batches=4, seed=998)
    print(f"  Frozen CharGPT backbone val PPL={base_ppl:.2f} (orth-corpus val PPL={math.exp(min(base_orth_ce, 20.0)):.2f})")

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "ff1", "ff2")
    n_seeds = 6
    by_rank: Dict[str, Any] = {}
    for r in (8, 16, 32):
        inv_diffs, raw_diffs, surr_eta_diffs, surr_k2_diffs = [], [], [], []
        h_val_ces, o_val_ces, m_tr_accs, m_tr_losses = [], [], [], []
        h_dgs, m_dgs, n_dgs, ss_dgs = [], [], [], []
        ov_g_same, ov_g_orth, ov_g_mem = [], [], []
        ov_m_same, ov_m_orth, ov_m_mem = [], [], []
        ov_s_same, ov_s_orth, ov_s_mem = [], [], []

        for s in range(n_seeds):
            mh1, _ = _train_lora_lm(base, r, ids_q3, steps=steps, lr=lr, wd=wd, batch_size=bs, seq_len=seq_len, seed=33000 + 100 * r + s, shuffled_mem=False)
            mh2, _ = _train_lora_lm(base, r, ids_q4, steps=steps, lr=lr, wd=wd, batch_size=bs, seq_len=seq_len, seed=33100 + 100 * r + s, shuffled_mem=False)
            m_orth, _ = _train_lora_lm(base, r, ids_orth_tr, steps=steps, lr=lr, wd=wd, batch_size=bs, seq_len=seq_len, seed=33150 + 100 * r + s, shuffled_mem=False)
            mm, m_stats = _train_lora_lm(base, r, ids_q3, steps=steps, lr=lr, wd=wd, batch_size=bs, seq_len=seq_len, seed=33200 + 100 * r + s, shuffled_mem=True, n_mem_seqs=n_mem_seqs)
            mn = _make_gaussian_null_lora(base, r, target_names, mh1, seed=33300 + 100 * r + s)
            m_surr = _make_spectral_surrogate_lora(base, r, target_names, mh1, seed=33350 + 100 * r + s)

            hc, _ = _eval_lm_loss_acc(mh1, val_ids, seq_len=eval_seq_len, bs=128, n_batches=2, seed=1000 + s)
            oc, _ = _eval_lm_loss_acc(m_orth, ids_orth_val, seq_len=eval_seq_len, bs=128, n_batches=2, seed=2000 + s)
            h_val_ces.append(hc)
            o_val_ces.append(oc)
            m_tr_accs.append(m_stats["mem_train_acc"])
            m_tr_losses.append(m_stats["mem_train_loss"])

            if s < 2:
                idiff, rdiff = _lora_gl_invariance_check(copy.deepcopy(mh1).double(), cond_scale=1e3, seed=33400 + 100 * r + s)
                inv_diffs.append(idiff)
                raw_diffs.append(rdiff)

            dh = smr.diagnose_lora_model(mh1)
            dm = smr.diagnose_lora_model(mm)
            dn = smr.diagnose_lora_model(mn)
            ds_r = smr.diagnose_lora_model(m_surr)
            h_dgs.append(dh)
            m_dgs.append(dm)
            n_dgs.append(dn)
            ss_dgs.append(ds_r)
            surr_eta_diffs.append(abs(dh["norm_ratio_mean"] - ds_r["norm_ratio_mean"]))
            surr_k2_diffs.append(abs(dh["kappa2_mean"] - ds_r["kappa2_mean"]))

            cs = smr.compute_lora_concept_overlap(mh1, mh2)
            co = smr.compute_lora_concept_overlap(mh1, m_orth)
            cm = smr.compute_lora_concept_overlap(mh1, mm)
            ov_g_same.append(cs["C_LoRA_global"]); ov_m_same.append(cs["C_LoRA_mean"]); ov_s_same.append(cs["C_LoRA_subspace_mean"])
            ov_g_orth.append(co["C_LoRA_global"]); ov_m_orth.append(co["C_LoRA_mean"]); ov_s_orth.append(co["C_LoRA_subspace_mean"])
            ov_g_mem.append(cm["C_LoRA_global"]); ov_m_mem.append(cm["C_LoRA_mean"]); ov_s_mem.append(cm["C_LoRA_subspace_mean"])

        sep_hm = _attach_holm_secondary(
            {
                "norm_ratio_mean": common.auroc_stats([d["norm_ratio_mean"] for d in h_dgs], [d["norm_ratio_mean"] for d in m_dgs], expected_direction=-1),
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in m_dgs], expected_direction=+1),
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in m_dgs], expected_direction=+1),
            },
            primary_key="norm_ratio_mean",
        )
        sep_hn = _attach_holm_secondary(
            {
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in n_dgs], expected_direction=+1),
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in n_dgs], expected_direction=+1),
                "lora_cross_Z_comp_abs": common.auroc_stats([abs(d["lora_cross_Z_comp_mean"]) for d in h_dgs if d["lora_cross_Z_comp_mean"] is not None], [abs(d["lora_cross_Z_comp_mean"]) for d in n_dgs if d["lora_cross_Z_comp_mean"] is not None], expected_direction=+1),
            },
            primary_key="delta_kappa2_null_mean",
        )
        sep_h_surr = _attach_holm_secondary(
            {
                "Z_base_abs": common.auroc_stats([abs(d["Z_base_mean"]) for d in h_dgs], [abs(d["Z_base_mean"]) for d in ss_dgs], expected_direction=+1),
                "lora_cross_Z_comp_abs": common.auroc_stats([abs(d["lora_cross_Z_comp_mean"]) for d in h_dgs if d["lora_cross_Z_comp_mean"] is not None], [abs(d["lora_cross_Z_comp_mean"]) for d in ss_dgs if d["lora_cross_Z_comp_mean"] is not None], expected_direction=+1),
                "delta_kappa2_null_mean": common.auroc_stats([d["delta_kappa2_null_mean"] for d in h_dgs], [d["delta_kappa2_null_mean"] for d in ss_dgs], expected_direction=+1),
                "norm_ratio_mean": common.auroc_stats([d["norm_ratio_mean"] for d in h_dgs], [d["norm_ratio_mean"] for d in ss_dgs], expected_direction=-1),
            },
            primary_key="Z_base_abs",
        )
        ov_so = _attach_holm_secondary(
            {
                "C_LoRA_subspace_mean": common.auroc_stats(ov_s_same, ov_s_orth, expected_direction=+1),
                "C_LoRA_global": common.auroc_stats(ov_g_same, ov_g_orth, expected_direction=+1),
                "C_LoRA_mean": common.auroc_stats(ov_m_same, ov_m_orth, expected_direction=+1),
            },
            primary_key="C_LoRA_subspace_mean",
        )
        ov_sm = _attach_holm_secondary(
            {
                "C_LoRA_subspace_mean": common.auroc_stats(ov_s_same, ov_s_mem, expected_direction=+1),
                "C_LoRA_global": common.auroc_stats(ov_g_same, ov_g_mem, expected_direction=+1),
                "C_LoRA_mean": common.auroc_stats(ov_m_same, ov_m_mem, expected_direction=+1),
            },
            primary_key="C_LoRA_subspace_mean",
        )
        max_gm_diff = float(max(abs(a - b) for a, b in zip(ov_g_same + ov_g_orth + ov_g_mem, ov_m_same + ov_m_orth + ov_m_mem)))
        print(
            f"  [r={r:2d}] h_ppl={math.exp(np.mean(h_val_ces)):.2f} o_ppl={math.exp(np.mean(o_val_ces)):.2f} m_tr={np.mean(m_tr_accs):.3f} (loss={np.mean(m_tr_losses):.3f}) | "
            f"H-vs-M(etaF={sep_hm['norm_ratio_mean']['auroc_signed']:.3f}, dk2={sep_hm['delta_kappa2_null_mean']['auroc_signed']:.3f}, Zb={sep_hm['Z_base_abs']['auroc_signed']:.3f}) | "
            f"H-vs-Surr(Zb={sep_h_surr['Z_base_abs']['auroc_signed']:.3f}, Zc={sep_h_surr['lora_cross_Z_comp_abs']['auroc_signed']:.3f}, etaDiff={max(surr_eta_diffs):.1e}) | "
            f"OV(subS/O={ov_so['C_LoRA_subspace_mean']['auroc_signed']:.3f}, subS/M={ov_sm['C_LoRA_subspace_mean']['auroc_signed']:.3f}, |glob-mean|={max_gm_diff:.2e})"
        )
        by_rank[f"r={r}"] = {
            "rank": r,
            "n_seeds": n_seeds,
            "gl_max_inv_diff": float(max(inv_diffs)),
            "gl_invariance_note": "by_construction_fp_check (all diagnostics are functions of DeltaW = BA)",
            "raw_factor_ratio_max_diff": float(max(raw_diffs)),
            "spectral_surrogate_max_eta_F_diff": float(max(surr_eta_diffs)),
            "spectral_surrogate_max_kappa2_diff": float(max(surr_k2_diffs)),
            "healthy_val_ce": common.summarize_array(h_val_ces),
            "orth_val_ce": common.summarize_array(o_val_ces),
            "mem_train_acc": common.summarize_array(m_tr_accs),
            "mem_train_loss": common.summarize_array(m_tr_losses),
            "healthy_vs_mem": sep_hm,
            "healthy_vs_gaussian_null": sep_hn,
            "healthy_vs_gaussian_null_label": "Thm 3f analytical null sanity check",
            "healthy_vs_spectral_surrogate": sep_h_surr,
            "overlap_pair_type": "same_task_disjoint_split",
            "orth_task_description": "reversed_permuted_token_id_corpus (fixed token bijection on reversed Shakespeare slice, same frozen backbone)",
            "overlap_same_vs_orth": ov_so,
            "overlap_same_vs_mem": ov_sm,
            "max_abs_C_LoRA_global_minus_mean": max_gm_diff,
            "overlap_means": {
                "C_LoRA_global": {"same": float(np.mean(ov_g_same)), "orth": float(np.mean(ov_g_orth)), "mem": float(np.mean(ov_g_mem))},
                "C_LoRA_mean": {"same": float(np.mean(ov_m_same)), "orth": float(np.mean(ov_m_orth)), "mem": float(np.mean(ov_m_mem))},
                "C_LoRA_subspace": {"same": float(np.mean(ov_s_same)), "orth": float(np.mean(ov_s_orth)), "mem": float(np.mean(ov_s_mem))},
            },
            "means_H_vs_M_vs_Surr": {
                k: {
                    "healthy": float(np.mean([d[k] for d in h_dgs if d[k] is not None])),
                    "mem": float(np.mean([d[k] for d in m_dgs if d[k] is not None])),
                    "surrogate": float(np.mean([d[k] for d in ss_dgs if d[k] is not None])),
                }
                for k in ("norm_ratio_mean", "delta_kappa2_null_mean", "kappa2_mean", "Z_base_mean", "lora_cross_Z_comp_mean")
            },
        }
    return {
        "backbone_val_ppl": base_ppl,
        "backbone_orth_val_ppl": float(math.exp(min(base_orth_ce, 20.0))),
        "optimization_recipe": {
            "steps": steps, "lr": lr, "wd": wd, "batch_size": bs,
            "seq_len": seq_len, "eval_seq_len": eval_seq_len,
            "n_mem_seqs": n_mem_seqs, "matched_exactly": True,
        },
        "by_rank": by_rank,
    }


def run_v3(fm: Dict[str, Any], sh: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    vis = _v3_vision_lora(fm)
    txt = _v3_text_lora(sh)

    all_ranks = list(vis["by_rank"].values()) + list(txt["by_rank"].values())
    gl_max = max(x["gl_max_inv_diff"] for x in all_ranks)
    # Single pre-declared primary metrics per check (ZERO best-of-k!)
    hm_eta_min = min(x["healthy_vs_mem"]["norm_ratio_mean"]["auroc_signed"] for x in all_ranks)
    hn_dk2_min = min(x["healthy_vs_gaussian_null"]["delta_kappa2_null_mean"]["auroc_signed"] for x in all_ranks)
    hsurr_zb_min = min(x["healthy_vs_spectral_surrogate"]["Z_base_abs"]["auroc_signed"] for x in all_ranks)
    ov_so_min = min(x["overlap_same_vs_orth"]["C_LoRA_subspace_mean"]["auroc_signed"] for x in all_ranks)
    ov_sm_min = min(x["overlap_same_vs_mem"]["C_LoRA_subspace_mean"]["auroc_signed"] for x in all_ranks)
    max_glob_minus_mean = max(x["max_abs_C_LoRA_global_minus_mean"] for x in all_ranks)

    if gl_max > 1e-10 or hm_eta_min < 0.70 or ov_so_min < 0.70 or ov_sm_min < 0.70:
        verdict = "REFUTED"
    elif gl_max < 1e-12 and hm_eta_min >= 0.85 and hn_dk2_min >= 0.85 and hsurr_zb_min >= 0.85 and ov_so_min >= 0.85 and ov_sm_min >= 0.85:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(
        f"\n[V3 Real LoRA] Verdict={verdict} | gl_max={gl_max:.2e} hm_etaF={hm_eta_min:.3f} "
        f"hn_dk2={hn_dk2_min:.3f} hsurr_Zb={hsurr_zb_min:.3f} ov_SO={ov_so_min:.3f} ov_SM={ov_sm_min:.3f} "
        f"|glob-mean|={max_glob_minus_mean:.2e} ({time.time() - t0:.1f}s)"
    )
    return {
        "criterion": "V3",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "optimization_matched_exactly": True,
        "overlap_pair_type": "same_task_disjoint_split",
        "vision_resmlp_lora": vis,
        "text_chargpt_lora": txt,
        "gate_checks": {
            "gl_max_inv_diff": gl_max,
            "healthy_vs_mem_primary_etaF_min": float(hm_eta_min),
            "healthy_vs_gaussian_null_primary_dk2_min": float(hn_dk2_min),
            "healthy_vs_spectral_surrogate_primary_Zbase_min": float(hsurr_zb_min),
            "overlap_same_vs_orth_primary_subspace_min": float(ov_so_min),
            "overlap_same_vs_mem_primary_subspace_min": float(ov_sm_min),
            "max_abs_C_LoRA_global_minus_mean": float(max_glob_minus_mean),
        },
    }


def main() -> None:
    t_all = time.time()
    print(f"=== Suite 1 (V1, V3 — audit-revised) on {torch.cuda.get_device_name(0)} | smr v{smr.__version__} ===")
    fm = ds.load_fashion_mnist(normalize=True)
    cf = ds.load_cifar10(normalize=True)
    sh = ds.load_tiny_shakespeare(train_frac=0.90)

    v1 = run_v1(fm, cf)
    v3 = run_v3(fm, sh)
    out = {
        "suite": "exp_v2_1_real_vision_and_lora",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "V1": v1,
        "V3": v3,
        "total_elapsed_sec": time.time() - t_all,
    }
    common.save_json_strict(str(OUT_PATH), out)
    print(f"\nSaved {OUT_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("V1", "V3")})


if __name__ == "__main__":
    main()
