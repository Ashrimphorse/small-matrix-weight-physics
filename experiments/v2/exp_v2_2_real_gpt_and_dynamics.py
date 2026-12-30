"""Suite 2 (v0.2.0-rev): Real Tiny-Shakespeare Char-GPT (V2) & Dynamics Movies (V5, V6).

Audit-hardened revision:
  - V2 (Char-GPT): Re-run with fixed Stiefel cov_y_proj (D_WH >= 1.0); matched
       (steps, lr, wd, batch_size) between Gen and shuffled_token_memorizer;
       log c=1.0 attn_vo_E_min / attn_vo_s4_min AND global c=2.7 m4_E_bend diffs
       directly into JSON; log unclamped mem_val_ce alongside clamped mem_val_ppl;
       single pre-declared primary metric per break + Holm-Bonferroni secondary +
       paired Wilcoxon p_paired; accurate ladder label (fixed d_model=32, varying steps & wd).
  - V5 (Grokking Z_17, Z_23): 100% CAUSAL online early-warning detector (strictly past
       frames only; zero m_final / zero future look-ahead!) compared vs (a) test_acc's
       own causal trigger (exact lead==0) and (b) test_acc >= 0.50; plus exact
       matched-threshold crossings (q=0.25 vs 0.25, q=0.50 vs 0.50); plus negative
       controls (test_acc, param_l2_norm, m1_kappa2_mean) run through the identical
       detectors. Honest re-scoring comparing invariants vs both test_acc and controls!
  - V6 (Movies #2 & #3):
       * Movie #2 (FMNIST ResMLP): strictly matched (steps, lr, wd, batch_size),
         finer early step schedule [0, 2, 5, 10, 20, 40, 80, 120, ..., 1800] (30 frames),
         logging gen_test_acc, mem_train_acc, gen_epochs, mem_epochs at every frame.
       * Movie #3 (Char-GPT): fixed cov_y_proj (D_WH >= 1.0); STRICTLY SIGNED
         pre-declared health gate (ZERO abs(rho)!), excluding m4_dirichlet_wh and
         attn_qk_s4_min from the signed gate; detrended first-differenced rho_diff,
         partial Spearman controlling for (step, param_l2_norm), and step/norm baselines.

Outputs:
  - results/v2/exp_v2_2_gpt_dynamics.json
  - results/v2/dynamics_movies.json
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
OUT_PATH = RESULTS_V2 / "exp_v2_2_gpt_dynamics.json"
MOVIES_PATH = RESULTS_V2 / "dynamics_movies.json"


# ---------------------------------------------------------------------------
# Helpers for Tiny-Shakespeare Causal Char-GPT
# ---------------------------------------------------------------------------

def _param_l2_norm(model: nn.Module) -> float:
    sq = 0.0
    with torch.no_grad():
        for p in model.parameters():
            sq += float(torch.sum(p.detach().double() ** 2).item())
    return float(math.sqrt(max(sq, 0.0)))


def _attach_holm_secondary(
    metric_dict: Dict[str, Dict[str, Any]],
    primary_key: str,
    p_field: str = "mwu_p",
) -> Dict[str, Dict[str, Any]]:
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


def _sample_lm_batch(ids: torch.Tensor, batch_size: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    max_start = ids.shape[0] - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), device=ids.device)
    offsets = torch.arange(seq_len, device=ids.device)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    return ids[idx], ids[idx + 1]


def _eval_lm(
    model: smr.SmallCharGPT,
    ids: torch.Tensor,
    seq_len: int = 64,
    n_batches: int = 8,
    bs: int = 128,
    seed: int = 999,
) -> Tuple[float, float, float, bool]:
    """Return (ppl_clamped_at_exp20, acc, raw_ce, was_clamped)."""
    model.eval()
    g = torch.Generator(device=ids.device)
    g.manual_seed(seed)
    max_start = ids.shape[0] - seq_len - 1
    offsets = torch.arange(seq_len, device=ids.device)
    tot_loss = 0.0
    tot_correct = 0
    tot_tok = 0
    with torch.no_grad():
        for _ in range(n_batches):
            starts = torch.randint(0, max_start, (bs,), generator=g, device=ids.device)
            idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
            xb, yb = ids[idx], ids[idx + 1]
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), yb.reshape(-1), reduction="sum")
            tot_loss += float(loss.item())
            tot_correct += int((logits.argmax(dim=-1) == yb).sum().item())
            tot_tok += int(yb.numel())
    raw_ce = float(tot_loss / max(tot_tok, 1))
    clamped = bool(raw_ce > 20.0)
    ppl = float(math.exp(min(raw_ce, 20.0)))
    acc = float(tot_correct / max(tot_tok, 1))
    return ppl, acc, raw_ce, clamped


def _train_chargpt(
    tr_ids: torch.Tensor,
    vocab_size: int,
    d_model: int = 32,
    n_heads: int = 2,
    n_layers: int = 2,
    d_ff: int = 64,
    seq_len: int = 64,
    steps: int = 4500,
    lr: float = 3e-3,
    wd: float = 0.02,
    bs: int = 64,
    seed: int = 0,
    shuffled_mem: bool = False,
    n_mem_seqs: int = 64,
) -> Tuple[smr.SmallCharGPT, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    torch.manual_seed(seed)
    m = smr.SmallCharGPT(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        d_ff=d_ff, max_seq_len=seq_len, activation="gelu", bias=False, eps=1e-10,
        norm_affine=True, use_final_norm=True,
    ).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    mem_pair = None
    if shuffled_mem:
        x_mem, _ = _sample_lm_batch(tr_ids, n_mem_seqs, seq_len)
        y_mem = torch.randint(0, vocab_size, x_mem.shape, device=DEVICE)
        mem_pair = (x_mem, y_mem)
    m.train()
    for _ in range(steps):
        if mem_pair is not None:
            xm, ym = mem_pair
            idx = torch.randint(0, xm.shape[0], (min(bs, xm.shape[0]),), device=DEVICE)
            xb, yb = xm[idx], ym[idx]
        else:
            xb, yb = _sample_lm_batch(tr_ids, bs, seq_len)
        loss = F.cross_entropy(m(xb).reshape(-1, vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    m.eval()
    return m, mem_pair


def _mean_htsr_alpha_hill(model: nn.Module) -> Optional[float]:
    vals = []
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            ah = smr.compute_matrix_htsr_baselines(mod.weight.detach())["alpha_hill"]
            if ah is not None and math.isfinite(ah):
                vals.append(ah)
    return float(np.mean(vals)) if vals else None


def _absorb_norm_gains_trf(raw_g: Dict[str, Any]) -> Dict[str, Any]:
    dg_d = copy.deepcopy(raw_g)
    for b in dg_d["blocks"]:
        if b.get("norm1_weight") is not None:
            g1 = np.asarray(b["norm1_weight"], dtype=np.float64)
            for kname in ("W_Q", "W_K", "W_V"):
                b[kname] = b[kname] * g1[None, None, :]
            b["norm1_weight"] = np.ones_like(g1)
        if b.get("norm2_weight") is not None:
            g2 = np.asarray(b["norm2_weight"], dtype=np.float64)
            b["W_ff1"] = b["W_ff1"] * g2[None, :]
            b["norm2_weight"] = np.ones_like(g2)
    if dg_d.get("final_norm_weight") is not None:
        gf = np.asarray(dg_d["final_norm_weight"], dtype=np.float64)
        dg_d["W_head"] = dg_d["W_head"] * gf[None, :]
        dg_d["final_norm_weight"] = np.ones_like(gf)
    return dg_d


def _apply_trf_gauge(raw_g: Dict[str, Any], seed: int, c_val: float) -> Dict[str, Any]:
    dg_d = _absorb_norm_gains_trf(raw_g)
    rg = np.random.default_rng(seed)
    n_layers = len(dg_d["blocks"])
    for li in range(n_layers):
        n_h = dg_d["blocks"][li]["W_Q"].shape[0]
        for hi in range(n_h):
            dg_d, _ = smr.apply_attention_head_gl_gauge(dg_d, li, hi, seed=seed + 10 * li + hi, cond_scale=5.0)
        dg_d, _ = smr.apply_attention_head_permutation(dg_d, li, seed=seed + 100 + 10 * li)
        d_ff = dg_d["blocks"][li]["W_ff1"].shape[0]
        pf = rg.permutation(d_ff)
        dg_d["blocks"][li]["W_ff1"] = dg_d["blocks"][li]["W_ff1"][pf, :]
        dg_d["blocks"][li]["W_ff2"] = dg_d["blocks"][li]["W_ff2"][:, pf]
    d_m = dg_d["token_embed"].shape[1]
    q_res = common.sample_haar_ortho_np(d_m, rg)
    dg_d = common.apply_global_ortho_transformer(dg_d, q_res)
    if abs(c_val - 1.0) > 1e-15:
        dg_d["token_embed"] = c_val * dg_d["token_embed"]
        if dg_d.get("pos_embed") is not None:
            dg_d["pos_embed"] = c_val * dg_d["pos_embed"]
        for li in range(n_layers):
            dg_d["blocks"][li]["W_O"] = c_val * dg_d["blocks"][li]["W_O"]
            dg_d["blocks"][li]["W_ff2"] = c_val * dg_d["blocks"][li]["W_ff2"]
    return dg_d


# ---------------------------------------------------------------------------
# V2: Real Tiny-Shakespeare 2L SmallCharGPT (N = 10 seeds)
# ---------------------------------------------------------------------------

def run_v2(sh: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    steps, lr, wd, bs = 4500, 3e-3, 0.02, 64
    print(f"\n[V2] Real Tiny-Shakespeare 2L SmallCharGPT (d=32, H=2, d_h=16, N=10, matched steps={steps} lr={lr} wd={wd} bs={bs})...")
    tr_ids = torch.tensor(sh["train_ids"], dtype=torch.long, device=DEVICE)
    val_ids = torch.tensor(sh["val_ids"], dtype=torch.long, device=DEVICE)
    v_sz = int(sh["vocab_size"])
    seq_len = 64
    diag_seq_len = 8  # d_in_flat = 8 * 65 = 520
    n_seeds = 10

    gen_ppls, gen_ces, mem_tr_accs, mem_val_ppls, mem_val_ces = [], [], [], [], []
    mem_ppl_clamped_any = False
    g_diffs, g_diffs_mc, g_c1_vo_e, g_c1_vo_s4, g_c27_ebend = [], [], [], [], []
    gen_dgs, mem_dgs = [], []
    brk: Dict[str, List[Dict[str, Any]]] = {"HeadQK": [], "HeadVO": [], "FFN_Pi": [], "FFN_Q": []}

    for s in range(n_seeds):
        ts = time.time()
        mg, _ = _train_chargpt(tr_ids, v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=64, seq_len=seq_len, steps=steps, lr=lr, wd=wd, bs=bs, seed=20000 + s, shuffled_mem=False)
        mm, mem_pair = _train_chargpt(tr_ids, v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=64, seq_len=seq_len, steps=steps, lr=lr, wd=wd, bs=bs, seed=20100 + s, shuffled_mem=True, n_mem_seqs=64)

        gp, _, gce, _ = _eval_lm(mg, val_ids, seq_len=seq_len)
        mvp, _, mce, m_clamped = _eval_lm(mm, val_ids, seq_len=seq_len)
        mem_ppl_clamped_any = mem_ppl_clamped_any or m_clamped
        with torch.no_grad():
            xm, ym = mem_pair
            mta = float((mm(xm).argmax(dim=-1) == ym).float().mean().item())
        gen_ppls.append(gp)
        gen_ces.append(gce)
        mem_tr_accs.append(mta)
        mem_val_ppls.append(mvp)
        mem_val_ces.append(mce)

        di = smr.diagnose_transformer(mg, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64")
        dm = smr.diagnose_transformer(mm, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20300 + s, compute_m4=True, device=DEVICE, dtype="float64")
        gen_dgs.append(di)
        mem_dgs.append(dm)

        # Full exact G_Trans gauge invariance test on first 3 seeds (GL x S_H x FFN-P x O(32))
        if s < 3:
            mg64 = copy.deepcopy(mg).double()
            for blk in mg64.blocks:
                blk.norm1.eps = 1e-12
                blk.norm2.eps = 1e-12
            mg64.final_norm.eps = 1e-12
            di_eps = smr.diagnose_transformer(mg64, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64")
            raw_g = mg64.extract_weight_blocks()

            # (a) c = 1.0 gauge transform -> verify attn_vo_E_min & attn_vo_s4_min directly!
            dg_c1 = _apply_trf_gauge(raw_g, seed=20400 + s, c_val=1.0)
            m_g1 = copy.deepcopy(mg64)
            m_g1.load_weight_blocks(dg_c1)
            r_g1 = smr.diagnose_transformer(m_g1, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64")
            g_c1_vo_e.append(float(abs(di_eps["attn_vo_E_min"] - r_g1["attn_vo_E_min"])))
            g_c1_vo_s4.append(float(abs(di_eps["attn_vo_s4_min"] - r_g1["attn_vo_s4_min"])))

            # (b) Global c = 2.7 gauge transform -> verify m4_E_bend & full deterministic suite!
            dg_c27 = _apply_trf_gauge(raw_g, seed=20400 + s, c_val=2.7)
            m_g = copy.deepcopy(mg64)
            m_g.load_weight_blocks(dg_c27)
            dg_res = smr.diagnose_transformer(m_g, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64")
            g_c27_ebend.append(float(abs(di_eps["m4_E_bend"] - dg_res["m4_E_bend"])))

            g_keys = (
                "m4_dirichlet_wh", "m4_E_bend", "res_rho_tot_sum", "res_stream_energy_ratio",
                "attn_qk_s4_min", "attn_qk_E_min", "attn_head_sharp_min", "attn_head_out_energy_min",
                "m3_Z_comp_rms", "m4_F_NL", "m2_R_trap_orth", "cs_p_align", "cs_p_fold", "cs_p_rank", "cs_p_trap",
            )
            g_diffs.append(float(max(abs(di_eps[k] - dg_res[k]) for k in g_keys if di_eps.get(k) is not None and dg_res.get(k) is not None)))
            mc_keys = ("S_struct_trf", "m4_Z_rot_joint_max", "m4_Z_rot_joint_min", "cs_p_rot")
            g_diffs_mc.append(float(max(abs(di_eps[k] - dg_res[k]) for k in mc_keys if di_eps.get(k) is not None and dg_res.get(k) is not None)))

        # Surgical single-head & FFN disruptions (paired per seed, Intact > Broken, +1)
        raw = mg.extract_weight_blocks()
        rg2 = np.random.default_rng(20500 + s)
        d_qk, _ = smr.apply_attention_broken_permutation(raw, 0, 0, circuit="qk", seed=20510 + s)
        mqk = copy.deepcopy(mg)
        mqk.load_weight_blocks(d_qk)
        brk["HeadQK"].append(smr.diagnose_transformer(mqk, seq_len=diag_seq_len, n_probes=128, n_rot=0, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64"))

        d_vo, _ = smr.apply_attention_broken_permutation(raw, 0, 0, circuit="vo", seed=20520 + s)
        mvo = copy.deepcopy(mg)
        mvo.load_weight_blocks(d_vo)
        brk["HeadVO"].append(smr.diagnose_transformer(mvo, seq_len=diag_seq_len, n_probes=128, n_rot=0, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64"))

        d_fp = copy.deepcopy(raw)
        d_fp["blocks"][0]["W_ff2"] = d_fp["blocks"][0]["W_ff2"][:, rg2.permutation(64)]
        mfp = copy.deepcopy(mg)
        mfp.load_weight_blocks(d_fp)
        brk["FFN_Pi"].append(smr.diagnose_transformer(mfp, seq_len=diag_seq_len, n_probes=128, n_rot=0, seed=20200 + s, compute_m4=False, device=DEVICE, dtype="float64"))

        d_fq = copy.deepcopy(raw)
        qf = common.sample_haar_ortho_np(64, rg2)
        d_fq["blocks"][0]["W_ff1"] = qf @ d_fq["blocks"][0]["W_ff1"]
        d_fq["blocks"][0]["W_ff2"] = d_fq["blocks"][0]["W_ff2"] @ qf.T
        mfq = copy.deepcopy(mg)
        mfq.load_weight_blocks(d_fq)
        brk["FFN_Q"].append(smr.diagnose_transformer(mfq, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=20200 + s, compute_m4=True, device=DEVICE, dtype="float64"))

        if s == 0 or s == n_seeds - 1:
            print(f"    seed {s}: gen_ppl={gp:.2f} mem_tr={mta:.3f} mem_ce={mce:.2f} D_WH(g/m)={di['m4_dirichlet_wh']:.2f}/{dm['m4_dirichlet_wh']:.2f} ({time.time() - ts:.1f}s)")

    # Checkpoint quality correlation ladder (fixed d_model=32, H=2, d_ff=64; varying steps & wd)
    ladder_rows = []
    for sd_off in (0, 1):
        for cfg_name, steps_c, wd_c in (
            ("s200", 200, 0.02), ("s600", 600, 0.02), ("s1500", 1500, 0.02),
            ("s3000", 3000, 0.02), ("s4500", 4500, 0.02), ("s4500_wd02", 4500, 0.2),
        ):
            mc, _ = _train_chargpt(tr_ids, v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=64, seq_len=seq_len, steps=steps_c, lr=3e-3, wd=wd_c, bs=64, seed=21000 + 100 * sd_off + steps_c + int(wd_c * 100))
            vp, _, vce, _ = _eval_lm(mc, val_ids, seq_len=seq_len)
            dc = smr.diagnose_transformer(mc, seq_len=diag_seq_len, n_probes=128, n_rot=8, seed=21500, compute_m4=True, device=DEVICE, dtype="float32")
            ah = _mean_htsr_alpha_hill(mc)
            ladder_rows.append({
                "cfg": cfg_name, "seed_idx": sd_off, "steps": steps_c, "wd": wd_c,
                "param_l2_norm": _param_l2_norm(mc),
                "val_ppl": vp, "val_ce": vce,
                "S_struct_trf": dc["S_struct_trf"],
                "attn_qk_E_min": dc["attn_qk_E_min"],
                "attn_vo_E_min": dc["attn_vo_E_min"],
                "ffn_m3_Z_align_min": dc["ffn_m3_Z_align_min"],
                "m4_Z_rot_joint_min": dc["m4_Z_rot_joint_min"],
                "attn_head_sharp_mean": dc["attn_head_sharp_mean"],
                "m4_dirichlet_wh": dc["m4_dirichlet_wh"],
                "res_rho_tot_sum": dc["res_rho_tot_sum"],
                "htsr_alpha_hill_mean": ah,
            })

    ppls_l = [r["val_ppl"] for r in ladder_rows]
    ladder_keys = (
        "S_struct_trf", "attn_qk_E_min", "attn_vo_E_min", "ffn_m3_Z_align_min",
        "m4_Z_rot_joint_min", "attn_head_sharp_mean", "m4_dirichlet_wh", "res_rho_tot_sum",
        "htsr_alpha_hill_mean", "steps", "param_l2_norm",
    )
    ladder_corr = {k: common.spearman_pair(ppls_l, [r[k] for r in ladder_rows]) for k in ladder_keys}
    lad_adj = common.holm_bonferroni({k: v["p"] for k, v in ladder_corr.items()})
    for k, v in ladder_corr.items():
        v["holm_p"] = lad_adj[k]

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

    g_max = float(max(g_diffs))
    c1_vo_info = {
        "attn_vo_E_min_max_diff": float(max(g_c1_vo_e)),
        "attn_vo_s4_min_max_diff": float(max(g_c1_vo_s4)),
        "max_diff": float(max(g_c1_vo_e + g_c1_vo_s4)),
    }
    min_dwh_all = float(min(r["m4_dirichlet_wh"] for r in (gen_dgs + mem_dgs)))

    # STRICT single pre-declared primary metrics (ZERO best-of-k!)
    mem_prim = mem_sep["m4_dirichlet_wh"]["auroc_signed"]
    qk_prim = surg["HeadQK"]["attn_qk_E_min"]["auroc_signed"]
    vo_prim = surg["HeadVO"]["attn_vo_E_min"]["auroc_signed"]
    fp_prim = surg["FFN_Pi"]["ffn_m3_Z_align_min"]["auroc_signed"]
    fq_prim = surg["FFN_Q"]["m4_Z_rot_joint_min"]["auroc_signed"]

    print(
        f"  [V2] gen_ppl={np.mean(gen_ppls):.2f} mem_tr={np.mean(mem_tr_accs):.3f} mem_ce={np.mean(mem_val_ces):.2f} clamped={mem_ppl_clamped_any} "
        f"g_max={g_max:.2e} c1_vo={c1_vo_info['max_diff']:.2e} c27_ebend={max(g_c27_ebend):.2e} min_D_WH={min_dwh_all:.3f}"
    )
    print(
        f"    Primary: Mem(D_WH={mem_prim:.3f}) QK_E={qk_prim:.3f} VO_E={vo_prim:.3f} FFN_Pi={fp_prim:.3f} FFN_Q(zr_min={fq_prim:.3f}, l1={surg['FFN_Q']['l1_ffn_Z_rot_joint']['auroc_signed']:.3f}, S={surg['FFN_Q']['S_struct_trf']['auroc_signed']:.3f})"
    )
    print("    Ladder Spearman vs val_ppl:", {k: (None if v["rho"] is None else round(v["rho"], 3)) for k, v in ladder_corr.items()})

    if g_max > 1e-8 or mem_prim < 0.70 or qk_prim < 0.75 or vo_prim < 0.75:
        verdict = "REFUTED"
    elif np.mean(gen_ppls) < 8.0 and g_max < 1e-11 and mem_prim >= 0.85 and min(qk_prim, vo_prim, fp_prim, fq_prim) >= 0.85:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"[V2 Real Char-GPT] Verdict={verdict} ({time.time() - t0:.1f}s)")
    return {
        "criterion": "V2",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "n_seeds": n_seeds,
        "memorizer_type": "shuffled_token_memorizer",
        "optimization_recipe": {"steps": steps, "lr": lr, "wd": wd, "batch_size": bs, "matched_exactly": True},
        "ladder_description": "fixed d_model=32, H=2, d_ff=64; varying training steps (200..4500) and weight decay (0.02 vs 0.2)",
        "primary_metrics": {
            "mem_separation": "m4_dirichlet_wh",
            "HeadQK": "attn_qk_E_min",
            "HeadVO": "attn_vo_E_min",
            "FFN_Pi": "ffn_m3_Z_align_min",
            "FFN_Q": "m4_Z_rot_joint_min",
        },
        "gen_val_ppl": common.summarize_array(gen_ppls),
        "gen_val_ce": common.summarize_array(gen_ces),
        "mem_train_acc": common.summarize_array(mem_tr_accs),
        "mem_val_ppl": common.summarize_array(mem_val_ppls),
        "mem_val_ce": common.summarize_array(mem_val_ces),
        "mem_val_ppl_clamped_at_exp20": bool(mem_ppl_clamped_any),
        "min_D_WH_across_runs": min_dwh_all,
        "gauge_max_diff": g_max,
        "gauge_c1_vo_max_diff": c1_vo_info,
        "gauge_c27_m4_E_bend_max_diff": float(max(g_c27_ebend)),
        "gauge_mc_nrot_pff_max_diff": float(max(g_diffs_mc)) if g_diffs_mc else None,
        "mem_separation": mem_sep,
        "means_gen_vs_mem": {
            k: {"gen": float(np.mean([r[k] for r in gen_dgs])), "mem": float(np.mean([r[k] for r in mem_dgs]))}
            for k in ("m4_dirichlet_wh", "res_rho_tot_sum", "res_stream_energy_ratio", "attn_qk_s4_min", "S_struct_trf")
        },
        "surgical_detection": surg,
        "quality_ladder_rows": ladder_rows,
        "quality_ladder_spearman_vs_ppl": ladder_corr,
    }


# ---------------------------------------------------------------------------
# V5: Grokking Early-Warning — 100% CAUSAL Online + Matched-Threshold Controls
# ---------------------------------------------------------------------------

def _build_grokking_frames(total_steps: int = 20000, n_frames: int = 40) -> List[int]:
    early = np.geomspace(10, 1500, 14)
    mid = np.linspace(1800, 10000, 18)
    late = np.linspace(10800, total_steps, n_frames - 1 - 14 - 18)
    steps = sorted({0} | {int(round(s)) for s in np.concatenate([early, mid, late])})
    while len(steps) < n_frames:
        steps.append(total_steps - (n_frames - len(steps)))
    return sorted(set(steps))[:n_frames]


def _find_causal_plateau_end(train_acc: Sequence[float], test_acc: Sequence[float], window: int = 4) -> Optional[int]:
    """Strictly causal plateau detection: first 4 consecutive frames with train>=0.99 & test<0.25."""
    consec = 0
    for i, (tr, te) in enumerate(zip(train_acc, test_acc)):
        if tr >= 0.99 and te < 0.25:
            consec += 1
            if consec >= window:
                return int(i)
        else:
            consec = 0
    return None


def _causal_trigger_step(
    steps: Sequence[int],
    metric_vals: Sequence[Optional[float]],
    plat_end_idx: int,
    direction: int,
    window: int = 4,
    k_sigma: float = 3.0,
) -> Dict[str, Any]:
    """100% CAUSAL online trigger using strictly past frames [0..t] (ZERO future info!)."""
    plat_idxs = list(range(plat_end_idx - window + 1, plat_end_idx + 1))
    plat_vals = [metric_vals[j] for j in plat_idxs]
    if any(v is None or not math.isfinite(float(v)) for v in plat_vals):
        return {"triggered": False, "reason": "missing_plateau_values"}
    pv = np.asarray([float(v) for v in plat_vals], dtype=np.float64)
    mu_p = float(np.mean(pv))
    sd_p = float(np.std(pv, ddof=1)) if pv.size > 1 else 0.0
    sd_eff = max(sd_p, 1e-4, 0.01 * abs(mu_p))
    thresh = k_sigma * sd_eff

    prev_hit = False
    for t_i in range(plat_end_idx + 1, len(steps)):
        val = metric_vals[t_i]
        if val is None or not math.isfinite(float(val)):
            prev_hit = False
            continue
        delta = float(val) - mu_p
        if direction == 0:
            hit = abs(delta) > thresh
        else:
            hit = (float(direction) * delta) > thresh
        if hit and prev_hit:
            return {
                "triggered": True,
                "t_trigger": float(steps[t_i]),
                "idx_trigger": int(t_i),
                "mu_plat": mu_p,
                "sigma_plat": sd_p,
                "sigma_eff": sd_eff,
                "direction": int(direction),
            }
        prev_hit = hit
    return {
        "triggered": False,
        "reason": "no_sustained_3sigma_crossing",
        "mu_plat": mu_p,
        "sigma_plat": sd_p,
        "sigma_eff": sd_eff,
        "direction": int(direction),
    }


def _matched_threshold_crossing(
    steps: Sequence[int],
    metric_vals: Sequence[Optional[float]],
    plat_end_idx: int,
    q: float,
    direction: int,
    window: int = 4,
) -> Optional[float]:
    """Retrospective exact matched-threshold progress crossing (same q for metric & test_acc!)."""
    if any(v is None or not math.isfinite(float(v)) for v in metric_vals):
        return None
    m = np.asarray([float(v) for v in metric_vals], dtype=np.float64)
    plat_vals = m[plat_end_idx - window + 1:plat_end_idx + 1]
    mu_p = float(np.mean(plat_vals))
    m_fin = float(np.mean(m[-3:]))
    exc = m_fin - mu_p
    if abs(exc) <= 1e-12:
        return None
    if direction != 0 and (direction * exc) <= 0.0:
        # Did not move in pre-declared direction
        return None
    prog = (m - mu_p) / exc
    for t_i in range(plat_end_idx + 1, len(steps)):
        if prog[t_i] >= q:
            return float(steps[t_i])
    return None


def _run_grokking_mod_p(
    p: int,
    n_pairs: int = 10,
    total_steps: int = 20000,
    wd: float = 1.0,
    lr: float = 3e-3,
    train_frac: float = 0.70,
    use_bias: bool = True,
    seed_base: int = 50000,
) -> Dict[str, Any]:
    print(f"\n[V5] Grokking Movie Z_{p} (3L ReLU d=64, bias={use_bias}, frac={train_frac}, wd={wd}, lr={lr}, {n_pairs} seeds, {total_steps} steps, 40 frames)...")
    frames = _build_grokking_frames(total_steps=total_steps, n_frames=40)
    frame_set = set(frames)

    e, _ = common.make_helmert_embedding(p, seed=seed_base)
    aa, bb = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    aa, bb = aa.ravel(), bb.ravel()
    x_all = np.concatenate([e[aa], e[bb]], axis=1).astype(np.float32)
    y_all = ((aa + bb) % p).astype(np.int64)
    d_in = x_all.shape[1]
    dims = [d_in, 64, 64, p]

    rng = np.random.default_rng(seed_base + 10)
    n_tot = p * p
    n_tr = int(round(train_frac * n_tot))
    perm = rng.permutation(n_tot)
    x_tr = torch.tensor(x_all[perm[:n_tr]], device=DEVICE)
    y_tr = torch.tensor(y_all[perm[:n_tr]], device=DEVICE)
    x_te = torch.tensor(x_all[perm[n_tr:]], device=DEVICE)
    y_te = torch.tensor(y_all[perm[n_tr:]], device=DEVICE)

    n_models = 2 * n_pairs
    torch.manual_seed(seed_base + 20)
    ws, bs_list, params = [], [], []
    n_layers = len(dims) - 1
    for l_i in range(n_layers):
        sc = math.sqrt(2.0 / dims[l_i]) if l_i < n_layers - 1 else math.sqrt(1.0 / dims[l_i])
        w = (torch.randn(n_models, dims[l_i + 1], dims[l_i], device=DEVICE) * sc).requires_grad_(True)
        ws.append(w)
        params.append(w)
        if use_bias:
            b = torch.zeros(n_models, dims[l_i + 1], device=DEVICE, requires_grad=True)
            bs_list.append(b)
            params.append(b)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98))

    xb_t = x_tr.unsqueeze(0).expand(n_models, -1, -1)
    yb_t = y_tr.unsqueeze(0).expand(n_models, -1)
    xt_t = x_te.unsqueeze(0).expand(n_models, -1, -1)
    yt_t = y_te.unsqueeze(0).expand(n_models, -1)

    rec_keys = (
        "train_acc", "test_acc", "param_l2_norm", "m1_kappa2_mean", "m3_Z_align_min",
        "m4_F_NL", "m4_E_bend", "m4_dirichlet_wh", "canon_scale_product",
        "S_struct", "probe_cka_l1", "probe_cka_l2", "z_core_l1", "z_core_l2",
    )
    per_seed: List[Dict[str, List[Optional[float]]]] = [{k: [] for k in rec_keys} for _ in range(n_pairs)]

    for step in range(total_steps + 1):
        if step in frame_set:
            with torch.no_grad():
                def _eval_batch(x_in: torch.Tensor, y_in: torch.Tensor) -> np.ndarray:
                    h = x_in
                    for l_i in range(n_layers):
                        h = torch.bmm(h, ws[l_i].transpose(1, 2))
                        if use_bias:
                            h = h + bs_list[l_i].unsqueeze(1)
                        if l_i < n_layers - 1:
                            h = F.relu(h)
                    return (h.argmax(dim=-1) == y_in).float().mean(dim=-1).cpu().numpy()

                tr_accs = _eval_batch(xb_t, yb_t)
                te_accs = _eval_batch(xt_t, yt_t)
                norm_sq = torch.zeros(n_pairs, device=DEVICE, dtype=torch.float64)
                for w in ws:
                    norm_sq += (w[:n_pairs].detach().double() ** 2).sum(dim=(1, 2))
                if use_bias:
                    for b in bs_list:
                        norm_sq += (b[:n_pairs].detach().double() ** 2).sum(dim=1)
                p_norms = torch.sqrt(norm_sq).cpu().numpy()

            for s in range(n_pairs):
                wa = [w[s].detach().cpu().double().numpy() for w in ws]
                wb = [w[n_pairs + s].detach().cpu().double().numpy() for w in ws]
                ba = [b[s].detach().cpu().double().numpy() for b in bs_list] if use_bias else None
                bb_s = [b[n_pairs + s].detach().cpu().double().numpy() for b in bs_list] if use_bias else None
                dg = smr.diagnose_mlp(wa, biases=ba, activation="relu", n_probes=1024, n_rot=8, seed=seed_base + s, device=DEVICE, dtype="float32")
                ck = smr.compute_probe_cka_overlap(wa, wb, bs_a=ba, bs_b=bb_s, activation="relu", n_probes=512, n_null=16, seed=seed_base + 500 + s, retain_frac=0.50, device=DEVICE, dtype="float32")

                ps = per_seed[s]
                ps["train_acc"].append(float(tr_accs[s]))
                ps["test_acc"].append(float(te_accs[s]))
                ps["param_l2_norm"].append(float(p_norms[s]))
                ps["m1_kappa2_mean"].append(dg["m1_kappa2_mean"])
                ps["m3_Z_align_min"].append(dg["m3_Z_align_min"])
                ps["m4_F_NL"].append(dg["m4_F_NL"])
                ps["m4_E_bend"].append(dg["m4_E_bend"])
                ps["m4_dirichlet_wh"].append(dg["m4_dirichlet_wh"])
                ps["canon_scale_product"].append(dg["canon_scale_product"])
                ps["S_struct"].append(dg["S_struct"])
                ps["probe_cka_l1"].append(float(ck["C_probe_per_layer"][0]))
                ps["probe_cka_l2"].append(float(ck["C_probe_per_layer"][1]))
                ps["z_core_l1"].append(float(ck["z_core_per_layer"][0]))
                ps["z_core_l2"].append(float(ck["z_core_per_layer"][1]))

        if step == total_steps:
            break
        h = xb_t
        for l_i in range(n_layers):
            h = torch.bmm(h, ws[l_i].transpose(1, 2))
            if use_bias:
                h = h + bs_list[l_i].unsqueeze(1)
            if l_i < n_layers - 1:
                h = F.relu(h)
        loss = F.cross_entropy(h.reshape(-1, p), yb_t.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    # Pre-declared signed directions (consistent with global metric polarity!)
    metric_dirs: Dict[str, int] = {
        "test_acc": +1,             # negative control (must give lead == 0!)
        "param_l2_norm": -1,        # negative control (weight decay shrinks norm)
        "m1_kappa2_mean": +1,       # negative control (single-layer spectral concentration)
        "z_core_l1": +1,
        "z_core_l2": +1,
        "m3_Z_align_min": +1,
        "m4_E_bend": +1,
        "m4_dirichlet_wh": -1,      # kept strictly consistent with Gen<Mem (-1)!
        "S_struct": +1,
        "canon_scale_product": -1,
    }

    plat_ends = [_find_causal_plateau_end(per_seed[s]["train_acc"], per_seed[s]["test_acc"], window=4) for s in range(n_pairs)]
    t_test_050 = [next((float(frames[i]) for i, v in enumerate(per_seed[s]["test_acc"]) if v is not None and v >= 0.50), None) for s in range(n_pairs)]
    test_causal_trigs = [
        (_causal_trigger_step(frames, per_seed[s]["test_acc"], plat_ends[s], direction=+1) if plat_ends[s] is not None else {"triggered": False, "reason": "no_plateau"})
        for s in range(n_pairs)
    ]
    test_q25 = [(_matched_threshold_crossing(frames, per_seed[s]["test_acc"], plat_ends[s], 0.25, +1) if plat_ends[s] is not None else None) for s in range(n_pairs)]
    test_q50 = [(_matched_threshold_crossing(frames, per_seed[s]["test_acc"], plat_ends[s], 0.50, +1) if plat_ends[s] is not None else None) for s in range(n_pairs)]

    causal_summary: Dict[str, Any] = {}
    matched_summary: Dict[str, Any] = {}
    per_seed_causal_t: Dict[str, List[Optional[float]]] = {}

    for mk, direc in metric_dirs.items():
        trigs = [
            (_causal_trigger_step(frames, per_seed[s][mk], plat_ends[s], direction=direc) if plat_ends[s] is not None else {"triggered": False, "reason": "no_plateau"})
            for s in range(n_pairs)
        ]
        per_seed_causal_t[mk] = [r.get("t_trigger") if r["triggered"] else None for r in trigs]

        leads_vs_te_causal = [
            float(test_causal_trigs[s]["t_trigger"] - trigs[s]["t_trigger"])
            for s in range(n_pairs)
            if test_causal_trigs[s]["triggered"] and trigs[s]["triggered"]
        ]
        leads_vs_te_050 = [
            float(t_test_050[s] - trigs[s]["t_trigger"])
            for s in range(n_pairs)
            if t_test_050[s] is not None and trigs[s]["triggered"]
        ]
        pw_c = common.paired_wilcoxon_stats(leads_vs_te_causal, [0.0] * len(leads_vs_te_causal), direction=+1)
        pw_050 = common.paired_wilcoxon_stats(leads_vs_te_050, [0.0] * len(leads_vs_te_050), direction=+1)

        causal_summary[mk] = {
            "direction": int(direc),
            "role": "negative_control" if mk in ("test_acc", "param_l2_norm", "m1_kappa2_mean") else "invariant",
            "n_triggered": sum(1 for r in trigs if r["triggered"]),
            "n_paired_vs_test_acc_causal": len(leads_vs_te_causal),
            "lead_vs_test_acc_causal": common.summarize_array(leads_vs_te_causal),
            "n_pos_vs_test_acc_causal": sum(1 for v in leads_vs_te_causal if v > 0.0),
            "wilcoxon_vs_test_acc_causal_p": pw_c["p_paired"],
            "lead_vs_test_acc_050": common.summarize_array(leads_vs_te_050),
            "wilcoxon_vs_test_acc_050_p": pw_050["p_paired"],
            "per_seed": trigs,
        }

        # Exact matched-threshold q=0.25 vs 0.25 and q=0.50 vs 0.50 (retrospective!)
        lq25, lq50 = [], []
        for s in range(n_pairs):
            if plat_ends[s] is None:
                continue
            tm25 = _matched_threshold_crossing(frames, per_seed[s][mk], plat_ends[s], 0.25, direc)
            tm50 = _matched_threshold_crossing(frames, per_seed[s][mk], plat_ends[s], 0.50, direc)
            if tm25 is not None and test_q25[s] is not None:
                lq25.append(float(test_q25[s] - tm25))
            if tm50 is not None and test_q50[s] is not None:
                lq50.append(float(test_q50[s] - tm50))
        matched_summary[mk] = {
            "direction": int(direc),
            "role": "negative_control" if mk in ("test_acc", "param_l2_norm", "m1_kappa2_mean") else "invariant",
            "q25_vs_q25": {
                "lead_steps": common.summarize_array(lq25),
                "n_pos": sum(1 for v in lq25 if v > 0.0),
                "wilcoxon_p": common.paired_wilcoxon_stats(lq25, [0.0] * len(lq25), direction=+1)["p_paired"],
            },
            "q50_vs_q50": {
                "lead_steps": common.summarize_array(lq50),
                "n_pos": sum(1 for v in lq50 if v > 0.0),
                "wilcoxon_p": common.paired_wilcoxon_stats(lq50, [0.0] * len(lq50), direction=+1)["p_paired"],
            },
        }

    # Explicit head-to-head paired comparison: invariant trigger vs negative controls (param_l2_norm & m1_kappa2_mean)
    vs_controls: Dict[str, Any] = {}
    for mk in ("z_core_l1", "z_core_l2", "m3_Z_align_min", "m4_E_bend", "m4_dirichlet_wh", "S_struct", "canon_scale_product"):
        # Positive diff = control triggers LATER than invariant (invariant leads control!)
        vs_norm = common.paired_wilcoxon_stats(per_seed_causal_t["param_l2_norm"], per_seed_causal_t[mk], direction=+1)
        vs_k2 = common.paired_wilcoxon_stats(per_seed_causal_t["m1_kappa2_mean"], per_seed_causal_t[mk], direction=+1)
        vs_controls[mk] = {"leads_param_l2_norm": vs_norm, "leads_m1_kappa2_mean": vs_k2}

    # Diagnostic only: unsigned two-sided D_WH excursion (discloses that D_WH RISES during grokking!)
    dwh_two_sided = [
        (_causal_trigger_step(frames, per_seed[s]["m4_dirichlet_wh"], plat_ends[s], direction=0) if plat_ends[s] is not None else {"triggered": False})
        for s in range(n_pairs)
    ]
    dwh_delta_mean = float(np.mean([
        per_seed[s]["m4_dirichlet_wh"][-1] - float(np.mean(per_seed[s]["m4_dirichlet_wh"][plat_ends[s] - 3:plat_ends[s] + 1]))
        for s in range(n_pairs) if plat_ends[s] is not None
    ]))

    movie_frames = []
    for fi, st in enumerate(frames):
        row: Dict[str, Any] = {"step": int(st)}
        for k in rec_keys:
            vals = [per_seed[s][k][fi] for s in range(n_pairs) if per_seed[s][k][fi] is not None]
            row[f"{k}_mean"] = float(np.mean(vals)) if vals else None
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        movie_frames.append(row)

    final_tr = float(np.mean([per_seed[s]["train_acc"][-1] for s in range(n_pairs)]))
    final_te = float(np.mean([per_seed[s]["test_acc"][-1] for s in range(n_pairs)]))
    n_grok = sum(1 for s in range(n_pairs) if max(per_seed[s]["test_acc"]) >= 0.70)
    print(f"  [Z_{p}] grokked={n_grok}/{n_pairs} final tr={final_tr:.3f} te={final_te:.3f} | D_WH_delta_from_plat={dwh_delta_mean:+.3f}")
    for mk in metric_dirs:
        cs = causal_summary[mk]
        ms = matched_summary[mk]
        c_med = cs["lead_vs_test_acc_causal"]["median"]
        q25_m = ms["q25_vs_q25"]["lead_steps"]["median"]
        q50_m = ms["q50_vs_q50"]["lead_steps"]["median"]
        print(
            f"    {mk:20s} ({cs['direction']:+d}) | causal_lead={c_med if c_med is not None else float('nan'):+7.0f} (n={cs['n_triggered']:2d}, pos={cs['n_pos_vs_test_acc_causal']:2d}, p={cs['wilcoxon_vs_test_acc_causal_p']}) "
            f"| match q25={q25_m if q25_m is not None else float('nan'):+7.0f} q50={q50_m if q50_m is not None else float('nan'):+7.0f}"
        )

    return {
        "p": p,
        "dims": dims,
        "wd": wd,
        "n_pairs": n_pairs,
        "n_grokked": n_grok,
        "final_train_acc": final_tr,
        "final_test_acc": final_te,
        "plateau_end_steps": [None if pe is None else int(frames[pe]) for pe in plat_ends],
        "detector_protocol": {
            "causal": "strictly past frames only: first 4 consecutive frames (train>=0.99, test<0.25) -> mu_plat/sigma_plat -> first subsequent 2 consecutive frames exceeding 3*sigma_eff in pre-declared direction (zero m_final, zero future look-ahead)",
            "matched_threshold": "retrospective_matched_threshold: exact same q (0.25 vs 0.25 and 0.50 vs 0.50) for metric and test_acc",
        },
        "causal_lead_summary": causal_summary,
        "matched_threshold_summary": matched_summary,
        "causal_invariant_vs_controls": vs_controls,
        "m4_dirichlet_wh_unsigned_diagnostic": {
            "note": "diagnostic_only (excluded from signed gate): D_WH RISES during grokking as circuit nonlinearity increases",
            "mean_delta_final_minus_plat": dwh_delta_mean,
            "n_triggered_two_sided": sum(1 for r in dwh_two_sided if r["triggered"]),
        },
        "frames": movie_frames,
    }


def run_v5() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    z17 = _run_grokking_mod_p(17, n_pairs=10, total_steps=20000, wd=1.0, lr=3e-3, train_frac=0.70, use_bias=True, seed_base=50000)
    z23 = _run_grokking_mod_p(23, n_pairs=10, total_steps=20000, wd=1.0, lr=3e-3, train_frac=0.60, use_bias=True, seed_base=52000)

    # Sanity check: test_acc MUST have exact 0.0 lead against itself!
    for ds_r in (z17, z23):
        ta_med = ds_r["causal_lead_summary"]["test_acc"]["lead_vs_test_acc_causal"]["median"]
        assert ta_med == 0.0, f"Causal detector bug: test_acc self-lead = {ta_med}"

    # Honest gate:
    # - CORROBORATED requires at least one invariant to causally lead test_acc (med>0, p<0.01, n_pos>=8)
    #   AND causally beat BOTH negative controls (param_l2_norm & m1_kappa2_mean, p<0.05) on BOTH Z_17 and Z_23!
    # - PARTIAL if an invariant causally leads test_acc (p<0.05) on both tasks, even if it does NOT beat controls.
    # - REFUTED otherwise.
    inv_keys = ("z_core_l1", "z_core_l2", "m3_Z_align_min", "m4_E_bend", "m4_dirichlet_wh", "S_struct", "canon_scale_product")
    beats_te_both = []
    beats_ctrls_both = []
    for mk in inv_keys:
        ok_te_05 = all(
            (ds_r["causal_lead_summary"][mk]["lead_vs_test_acc_causal"]["median"] or -1e9) > 0
            and (ds_r["causal_lead_summary"][mk]["wilcoxon_vs_test_acc_causal_p"] or 1.0) < 0.05
            for ds_r in (z17, z23)
        )
        ok_te_01 = all(
            (ds_r["causal_lead_summary"][mk]["lead_vs_test_acc_causal"]["median"] or -1e9) > 0
            and (ds_r["causal_lead_summary"][mk]["wilcoxon_vs_test_acc_causal_p"] or 1.0) < 0.01
            and ds_r["causal_lead_summary"][mk]["n_pos_vs_test_acc_causal"] >= 8
            for ds_r in (z17, z23)
        )
        ok_ctrl = all(
            (ds_r["causal_invariant_vs_controls"][mk]["leads_param_l2_norm"]["diff_median"] or -1e9) > 0
            and (ds_r["causal_invariant_vs_controls"][mk]["leads_param_l2_norm"]["p_paired"] or 1.0) < 0.05
            and (ds_r["causal_invariant_vs_controls"][mk]["leads_m1_kappa2_mean"]["diff_median"] or -1e9) > 0
            and (ds_r["causal_invariant_vs_controls"][mk]["leads_m1_kappa2_mean"]["p_paired"] or 1.0) < 0.05
            for ds_r in (z17, z23)
        )
        if ok_te_05:
            beats_te_both.append(mk)
        if ok_te_01 and ok_ctrl:
            beats_ctrls_both.append(mk)

    verdict = "CORROBORATED" if beats_ctrls_both else ("PARTIAL" if beats_te_both else "REFUTED")
    print(f"[V5 Grokking Early-Warning] Verdict={verdict} | beats_test_acc_both={beats_te_both} beats_controls_both={beats_ctrls_both} ({time.time() - t0:.1f}s)")
    summary = {
        "criterion": "V5",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "Z_17": {k: v for k, v in z17.items() if k != "frames"},
        "Z_23": {k: v for k, v in z23.items() if k != "frames"},
        "gate_checks": {
            "test_acc_self_lead_exact_zero": True,
            "invariants_causally_lead_test_acc_both_tasks_p05": beats_te_both,
            "invariants_causally_beat_both_controls_both_tasks": beats_ctrls_both,
        },
    }
    movies = {"grokking_Z17": z17["frames"], "grokking_Z23": z23["frames"]}
    return summary, movies


# ---------------------------------------------------------------------------
# V6: Movies #2 (FMNIST ResMLP Bifurcation) & #3 (Shakespeare Char-GPT)
# ---------------------------------------------------------------------------

def _build_fmnist_early_frames(total_steps: int = 1800, n_frames: int = 30) -> List[int]:
    """Finer early step schedule [0, 2, 5, 10, 20, 40, 80, 120, ..., 1800] (exact 30 frames)."""
    early = [0, 2, 5, 10, 20, 40, 80, 120]
    rest = [int(round(s)) for s in np.linspace(180, total_steps, n_frames - len(early))]
    frames = sorted(set(early + rest))
    assert len(frames) == n_frames, f"Expected {n_frames} frames, got {len(frames)}"
    return frames


def _v6_fmnist_bifurcation_movie(fm: Dict[str, Any], n_seeds: int = 5, total_steps: int = 1800, n_frames: int = 30) -> Dict[str, Any]:
    batch_size = 512
    lr = 4e-3
    wd = 0.02
    print(f"\n[V6-M2] Fashion-MNIST ResMLP Bifurcation Movie (d=64, N={n_seeds}, {n_frames} frames, matched steps={total_steps} lr={lr} wd={wd} bs={batch_size})...")
    p64 = ds.fit_pca_features(fm["X_train"], fm["X_test"], n_components=64)
    z_tr = torch.tensor(p64["Z_train"], device=DEVICE)
    z_te = torch.tensor(p64["Z_test"], device=DEVICE)
    y_tr = torch.tensor(fm["y_train"], dtype=torch.long, device=DEVICE)
    y_te = torch.tensor(fm["y_test"], dtype=torch.long, device=DEVICE)

    frames = _build_fmnist_early_frames(total_steps=total_steps, n_frames=n_frames)
    frame_set = set(frames)
    n_gen = int(z_tr.shape[0])
    n_mem = 2000
    rng = np.random.default_rng(60000)

    gen_mods, mem_mods, gen_opts, mem_opts, gen_scheds, mem_scheds, mem_data = [], [], [], [], [], [], []
    for s in range(n_seeds):
        torch.manual_seed(60100 + s)
        mg = smr.SmallResMLP(64, 64, 10, n_blocks=4, d_hidden=64, activation="relu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True).to(DEVICE)
        og = torch.optim.AdamW(mg.parameters(), lr=lr, weight_decay=wd)
        sg = torch.optim.lr_scheduler.CosineAnnealingLR(og, T_max=total_steps, eta_min=lr * 0.1)
        gen_mods.append(mg); gen_opts.append(og); gen_scheds.append(sg)

        idx_m = torch.tensor(rng.choice(n_gen, size=n_mem, replace=False), device=DEVICE)
        ym = torch.tensor(rng.integers(0, 10, size=n_mem), dtype=torch.long, device=DEVICE)
        mem_data.append((z_tr[idx_m], ym))
        torch.manual_seed(60200 + s)
        mm = smr.SmallResMLP(64, 64, 10, n_blocks=4, d_hidden=64, activation="relu", bias=False, eps=1e-10, norm_affine=False, use_final_norm=True).to(DEVICE)
        om = torch.optim.AdamW(mm.parameters(), lr=lr, weight_decay=wd)
        sm_s = torch.optim.lr_scheduler.CosineAnnealingLR(om, T_max=total_steps, eta_min=lr * 0.1)
        mem_mods.append(mm); mem_opts.append(om); mem_scheds.append(sm_s)

    movie_rows = []
    for step in range(total_steps + 1):
        if step in frame_set:
            gd, md = [], []
            g_te_a, m_tr_a, m_te_a, g_tr_a = [], [], [], []
            for s in range(n_seeds):
                mg, mm = gen_mods[s], mem_mods[s]
                mg.eval(); mm.eval()
                with torch.no_grad():
                    g_te_a.append(float((mg(z_te[:2000]).argmax(-1) == y_te[:2000]).float().mean().item()))
                    g_tr_a.append(float((mg(z_tr[:2000]).argmax(-1) == y_tr[:2000]).float().mean().item()))
                    xm, ym = mem_data[s]
                    m_tr_a.append(float((mm(xm).argmax(-1) == ym).float().mean().item()))
                    m_te_a.append(float((mm(z_te[:2000]).argmax(-1) == y_te[:2000]).float().mean().item()))
                gd.append(smr.diagnose_resmlp(mg, n_probes=256, n_rot=6, seed=60500 + s, device=DEVICE, dtype="float32"))
                md.append(smr.diagnose_resmlp(mm, n_probes=256, n_rot=6, seed=60600 + s, device=DEVICE, dtype="float32"))
                mg.train(); mm.train()

            au_dwh = common.auroc_stats([r["m4_dirichlet_wh"] for r in gd], [r["m4_dirichlet_wh"] for r in md], expected_direction=-1)["auroc_signed"]
            au_rho = common.auroc_stats([r["res_rho_sum"] for r in gd], [r["res_rho_sum"] for r in md], expected_direction=-1)["auroc_signed"]
            movie_rows.append({
                "step": int(step),
                "gen_epochs": float(step * batch_size / n_gen),
                "mem_epochs": float(step * batch_size / n_mem),
                "gen_train_acc": float(np.mean(g_tr_a)), "gen_test_acc": float(np.mean(g_te_a)),
                "mem_train_acc": float(np.mean(m_tr_a)), "mem_test_acc": float(np.mean(m_te_a)),
                "gen_D_WH_mean": float(np.mean([r["m4_dirichlet_wh"] for r in gd])),
                "mem_D_WH_mean": float(np.mean([r["m4_dirichlet_wh"] for r in md])),
                "gen_rho_sum_mean": float(np.mean([r["res_rho_sum"] for r in gd])),
                "mem_rho_sum_mean": float(np.mean([r["res_rho_sum"] for r in md])),
                "gen_S_struct_mean": float(np.mean([r["S_struct_res"] for r in gd])),
                "mem_S_struct_mean": float(np.mean([r["S_struct_res"] for r in md])),
                "gen_alpha_hill_mean": float(np.mean([r["htsr_alpha_hill_mean"] for r in gd if r["htsr_alpha_hill_mean"] is not None])),
                "mem_alpha_hill_mean": float(np.mean([r["htsr_alpha_hill_mean"] for r in md if r["htsr_alpha_hill_mean"] is not None])),
                "auroc_D_WH_signed": au_dwh,
                "auroc_rho_sum_signed": au_rho,
            })

        if step == total_steps:
            break
        idx_g = torch.randint(0, n_gen, (batch_size,), device=DEVICE)
        for s in range(n_seeds):
            og, sg, mg = gen_opts[s], gen_scheds[s], gen_mods[s]
            loss_g = F.cross_entropy(mg(z_tr[idx_g]), y_tr[idx_g])
            og.zero_grad(set_to_none=True); loss_g.backward(); og.step(); sg.step()

            om, sm_s, mm = mem_opts[s], mem_scheds[s], mem_mods[s]
            xm, ym = mem_data[s]
            idx_m = torch.randint(0, n_mem, (batch_size,), device=DEVICE)
            loss_m = F.cross_entropy(mm(xm[idx_m]), ym[idx_m])
            om.zero_grad(set_to_none=True); loss_m.backward(); om.step(); sm_s.step()

    sep_dwh_row = next((r for r in movie_rows if r["auroc_D_WH_signed"] >= 0.90), None)
    sep_rho_row = next((r for r in movie_rows if r["auroc_rho_sum_signed"] >= 0.90), None)
    t_sep_dwh = None if sep_dwh_row is None else sep_dwh_row["step"]
    t_sep_rho = None if sep_rho_row is None else sep_rho_row["step"]
    final = movie_rows[-1]
    print(
        f"  [M2] final gen_te={final['gen_test_acc']:.3f} mem_tr={final['mem_train_acc']:.3f} | "
        f"AUROC(D_WH)={final['auroc_D_WH_signed']:.3f} (t_sep={t_sep_dwh}, gen_te={sep_dwh_row['gen_test_acc'] if sep_dwh_row else None}, "
        f"mem_tr={sep_dwh_row['mem_train_acc'] if sep_dwh_row else None}, mem_ep={sep_dwh_row['mem_epochs'] if sep_dwh_row else None}) "
        f"AUROC(rho)={final['auroc_rho_sum_signed']:.3f} (t_sep={t_sep_rho})"
    )
    return {
        "n_seeds": n_seeds,
        "n_frames": len(movie_rows),
        "frame_steps": frames,
        "n_gen": n_gen,
        "n_mem": n_mem,
        "sample_size_ratio_gen_over_mem": float(n_gen / n_mem),
        "memorizer_type": "random_label_memorizer",
        "optimization_recipe": {"steps": total_steps, "lr": lr, "wd": wd, "batch_size": batch_size, "matched_exactly": True},
        "t_sep_D_WH_auroc_090": t_sep_dwh,
        "state_at_t_sep_D_WH": None if sep_dwh_row is None else {
            "step": sep_dwh_row["step"],
            "gen_epochs": sep_dwh_row["gen_epochs"],
            "mem_epochs": sep_dwh_row["mem_epochs"],
            "gen_test_acc": sep_dwh_row["gen_test_acc"],
            "mem_train_acc": sep_dwh_row["mem_train_acc"],
        },
        "t_sep_rho_sum_auroc_090": t_sep_rho,
        "final_auroc_D_WH": final["auroc_D_WH_signed"],
        "final_auroc_rho_sum": final["auroc_rho_sum_signed"],
        "frames": movie_rows,
    }


def _v6_shakespeare_emergence_movie(sh: Dict[str, Any], n_seeds: int = 5, total_steps: int = 4500, n_frames: int = 30) -> Dict[str, Any]:
    print(f"\n[V6-M3] Tiny-Shakespeare 2L Char-GPT Emergence Movie (d=32, H=2, N={n_seeds}, {n_frames} frames, STRICT SIGNED GATE)...")
    tr_ids = torch.tensor(sh["train_ids"], dtype=torch.long, device=DEVICE)
    val_ids = torch.tensor(sh["val_ids"], dtype=torch.long, device=DEVICE)
    v_sz = int(sh["vocab_size"])
    seq_len = 64
    diag_seq_len = 8

    frames = sorted(set(int(round(s)) for s in np.linspace(0, total_steps, n_frames)))
    frame_set = set(frames)

    mods, opts, scheds = [], [], []
    for s in range(n_seeds):
        torch.manual_seed(62000 + s)
        m = smr.SmallCharGPT(vocab_size=v_sz, d_model=32, n_heads=2, n_layers=2, d_ff=64, max_seq_len=seq_len, activation="gelu", bias=False, eps=1e-10, norm_affine=True, use_final_norm=True).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.02)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=3e-4)
        mods.append(m); opts.append(opt); scheds.append(sch)

    # STRICTLY SIGNED pre-declared structural health metrics (expected rho < 0 vs val_ppl!)
    signed_health_keys = (
        "S_struct_trf", "attn_qk_E_min", "attn_vo_E_min",
        "ffn_m3_Z_align_min", "m4_Z_rot_joint_min", "z_core_l2",
    )
    # Explicitly excluded non-monotone / functional-roughness diagnostics (never credited in opposite sign!)
    diagnostic_excluded_keys = (
        "m4_dirichlet_wh", "attn_qk_s4_min", "attn_vo_s4_min",
        "attn_head_sharp_mean", "res_rho_tot_sum", "htsr_alpha_hill_mean",
    )
    diag_track_keys = tuple(k for k in (*signed_health_keys, *diagnostic_excluded_keys) if k not in ("z_core_l2", "htsr_alpha_hill_mean"))

    movie_rows = []
    min_dwh_seen = float("inf")
    for step in range(total_steps + 1):
        if step in frame_set:
            vppls, tppls, hills, pnorms = [], [], [], []
            diags = []
            for s in range(n_seeds):
                m = mods[s]
                vp, _, _, _ = _eval_lm(m, val_ids, seq_len=seq_len, n_batches=4, bs=128, seed=777)
                tp, _, _, _ = _eval_lm(m, tr_ids, seq_len=seq_len, n_batches=2, bs=128, seed=888)
                vppls.append(vp)
                tppls.append(tp)
                pnorms.append(_param_l2_norm(m))
                d_r = smr.diagnose_transformer(m, seq_len=diag_seq_len, n_probes=64, n_rot=6, seed=62500 + s, compute_m4=True, device=DEVICE, dtype="float32")
                diags.append(d_r)
                if d_r["m4_dirichlet_wh"] is not None:
                    min_dwh_seen = min(min_dwh_seen, float(d_r["m4_dirichlet_wh"]))
                ah = _mean_htsr_alpha_hill(m)
                if ah is not None:
                    hills.append(ah)
                m.train()

            # Pairwise z_core_l2 across independent seeds (0,1) and (2,3)
            z2_vals = []
            for i_a, i_b in ((0, 1), (2, 3)):
                ck = smr.compute_probe_cka_overlap(mods[i_a], mods[i_b], discrete_tokens=True, seq_len=diag_seq_len, n_probes=256, n_null=8, seed=62800 + i_a, retain_frac=0.50, device=DEVICE, dtype="float32")
                if len(ck["z_core_per_layer"]) >= 2:
                    z2_vals.append(float(ck["z_core_per_layer"][1]))
                mods[i_a].train(); mods[i_b].train()

            row: Dict[str, Any] = {
                "step": int(step),
                "param_l2_norm": float(np.mean(pnorms)),
                "train_ppl": float(np.mean(tppls)),
                "val_ppl": float(np.mean(vppls)),
                "z_core_l2": float(np.mean(z2_vals)) if z2_vals else None,
                "htsr_alpha_hill_mean": float(np.mean(hills)) if hills else None,
            }
            for k in diag_track_keys:
                vals = [d[k] for d in diags if d.get(k) is not None]
                row[k] = float(np.mean(vals)) if vals else None
            movie_rows.append(row)

        if step == total_steps:
            break
        for s in range(n_seeds):
            xb, yb = _sample_lm_batch(tr_ids, 64, seq_len)
            loss = F.cross_entropy(mods[s](xb).reshape(-1, v_sz), yb.reshape(-1))
            opts[s].zero_grad(set_to_none=True); loss.backward(); opts[s].step(); scheds[s].step()

    vppls_f = [r["val_ppl"] for r in movie_rows]
    steps_f = [float(r["step"]) for r in movie_rows]
    norms_f = [r["param_l2_norm"] for r in movie_rows]
    dppl = np.diff(vppls_f).tolist()

    def _corr_bundle(key: str, expected_sign: Optional[int], in_gate: bool) -> Dict[str, Any]:
        vals = [r[key] for r in movie_rows]
        raw = common.spearman_pair(vppls_f, vals)
        dvals = np.diff(np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)).tolist()
        diff_c = common.spearman_pair(dppl, [None if not math.isfinite(x) else float(x) for x in dvals])
        part_c = common.partial_spearman_two_covs(vppls_f, vals, steps_f, norms_f)
        return {
            "in_signed_health_gate": in_gate,
            "expected_rho_sign": expected_sign,
            "rho": raw["rho"],
            "raw_p_autocorrelated_descriptive_only": raw["p"],
            "rho_diff": diff_c["rho"],
            "p_diff": diff_c["p"],
            "rho_partial_step_norm": part_c["rho"],
            "p_partial_step_norm": part_c["p"],
            "n_frames": raw["n"],
        }

    health_corrs = {k: _corr_bundle(k, -1, True) for k in signed_health_keys}
    diag_corrs = {k: _corr_bundle(k, None, False) for k in diagnostic_excluded_keys}
    baseline_corrs = {k: _corr_bundle(k, None, False) for k in ("step", "param_l2_norm")}

    print(f"  [M3] start_ppl={vppls_f[0]:.1f} -> final_ppl={vppls_f[-1]:.2f} | min_D_WH={min_dwh_seen:.3f}")
    print("    SIGNED HEALTH (exp rho < 0):")
    for k, v in health_corrs.items():
        print(f"      {k:20s}: rho={v['rho']:+.3f} | rho_diff={v['rho_diff']:+.3f} (p={v['p_diff']:.3f}) | partial={v['rho_partial_step_norm'] if v['rho_partial_step_norm'] is not None else float('nan'):+.3f}")
    print("    EXCLUDED DIAG (not gated):", {k: (None if v["rho"] is None else round(v["rho"], 3)) for k, v in diag_corrs.items()})
    print("    BASELINES:", {k: (None if v["rho"] is None else round(v["rho"], 3)) for k, v in baseline_corrs.items()})

    return {
        "n_seeds": n_seeds,
        "n_frames": len(movie_rows),
        "start_val_ppl": vppls_f[0],
        "final_val_ppl": vppls_f[-1],
        "min_D_WH_across_frames": min_dwh_seen,
        "pseudo_replication_note": "Raw 30-frame trajectory Spearman p-values are autocorrelated descriptive-only; use rho_diff, rho_partial_step_norm, and V2's 12 independent checkpoints for valid cross-model inference.",
        "signed_health_spearman_vs_val_ppl": health_corrs,
        "diagnostic_excluded_from_gate": diag_corrs,
        "baseline_controls": baseline_corrs,
        "frames": movie_rows,
    }


def run_v6(fm: Dict[str, Any], sh: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.time()
    m2 = _v6_fmnist_bifurcation_movie(fm, n_seeds=5, total_steps=1800, n_frames=30)
    m3 = _v6_shakespeare_emergence_movie(sh, n_seeds=5, total_steps=4500, n_frames=30)

    # STRICT SIGNED GATE (ZERO abs(rho)!):
    # Requires negative rho <= -0.80 AND detrended rho_diff < 0 (p_diff < 0.05) on >= 2 signed health metrics!
    m2_ok = m2["final_auroc_D_WH"] >= 0.90 and m2["t_sep_D_WH_auroc_090"] is not None
    hc = m3["signed_health_spearman_vs_val_ppl"]
    m3_raw_signed_cnt = sum(1 for v in hc.values() if v["rho"] is not None and v["rho"] <= -0.80)
    m3_detrended_signed_cnt = sum(
        1 for v in hc.values()
        if v["rho"] is not None and v["rho"] <= -0.80 and v["rho_diff"] is not None and v["rho_diff"] < 0.0 and v["p_diff"] is not None and v["p_diff"] < 0.05
    )
    m3_best_neg_rho = min((v["rho"] for v in hc.values() if v["rho"] is not None), default=0.0)

    if m2["final_auroc_D_WH"] < 0.75 or m3_best_neg_rho > -0.40:
        verdict = "REFUTED"
    elif m2_ok and m3_detrended_signed_cnt >= 2:
        verdict = "CORROBORATED"
    else:
        verdict = "PARTIAL"

    print(f"[V6 Movies #2 & #3] Verdict={verdict} | m3_raw_signed_cnt={m3_raw_signed_cnt} m3_detrended_signed_cnt={m3_detrended_signed_cnt} ({time.time() - t0:.1f}s)")
    summary = {
        "criterion": "V6",
        "verdict": verdict,
        "elapsed_sec": time.time() - t0,
        "movie2_fmnist_bifurcation": {k: v for k, v in m2.items() if k != "frames"},
        "movie3_shakespeare_emergence": {k: v for k, v in m3.items() if k != "frames"},
        "gate_checks": {
            "m2_ok": m2_ok,
            "m3_raw_signed_cnt_rho_le_neg080": m3_raw_signed_cnt,
            "m3_detrended_signed_cnt": m3_detrended_signed_cnt,
            "m3_best_signed_rho": m3_best_neg_rho,
            "signed_gate_zero_abs_rho": True,
        },
    }
    movies = {"fmnist_bifurcation": m2["frames"], "shakespeare_emergence": m3["frames"]}
    return summary, movies


def main() -> None:
    t_all = time.time()
    print(f"=== Suite 2 (V2, V5, V6 — audit-revised) on {torch.cuda.get_device_name(0)} | smr v{smr.__version__} ===")
    fm = ds.load_fashion_mnist(normalize=True)
    sh = ds.load_tiny_shakespeare(train_frac=0.90)

    v2 = run_v2(sh)
    v5, m1 = run_v5()
    v6, m23 = run_v6(fm, sh)

    movies_out = {
        "small_matrix_rmt_version": smr.__version__,
        **m1,
        **m23,
    }
    common.save_json_strict(str(MOVIES_PATH), movies_out)

    out = {
        "suite": "exp_v2_2_real_gpt_and_dynamics",
        "device": torch.cuda.get_device_name(0),
        "small_matrix_rmt_version": smr.__version__,
        "V2": v2,
        "V5": v5,
        "V6": v6,
        "dynamics_movies_path": "results/v2/dynamics_movies.json",
        "total_elapsed_sec": time.time() - t_all,
    }
    common.save_json_strict(str(OUT_PATH), out)
    print(f"\nSaved {OUT_PATH} and {MOVIES_PATH} ({out['total_elapsed_sec']:.1f}s total).")
    print("Verdicts:", {k: out[k]["verdict"] for k in ("V2", "V5", "V6")})


if __name__ == "__main__":
    main()
