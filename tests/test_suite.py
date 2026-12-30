"""Comprehensive verification suite for small_matrix_rmt.

Run with either:
    python tests/test_suite.py
or:
    pytest tests/test_suite.py
"""

from __future__ import annotations

import json
import math
import unittest

import numpy as np
import torch
import torch.nn as nn

from small_matrix_rmt import (
    SmallMLP,
    SmallResMLP,
    SmallTransformer,
    align_networks_gauge,
    apply_attention_broken_permutation,
    apply_attention_head_gl_gauge,
    apply_attention_head_permutation,
    apply_full_gauge_transform,
    apply_layer_k_reset,
    apply_one_sided_permutation,
    apply_paired_orthogonal_rotation,
    apply_residual_block_permutation,
    canonical_balance_attention_head,
    canonical_balance_mlp,
    canonical_balance_resmlp,
    cho_saul_f_nl_null,
    compute_component_overlap_resmlp,
    compute_component_overlap_transformer,
    compute_composition_alignment,
    compute_concept_core_overlap,
    compute_continuous_structural_score,
    compute_m3_cross_layer_alignment,
    compute_m4_module,
    compute_m4_nonlinear_folding,
    compute_self_contained_overlap_null,
    diagnose_mlp,
    diagnose_model,
    diagnose_resmlp,
    diagnose_transformer,
    predict_optimal_reset_layer,
    wishart_kappa2_null,
)

DEVICE = "cpu"
TOL_INV = 1e-12
TOL_STRICT = 1e-13


def _make_structured_mlp_weights(dims, seed=42, scale=0.8):
    """Build strongly cross-layer aligned MLP weights (valid |Z_align| > 4 at every interface)."""
    rng = np.random.default_rng(seed)
    ws = []
    # Shared dominant orthogonal frame across layers creates strong off-diagonal Gram coupling.
    prev_out_frame = None
    for idx in range(len(dims) - 1):
        d_in = dims[idx]
        d_out = dims[idx + 1]
        if prev_out_frame is None:
            w = rng.standard_normal((d_out, d_in)) * (scale / math.sqrt(d_in))
        else:
            # Make incoming columns of W_{l+1} share the pairwise Gram structure of W_l rows!
            b_prev = ws[-1]
            r_norms = np.linalg.norm(b_prev, axis=1, keepdims=True)
            r_hat = b_prev / np.maximum(r_norms, 1e-12)
            # Embed structured correlation aligned with neuron ordering + modest noise.
            if d_out == 1:
                w = np.ones((1, d_in)) * (scale / math.sqrt(d_in))
            else:
                base = rng.standard_normal((d_out, d_in)) * 0.25
                proj = rng.standard_normal((d_out, r_hat.shape[1])) @ r_hat.T
                w = (proj + base) * (scale / math.sqrt(d_in))
        ws.append(w)
        prev_out_frame = w
    return ws


def _assert_json_safe(d: dict) -> None:
    s = json.dumps(d, allow_nan=False)
    assert isinstance(s, str) and len(s) > 2


def _assert_metrics_close(a: dict, b: dict, keys, tol: float = TOL_INV) -> None:
    for k in keys:
        va, vb = a.get(k), b.get(k)
        if va is None or vb is None:
            assert va is None and vb is None, f"None mismatch on {k}: {va} vs {vb}"
        else:
            denom = max(1.0, abs(float(va)), abs(float(vb)))
            diff = abs(float(va) - float(vb)) / denom
            assert diff < tol, f"Key {k} drifted: {va} vs {vb} (rel diff {diff:.3e} >= {tol:.3e})"


class TestMLPGaugeAndSpoofs(unittest.TestCase):
    DETERMINISTIC_KEYS = [
        "m1_kappa2_mean",
        "m1_kappa2_max",
        "m1_PR_ratio_mean",
        "m1_Z_kappa2_mean",
        "m2_K_ent_max",
        "m2_K_ent_mean",
        "m2_K_Gram_mean",
        "m3_Z_align_max",
        "m3_Z_align_min",
        "m3_Z_align_RMS",
        "m3_r_eff_prod_mean",
        "m4_F_NL",
        "m4_r_bend",
        "m4_r_bend_ratio",
        "m4_E_bend",
        "m4_d2_E_bend",
    ]
    ROT_KEYS = [
        "m4_Z_rot_energy_max",
        "m4_Z_rot_energy_min",
        "continuous_structural_score",
        "legacy_table2_score",
    ]

    def test_s1_s2_s3_full_gauge_invariance_unbiased_and_biased(self):
        rng = np.random.default_rng(101)
        for dims in ((16, 16, 16, 1), (12, 16, 16, 16, 2)):
            for use_bias in (False, True):
                ws = [rng.standard_normal((dims[i + 1], dims[i])) / math.sqrt(dims[i]) for i in range(len(dims) - 1)]
                bs = (
                    [rng.standard_normal(dims[i + 1]) * 0.25 for i in range(len(dims) - 1)]
                    if use_bias
                    else None
                )
                d_orig = diagnose_mlp(
                    ws, biases=bs, activation="relu", n_probes=512, n_rot=8, n_null_samples=64, seed=7, device=DEVICE
                )
                _assert_json_safe(d_orig)

                # Full G_full = (P_l, D_l, gamma_l): all deterministic metrics invariant to < 1e-12.
                ws_g, bs_g, _ = apply_full_gauge_transform(
                    ws,
                    biases=bs,
                    seed=202,
                    scale_log10_range=8.0,
                    gamma_log10_range=2.0,
                )
                d_gauge = diagnose_mlp(
                    ws_g, biases=bs_g, activation="relu", n_probes=512, n_rot=8, n_null_samples=64, seed=7, device=DEVICE
                )
                _assert_json_safe(d_gauge)
                _assert_metrics_close(d_orig, d_gauge, self.DETERMINISTIC_KEYS, tol=TOL_INV)

                # Scale-only (D_l, gamma_l) with P_l = I: even fixed-seed finite-n_rot Z_rot & scores match to < 1e-12!
                id_perms = [np.arange(dims[i], dtype=np.int64) for i in range(1, len(dims) - 1)]
                ws_s, bs_s, _ = apply_full_gauge_transform(
                    ws,
                    biases=bs,
                    perms=id_perms,
                    seed=203,
                    scale_log10_range=8.0,
                    gamma_log10_range=2.0,
                )
                d_scale = diagnose_mlp(
                    ws_s, biases=bs_s, activation="relu", n_probes=512, n_rot=8, n_null_samples=64, seed=7, device=DEVICE
                )
                _assert_metrics_close(d_orig, d_scale, self.DETERMINISTIC_KEYS + self.ROT_KEYS, tol=TOL_INV)

                # Confirm raw HTSR genuinely breaks under D_l while canonical suite stays invariant.
                self.assertGreater(
                    abs(d_orig["htsr_alpha_hill_mean"] - d_gauge["htsr_alpha_hill_mean"]),
                    1e-2,
                )

    def test_leaky_relu_full_gauge_invariance(self):
        rng = np.random.default_rng(303)
        dims = (10, 12, 12, 1)
        ws = [rng.standard_normal((dims[i + 1], dims[i])) / math.sqrt(dims[i]) for i in range(len(dims) - 1)]
        bs = [rng.standard_normal(dims[i + 1]) * 0.2 for i in range(len(dims) - 1)]
        ws_g, bs_g, _ = apply_full_gauge_transform(ws, bs, seed=404, scale_log10_range=6.0)
        d0 = diagnose_mlp(ws, bs, activation="leaky_relu", negative_slope=0.1, n_probes=512, n_rot=8, n_null_samples=64, seed=5, device=DEVICE)
        d1 = diagnose_mlp(ws_g, bs_g, activation="leaky_relu", negative_slope=0.1, n_probes=512, n_rot=8, n_null_samples=64, seed=5, device=DEVICE)
        _assert_metrics_close(d0, d1, self.DETERMINISTIC_KEYS, tol=TOL_INV)

    def test_s3_adversarial_spoofs_and_s4b_antipodal_folding(self):
        rng = np.random.default_rng(505)
        d = 16
        # Diagonal entry spike spoof
        ws_spike = [rng.standard_normal((d, d)) * 0.05 for _ in range(2)] + [rng.standard_normal((1, d)) * 0.05]
        ws_spike[0][0, 0] = 50.0
        ws_spike[1][0, 0] = 50.0
        ws_spike[2][0, 0] = 50.0
        d_spike = diagnose_mlp(ws_spike, n_probes=512, n_rot=8, n_null_samples=64, seed=1, device=DEVICE)
        _assert_json_safe(d_spike)
        self.assertGreater(d_spike["m2_K_ent_max"], 10.0)
        self.assertLess(d_spike["continuous_structural_score"], 0.15)
        self.assertLess(d_spike["legacy_table2_score"], 0.10)

        # Rank-1 linear spike spoof
        u = rng.standard_normal((d, 1))
        v = rng.standard_normal((1, d))
        ws_r1 = [u @ v, u @ v, v]
        d_r1 = diagnose_mlp(ws_r1, n_probes=512, n_rot=8, n_null_samples=64, seed=2, device=DEVICE)
        _assert_json_safe(d_r1)
        self.assertLess(d_r1["m4_r_bend"], 1.5)
        self.assertLess(d_r1["legacy_table2_score"], 0.10)

        # S4b: Pure antipodal even folding f(x) = sum_i |x_i| => W2 W1 = 0, F_NL = 1, Z_rot_F guarded to None!
        eye = np.eye(8, dtype=np.float64)
        w1 = np.vstack([eye, -eye])        # (16, 8)
        w2 = np.hstack([eye, eye])         # (8, 16) -> w2 @ w1 == 0
        w3 = np.ones((1, 8), dtype=np.float64)
        d_even = diagnose_mlp([w1, w2, w3], n_probes=512, n_rot=8, n_null_samples=64, seed=3, device=DEVICE)
        _assert_json_safe(d_even)
        self.assertGreater(d_even["m4_F_NL"], 0.999)
        self.assertIsNone(d_even["m4_Z_rot_F_max"])
        self.assertIsNone(d_even["m4_Z_rot_F_min"])

    def test_s5_dead_neuron_pruning_invariance(self):
        rng = np.random.default_rng(606)
        w1 = rng.standard_normal((8, 8)) / math.sqrt(8)
        w2 = rng.standard_normal((8, 8)) / math.sqrt(8)
        w3 = rng.standard_normal((1, 8)) / math.sqrt(8)
        # Pad with 2 dead neurons (zero row in w1, nonzero garbage col in w2 pruned iteratively!).
        w1_p = np.vstack([w1, np.zeros((2, 8))])
        w2_p = np.hstack([w2, rng.standard_normal((8, 2))])
        w2_p = np.vstack([w2_p, rng.standard_normal((2, 10))])
        w3_p = np.hstack([w3, np.zeros((1, 2))])
        c = canonical_balance_mlp([w1_p, w2_p, w3_p])
        self.assertEqual(c["n_dead"], 4)
        self.assertTrue(c["converged"])

    def test_biased_zero_row_active_bias_folding(self):
        def _eval_mlp(ws, bs, x, act="relu", slope=0.1):
            h = x
            for i, (w, b) in enumerate(zip(ws, bs)):
                h = h @ w.T + (b if b is not None else 0.0)
                if i < len(ws) - 1:
                    h = np.maximum(h, 0.0) if act == "relu" else np.where(h > 0.0, h, slope * h)
            return h

        rng = np.random.default_rng(8765)
        x = rng.standard_normal((32, 6))
        for act, b_active in (("relu", 2.75), ("leaky_relu", -3.25)):
            w1 = rng.standard_normal((6, 6)) / math.sqrt(6)
            w2 = rng.standard_normal((6, 6)) / math.sqrt(6)
            w3 = rng.standard_normal((2, 6)) / math.sqrt(6)
            b1 = rng.standard_normal(6) * 0.5
            b2 = rng.standard_normal(6) * 0.5
            b3 = rng.standard_normal(2) * 0.5
            # Zero incoming row on hidden neuron 0 with active bias and nonzero outgoing column!
            w1[0, :] = 0.0
            b1[0] = b_active
            # Also zero row on layer-2 neuron 1 that cascades to readout.
            w2[1, :] = 0.0
            b2[1] = 1.9

            y_orig = _eval_mlp([w1, w2, w3], [b1, b2, b3], x, act=act, slope=0.15)
            canon = canonical_balance_mlp([w1, w2, w3], [b1, b2, b3], activation=act, negative_slope=0.15)
            y_hat = _eval_mlp(canon["W_hat"], canon["b_hat"], x, act=act, slope=0.15)
            y_rec = y_hat * canon["scale_product"]
            max_err = float(np.max(np.abs(y_orig - y_rec)))
            self.assertLess(max_err, 1e-13, f"{act} active-bias folding error {max_err}")
            self.assertTrue(canon["converged"])
            # Also verify exact G_full invariance with active-bias zero-row neurons!
            ws_g, bs_g, g_info = apply_full_gauge_transform([w1, w2, w3], [b1, b2, b3], seed=333, scale_log10_range=6.0)
            canon_g = canonical_balance_mlp(ws_g, bs_g, activation=act, negative_slope=0.15)
            gamma_prod = float(np.prod(g_info["layer_gammas"]))
            y_g = _eval_mlp(canon_g["W_hat"], canon_g["b_hat"], x, act=act, slope=0.15) * (
                canon_g["scale_product"] / gamma_prod
            )
            self.assertLess(float(np.max(np.abs(y_orig - y_g))), 1e-12)

    def test_analytic_null_formulas(self):
        self.assertAlmostEqual(wishart_kappa2_null(16, 16), 16 * 33 / 258, places=12)
        f3 = cho_saul_f_nl_null(3)
        self.assertIsNotNone(f3)
        self.assertGreater(f3, 0.35)
        self.assertLess(f3, 0.46)

    def test_schur_lemma_haar_composition_null(self):
        rng = np.random.default_rng(1111)
        d = 16
        a = rng.standard_normal((d, 20))
        b = rng.standard_normal((18, d))
        c0 = compute_composition_alignment(b, a)
        self.assertTrue(c0["valid"])
        self.assertAlmostEqual(c0["mu_Haar"], 1.0 / d, places=14)

        # Exact O(d) invariance under shared orthogonal conjugation Q in O(d).
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        c_rot = compute_composition_alignment(b @ q.T, q @ a)
        self.assertAlmostEqual(c0["T_comp"], c_rot["T_comp"], places=14)
        self.assertAlmostEqual(c0["Z_comp"], c_rot["Z_comp"], places=13)

        # Monte Carlo check against 4000 Haar O(d) draws.
        t_samples = []
        na2 = float(np.sum(a * a))
        nb2 = float(np.sum(b * b))
        for _ in range(4000):
            qr, r_mat = np.linalg.qr(rng.standard_normal((d, d)))
            sgn = np.sign(np.diag(r_mat))
            sgn[sgn == 0.0] = 1.0
            qr = qr * sgn[None, :]
            ba = b @ (qr @ a)
            t_samples.append(float(np.sum(ba * ba) / (na2 * nb2)))
        mc_mu = float(np.mean(t_samples))
        mc_sd = float(np.std(t_samples, ddof=1))
        self.assertLess(abs(mc_mu - c0["mu_Haar"]) / c0["mu_Haar"], 0.02)
        self.assertLess(abs(mc_sd - c0["sigma_Haar"]) / c0["sigma_Haar"], 0.08)


class TestZAlignMinAndSmoothActivations(unittest.TestCase):
    def test_z_align_min_catches_single_interface_broken_pi(self):
        for dims in ((16, 16, 16, 16, 2), (16, 16, 16, 16, 16, 2), (16, 16, 16, 3)):
            ws = _make_structured_mlp_weights(dims, seed=707)
            m3_intact = compute_m3_cross_layer_alignment(ws)
            self.assertGreaterEqual(m3_intact["n_valid_interfaces"], 2)
            self.assertGreater(m3_intact["Z_align_min"], 3.0)

            ws_broken, _, _ = apply_one_sided_permutation(ws, layer_idx=1, seed=808)
            m3_broken = compute_m3_cross_layer_alignment(ws_broken)
            # Untouched deeper interfaces keep Z_align_max artificially high!
            self.assertGreater(m3_broken["Z_align_max"], 3.0)
            # Weakest-link Z_align_min immediately catches the single broken interface!
            self.assertLess(m3_broken["Z_align_min"], 2.0)
            self.assertLess(m3_broken["Z_align_min"], 0.5 * m3_intact["Z_align_min"])

    def test_smooth_activations_g_perm_and_autograd_match(self):
        rng = np.random.default_rng(909)
        dims = (8, 12, 12, 1)
        for act in ("gelu", "silu", "tanh"):
            mlp = SmallMLP(dims, activation=act, bias=True).double()
            ws, bs = mlp.extract_weights()
            ws_p, bs_p, _ = apply_full_gauge_transform(
                ws, bs, scales=[np.ones(12), np.ones(12)], layer_gammas=[1.0, 1.0, 1.0], seed=1001
            )
            m4_orig = compute_m4_nonlinear_folding(ws, bs, activation=act, n_probes=256, n_rot=4, seed=11, device=DEVICE)
            m4_perm = compute_m4_nonlinear_folding(ws_p, bs_p, activation=act, n_probes=256, n_rot=4, seed=11, device=DEVICE)
            self.assertFalse(m4_orig["evaluated_on_canonical"])
            # Deterministic M4 metrics are exact to <1e-13 under G_perm (fixed-seed Haar draws permute in distribution).
            _assert_metrics_close(m4_orig, m4_perm, ["F_NL", "r_bend", "E_bend"], tol=TOL_STRICT)

            # Autograd module engine matches exact analytical/smooth M4!
            m4_mod = compute_m4_module(mlp, input_shape=8, n_probes=256, seed=11, device=DEVICE)
            _assert_metrics_close(m4_orig, m4_mod, ["F_NL", "r_bend", "E_bend"], tol=TOL_INV)

        # Generic nn.Sequential extraction works end-to-end.
        seq = nn.Sequential(nn.Linear(8, 10), nn.GELU(), nn.Linear(10, 10), nn.GELU(), nn.Linear(10, 1)).double()
        d_seq = diagnose_model(seq, n_probes=128, n_rot=4, n_null_samples=32, seed=12, device=DEVICE)
        _assert_json_safe(d_seq)
        self.assertEqual(d_seq["activation"], "gelu")


class TestResMLPGaugeAndOverlap(unittest.TestCase):
    RES_KEYS = [
        "m1_kappa2_mean",
        "m1_kappa2_max",
        "m1_PR_ratio_mean",
        "m2_K_ent_max",
        "m2_K_Gram_mean",
        "m3_Z_align_max",
        "m3_Z_align_min",
        "m3_block_Z_align_min",
        "m3_res_Z_align_min",
        "m3_res_Z_align_max",
        "m3_res_Z_comp_min",
        "m3_res_Z_comp_max",
        "m4_F_NL",
        "m4_r_bend",
        "m4_E_bend",
        "S_struct",
        "continuous_structural_score",
    ]

    def test_resmlp_exact_global_pres_and_within_block_gauge(self):
        torch.manual_seed(1234)
        for bias in (False, True):
            for norm_affine in (False, True):
                model = SmallResMLP(
                    d_in=12, d_model=16, d_out=2, n_blocks=4, d_hidden=16,
                    activation="relu", bias=bias, norm_affine=norm_affine, use_final_norm=norm_affine,
                ).double()
                if norm_affine:
                    with torch.no_grad():
                        for blk in model.blocks:
                            blk.norm.weight.uniform_(0.5, 2.0)
                        model.final_norm.weight.uniform_(0.5, 2.0)

                x = torch.randn(16, 12, dtype=torch.float64)
                y0 = model(x).detach()
                d0 = diagnose_resmlp(model, n_probes=128, seed=9, compute_m4=True, device=DEVICE)
                _assert_json_safe(d0)

                # Apply global P_res + within-block (P_l, D_l, gamma_l) transform.
                raw = model.extract_weight_blocks()
                raw_g, _ = apply_residual_block_permutation(raw, block_idx=None, seed=55)
                rng = np.random.default_rng(77)
                for blk in raw_g["blocks"]:
                    p_l = rng.permutation(16)
                    s_l = np.power(10.0, rng.uniform(-3.0, 3.0, size=16))
                    gamma = float(10.0 ** rng.uniform(-1.0, 1.0))
                    blk["W1"] = gamma * (s_l[:, None] * blk["W1"])[p_l, :]
                    blk["W2"] = (1.0 / gamma) * (blk["W2"] / s_l[None, :])[:, p_l]
                    if blk["b1"] is not None:
                        blk["b1"] = gamma * (s_l * blk["b1"])[p_l]

                model_g = SmallResMLP(
                    d_in=12, d_model=16, d_out=2, n_blocks=4, d_hidden=16,
                    activation="relu", bias=bias, norm_affine=norm_affine, use_final_norm=norm_affine,
                ).double()
                model_g.load_weight_blocks(raw_g)
                y1 = model_g(x).detach()
                self.assertLess(float((y0 - y1).abs().max().item()), 1e-11)

                d1 = diagnose_resmlp(model_g, n_probes=128, seed=9, compute_m4=True, device=DEVICE)
                # v0.2.0 closed S_struct_res: non-None and invariant when compute_m4=True, n_rot > 0!
                self.assertIsNotNone(d0["S_struct"])
                self.assertIsNotNone(d0["S_struct_res"])
                self.assertEqual(d0["S_struct_status"], "complete")
                # Fail-closed when compute_m4=False or n_rot=0!
                d_nom4 = diagnose_resmlp(model, compute_m4=False, device=DEVICE)
                self.assertIsNone(d_nom4["S_struct"])
                self.assertTrue(d_nom4["S_struct_status"].startswith("incomplete_missing_pillars:"))
                d_norot = diagnose_resmlp(model, n_probes=128, n_rot=0, compute_m4=True, device=DEVICE)
                self.assertIsNone(d_norot["S_struct"])
                self.assertIn("p_rot", d_norot["S_struct_status"])
                # Deterministic keys invariant under full P_res + within-block (P_l, D_l, gamma_l)
                det_res_keys = [k for k in self.RES_KEYS if k not in {"S_struct", "continuous_structural_score"}]
                _assert_metrics_close(d0, d1, det_res_keys + ["m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio", "res_blk_gain_mean", "m3_dag_Z_comp_rms", "m2_R_trap_orth"], tol=TOL_INV)

                ov = compute_component_overlap_resmlp(model, model_g, seed=3)
                self.assertGreater(ov["C_in"], 1.0 - 1e-12)
                self.assertGreater(ov["C_core_mean"], 1.0 - 1e-12)

    def test_resmlp_norm_affine_gain_absorption_and_global_c_scale(self):
        torch.manual_seed(6543)
        # 1. RMSNorm gain absorption invariance (norm_affine=True, use_final_norm=True)
        model = SmallResMLP(
            d_in=12, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        with torch.no_grad():
            for blk in model.blocks:
                blk.norm.weight.uniform_(0.4, 2.5)
            model.final_norm.weight.uniform_(0.4, 2.5)

        raw = model.extract_weight_blocks()
        raw_abs = model.extract_weight_blocks()
        for blk in raw_abs["blocks"]:
            g = blk["norm_weight"]
            blk["W1"] = blk["W1"] * g[None, :]
            blk["norm_weight"] = np.ones_like(g)
        g_f = raw_abs["final_norm_weight"]
        raw_abs["W_out"] = raw_abs["W_out"] * g_f[None, :]
        raw_abs["final_norm_weight"] = np.ones_like(g_f)

        model_abs = SmallResMLP(
            d_in=12, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        model_abs.load_weight_blocks(raw_abs)

        x = torch.randn(16, 12, dtype=torch.float64)
        self.assertLess(float((model(x) - model_abs(x)).abs().max().item()), 1e-13)
        d0 = diagnose_resmlp(model, n_probes=128, seed=13, compute_m4=True, device=DEVICE)
        d_abs = diagnose_resmlp(model_abs, n_probes=128, seed=13, compute_m4=True, device=DEVICE)
        _assert_metrics_close(d0, d_abs, self.RES_KEYS + ["m4_dirichlet_wh", "res_rho_sum", "res_stream_energy_ratio", "res_jac_stream_amp", "res_blk_gain_mean"], tol=TOL_INV)

        # 2. Global residual-stream scalar c = 3.0 invariance at eps = 0 with use_final_norm=True!
        c = 3.0
        raw_c = model.extract_weight_blocks()
        raw_c["W_in"] = c * raw_c["W_in"]
        for blk in raw_c["blocks"]:
            blk["W2"] = c * blk["W2"]
        model_c = SmallResMLP(
            d_in=12, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        model_c.load_weight_blocks(raw_c)
        self.assertLess(float((model(x) - model_c(x)).abs().max().item()), 1e-12)
        d_c = diagnose_resmlp(model_c, n_probes=128, seed=13, compute_m4=True, device=DEVICE)
        _assert_metrics_close(
            d0,
            d_c,
            ["m1_kappa2_mean", "m3_res_Z_comp_min", "m3_res_Z_comp_max", "m4_F_NL", "m4_r_bend", "m4_E_bend"],
            tol=TOL_INV,
        )

    def test_resmlp_single_block_broken_permutation_detected(self):
        torch.manual_seed(2345)
        model = SmallResMLP(d_in=16, d_model=16, d_out=2, n_blocks=4, d_hidden=16, activation="relu").double()
        raw = model.extract_weight_blocks()
        # Induce strong cross-block residual Gram alignment (non-orthogonal correlated rows/cols).
        rng = np.random.default_rng(19)
        base_feat = rng.standard_normal((16, 16))
        raw["W_in"] = base_feat / math.sqrt(16)
        for blk in raw["blocks"]:
            # W2 rows and next W1 cols share strong pairwise Gram coupling with the same residual index.
            w_shared = (rng.standard_normal((16, 16)) @ base_feat.T) / 16.0
            blk["W1"] = w_shared + 0.1 * rng.standard_normal((16, 16)) / math.sqrt(16)
            blk["W2"] = w_shared.T + 0.1 * rng.standard_normal((16, 16)) / math.sqrt(16)
        raw["W_out"] = (rng.standard_normal((2, 16)) @ base_feat.T) / 16.0
        model.load_weight_blocks(raw)

        x = torch.randn(16, 16, dtype=torch.float64)
        y0 = model(x).detach()
        d0 = diagnose_resmlp(model, compute_m4=False, device=DEVICE)
        self.assertGreater(d0["m3_res_Z_align_min"], 3.0)

        raw_bad, _ = apply_residual_block_permutation(raw, block_idx=1, mode="block", seed=88)
        model_bad = SmallResMLP(d_in=16, d_model=16, d_out=2, n_blocks=4, d_hidden=16, activation="relu").double()
        model_bad.load_weight_blocks(raw_bad)
        y_bad = model_bad(x).detach()
        d_bad = diagnose_resmlp(model_bad, compute_m4=False, device=DEVICE)

        self.assertGreater(float((y0 - y_bad).abs().max().item()), 1e-2)
        self.assertLess(d_bad["m3_res_Z_align_min"], 2.0)
        self.assertLess(d_bad["m3_res_Z_align_min"], 0.5 * d0["m3_res_Z_align_min"])


class TestTransformerGaugeAndOverlap(unittest.TestCase):
    TF_KEYS = [
        "attn_qk_fro_mean",
        "attn_vo_fro_mean",
        "attn_qk_kappa2_mean",
        "attn_qk_kappa2_min",
        "attn_qk_kappa2_max",
        "attn_vo_kappa2_mean",
        "attn_vo_kappa2_min",
        "attn_vo_kappa2_max",
        "attn_qk_PR_ratio_mean",
        "attn_vo_PR_ratio_mean",
        "attn_qk_erank_mean",
        "attn_vo_erank_mean",
        "attn_qk_K_ent_max",
        "attn_vo_K_ent_max",
        "attn_qk_Z_align_min",
        "attn_qk_Z_align_max",
        "attn_vo_Z_align_min",
        "attn_vo_Z_align_max",
        "ffn_kappa2_mean",
        "ffn_m3_Z_align_min",
        "ffn_m3_Z_align_max",
        "m1_kappa2_mean",
        "m2_K_ent_max",
        "m3_Z_align_min",
        "m3_Z_align_max",
        "m3_Z_comp_min",
        "m3_Z_comp_max",
        "m4_F_NL",
        "m4_r_bend",
        "m4_E_bend",
        "S_struct",
        "continuous_structural_score",
    ]

    def test_transformer_head_gl_and_sh_invariance_and_overlap(self):
        torch.manual_seed(3456)
        for bias in (False, True):
            tf = SmallTransformer(
                vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2,
                max_seq_len=6, activation="relu", bias=bias,
            ).double()
            ids = torch.randint(0, 20, (8, 4))
            y0 = tf(ids).detach()
            d0 = diagnose_transformer(tf, seq_len=4, n_probes=32, seed=4, compute_m4=True, device=DEVICE)
            _assert_json_safe(d0)

            raw = tf.extract_weight_blocks()
            raw_g, _ = apply_attention_head_gl_gauge(raw, layer_idx=0, head_idx=0, seed=11, cond_scale=2.5)
            raw_g, _ = apply_attention_head_gl_gauge(raw_g, layer_idx=0, head_idx=1, seed=22, cond_scale=2.5)
            raw_g, _ = apply_attention_head_gl_gauge(raw_g, layer_idx=1, head_idx=0, seed=33, cond_scale=2.5)
            raw_g, _ = apply_attention_head_permutation(raw_g, layer_idx=0, perm=[1, 0])
            raw_g, _ = apply_attention_head_permutation(raw_g, layer_idx=1, perm=[1, 0])
            # Also apply within-block FFN (P, D) gauge!
            rng = np.random.default_rng(44)
            for blk in raw_g["blocks"]:
                p_f = rng.permutation(32)
                s_f = np.power(10.0, rng.uniform(-2.0, 2.0, size=32))
                blk["W_ff1"] = (s_f[:, None] * blk["W_ff1"])[p_f, :]
                blk["W_ff2"] = (blk["W_ff2"] / s_f[None, :])[:, p_f]
                if blk["b_ff1"] is not None:
                    blk["b_ff1"] = (s_f * blk["b_ff1"])[p_f]

            tf_g = SmallTransformer(
                vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2,
                max_seq_len=6, activation="relu", bias=bias,
            ).double()
            tf_g.load_weight_blocks(raw_g)
            y1 = tf_g(ids).detach()
            self.assertLess(float((y0 - y1).abs().max().item()), 1e-11)

            # Canonical attention head circuits match to machine precision!
            h0 = canonical_balance_attention_head(
                raw["blocks"][0]["W_Q"][0], raw["blocks"][0]["W_K"][0],
                raw["blocks"][0]["W_V"][0], raw["blocks"][0]["W_O"][0],
            )
            h0_swapped = canonical_balance_attention_head(
                raw_g["blocks"][0]["W_Q"][1], raw_g["blocks"][0]["W_K"][1],
                raw_g["blocks"][0]["W_V"][1], raw_g["blocks"][0]["W_O"][1],
            )
            np.testing.assert_allclose(h0["M_QK"], h0_swapped["M_QK"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(h0["M_VO"], h0_swapped["M_VO"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(h0["sv_QK"], h0_swapped["sv_QK"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(h0["sv_VO"], h0_swapped["sv_VO"], rtol=1e-12, atol=1e-12)

            d1 = diagnose_transformer(tf_g, seq_len=4, n_probes=32, seed=4, compute_m4=True, device=DEVICE)
            det_tf_keys = [k for k in self.TF_KEYS if k not in {"S_struct", "continuous_structural_score"}]
            _assert_metrics_close(
                d0,
                d1,
                det_tf_keys + [
                    "m4_dirichlet_wh", "attn_rho_mean", "ffn_rho_mean", "res_rho_tot_sum",
                    "res_stream_energy_ratio", "attn_qk_E_min", "attn_vo_E_min",
                    "attn_qk_s4_min", "attn_vo_s4_min", "attn_head_sharp_min",
                    "attn_head_out_energy_min", "trf_vo_gain_mean", "trf_ffn_gain_mean",
                ],
                tol=TOL_INV,
            )
            self.assertIsNotNone(d0["S_struct"])
            self.assertEqual(d0["S_struct_status"], "complete")
            self.assertIsNotNone(d1["S_struct"])

            ov = compute_component_overlap_transformer(tf, tf_g, seed=5)
            self.assertEqual(len(ov["C_core_per_layer"]), 5)
            self.assertGreater(ov["C_Emb"], 1.0 - 1e-12)
            self.assertGreater(ov["C_Emb_gram"], 1.0 - 1e-12)
            for c_val in ov["C_core_per_layer"]:
                self.assertGreater(c_val, 1.0 - 1e-12)
            for l_num in (1, 2):
                self.assertGreater(ov["component_overlaps"][f"L{l_num}_Attn_QK"], 1.0 - 1e-12)
                self.assertGreater(ov["component_overlaps"][f"L{l_num}_Attn_VO"], 1.0 - 1e-12)
                self.assertGreater(ov["component_overlaps"][f"L{l_num}_FFN"], 1.0 - 1e-12)

        # Also verify O(d_model) residual rotation Procrustes recovery even when V=16 < d_model=32!
        torch.manual_seed(4321)
        tf_small_v = SmallTransformer(
            vocab_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2,
            max_seq_len=5, activation="relu", bias=False,
        ).double()
        raw_v = tf_small_v.extract_weight_blocks()
        raw_vg = json.loads(json.dumps({
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in raw_v.items() if k != "blocks"
        }))
        raw_vg = {
            **{k: (np.array(v, dtype=np.float64) if isinstance(v, list) else v) for k, v in raw_vg.items()},
            "blocks": [{k: (np.array(v, dtype=np.float64) if isinstance(v, np.ndarray) else v) for k, v in blk.items()} for blk in raw_v["blocks"]],
        }
        rng_o = np.random.default_rng(777)
        q_res, _ = np.linalg.qr(rng_o.standard_normal((32, 32)))
        raw_vg["token_embed"] = raw_vg["token_embed"] @ q_res.T
        for blk in raw_vg["blocks"]:
            blk["W_Q"] = np.einsum("hij,kj->hik", blk["W_Q"], q_res)
            blk["W_K"] = np.einsum("hij,kj->hik", blk["W_K"], q_res)
            blk["W_V"] = np.einsum("hij,kj->hik", blk["W_V"], q_res)
            blk["W_O"] = np.einsum("ij,hjk->hik", q_res, blk["W_O"])
            blk["W_ff1"] = blk["W_ff1"] @ q_res.T
            blk["W_ff2"] = q_res @ blk["W_ff2"]
        raw_vg["W_head"] = raw_vg["W_head"] @ q_res.T
        raw_vg, _ = apply_attention_head_gl_gauge(raw_vg, 0, 0, seed=101, cond_scale=2.0)
        raw_vg, _ = apply_attention_head_permutation(raw_vg, 1, perm=[1, 0])
        ov_o = compute_component_overlap_transformer(raw_v, raw_vg, n_restarts=6, seed=9)
        self.assertEqual(len(ov_o["C_core_per_layer"]), 5)
        for c_val in ov_o["C_core_per_layer"]:
            self.assertGreater(c_val, 1.0 - 1e-11)

        # Verify self-contained token-perm null runs cleanly and returns matching length.
        null_tf = compute_self_contained_overlap_null(tf_small_v, tf_small_v, n_null=4, seed=12, n_restarts=2)
        self.assertEqual(len(null_tf["null_mean_per_layer"]), 5)
        self.assertEqual(null_tf["null_mode"], "token_permutation")

    def test_transformer_norm_affine_gain_absorption_and_fail_closed_s_struct(self):
        torch.manual_seed(7654)
        tf = SmallTransformer(
            vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        with torch.no_grad():
            for blk in tf.blocks:
                blk.norm1.weight.uniform_(0.4, 2.5)
                blk.norm2.weight.uniform_(0.4, 2.5)
            tf.final_norm.weight.uniform_(0.4, 2.5)

        raw_abs = tf.extract_weight_blocks()
        for blk in raw_abs["blocks"]:
            g1 = blk["norm1_weight"]
            blk["W_Q"] = blk["W_Q"] * g1[None, None, :]
            blk["W_K"] = blk["W_K"] * g1[None, None, :]
            blk["W_V"] = blk["W_V"] * g1[None, None, :]
            blk["norm1_weight"] = np.ones_like(g1)
            g2 = blk["norm2_weight"]
            blk["W_ff1"] = blk["W_ff1"] * g2[None, :]
            blk["norm2_weight"] = np.ones_like(g2)
        gf = raw_abs["final_norm_weight"]
        raw_abs["W_head"] = raw_abs["W_head"] * gf[None, :]
        raw_abs["final_norm_weight"] = np.ones_like(gf)

        tf_abs = SmallTransformer(
            vocab_size=20, d_model=32, n_heads=2, n_layers=2, d_ff=32, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        tf_abs.load_weight_blocks(raw_abs)

        ids = torch.randint(0, 20, (6, 4))
        self.assertLess(float((tf(ids) - tf_abs(ids)).abs().max().item()), 1e-13)
        d0 = diagnose_transformer(tf, seq_len=4, n_probes=32, seed=8, compute_m4=True, device=DEVICE)
        d_abs = diagnose_transformer(tf_abs, seq_len=4, n_probes=32, seed=8, compute_m4=True, device=DEVICE)
        _assert_metrics_close(d0, d_abs, self.TF_KEYS, tol=TOL_INV)

        # Fail-closed S_struct when compute_m4=False (never silently sets 3/5 pillars to 1.0!).
        d_nom4 = diagnose_transformer(tf, seq_len=4, compute_m4=False, device=DEVICE)
        _assert_json_safe(d_nom4)
        self.assertIsNone(d_nom4["S_struct"])
        self.assertIsNone(d_nom4["continuous_structural_score"])
        self.assertIn("p_fold", d_nom4["S_struct_status"])
        self.assertIn("p_rank", d_nom4["S_struct_status"])
        self.assertIn("p_rot", d_nom4["S_struct_status"])

    def test_transformer_broken_head_permutation(self):
        torch.manual_seed(4567)
        tf = SmallTransformer(vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=16, d_out=2, max_seq_len=5).double()
        ids = torch.randint(0, 16, (6, 4))
        y0 = tf(ids).detach()
        raw = tf.extract_weight_blocks()
        for circuit in ("qk", "vo"):
            raw_b, _ = apply_attention_broken_permutation(raw, layer_idx=0, head_idx=0, circuit=circuit, seed=9)
            tf_b = SmallTransformer(vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=16, d_out=2, max_seq_len=5).double()
            tf_b.load_weight_blocks(raw_b)
            yb = tf_b(ids).detach()
            self.assertGreater(float((y0 - yb).abs().max().item()), 1e-3)


class TestConceptCoreAndLayerReset(unittest.TestCase):
    def test_concept_core_overlap_exact_free_output_recovery(self):
        rng = np.random.default_rng(5678)
        for dims in ((12, 16, 16, 2), (10, 12, 12, 12, 1)):
            for use_bias in (False, True):
                ws_a = [rng.standard_normal((dims[i + 1], dims[i])) / math.sqrt(dims[i]) for i in range(len(dims) - 1)]
                bs_a = [rng.standard_normal(dims[i + 1]) * 0.2 for i in range(len(dims) - 1)] if use_bias else None
                ws_b, bs_b, _ = apply_full_gauge_transform(ws_a, bs_a, seed=99, scale_log10_range=6.0, gamma_log10_range=2.0)

                ov_full = align_networks_gauge(ws_a, ws_b, bs_a, bs_b, trunk_only=False)
                self.assertGreater(ov_full["cosine_sim"], 1.0 - 1e-12)

                # Replace readout W_L with random orthogonal/unrelated directions matching column L2 norms
                # (same balancing boundary norms, completely scrambled readout directions):
                # trunk_only=True ignores W_L in Hungarian matching and still recovers cos = 1.000000000000!
                w_last_b = ws_b[-1]
                col_norms = np.linalg.norm(w_last_b, axis=0, keepdims=True)
                rand_dirs = rng.standard_normal(w_last_b.shape)
                rand_dirs /= np.maximum(np.linalg.norm(rand_dirs, axis=0, keepdims=True), 1e-30)
                w_last_scrambled = rand_dirs * col_norms
                ws_b_newhead = list(ws_b[:-1]) + [w_last_scrambled]
                bs_b_newhead = (list(bs_b[:-1]) + [rng.standard_normal(bs_b[-1].shape)]) if bs_b is not None else None
                ov_trunk = compute_concept_core_overlap(ws_a, ws_b_newhead, bs_a, bs_b_newhead)
                self.assertGreater(ov_trunk["C_core_mean"], 1.0 - 1e-12)
                self.assertGreater(ov_trunk["C_core_layer1"], 1.0 - 1e-12)
                for c in ov_trunk["C_core_per_layer"]:
                    self.assertGreater(c, 1.0 - 1e-12)

    def test_predict_optimal_reset_layer_units(self):
        # Verbatim Law 6b Step 3 null-standardized checks (matching Stage 2 retrospective validation).
        r_fam_a = predict_optimal_reset_layer(
            [0.85, 0.40], null_mean_per_layer=[0.20, 0.48], null_std_per_layer=[0.037, 0.036]
        )
        self.assertEqual(r_fam_a["k_star_pred"], 1)
        self.assertTrue(r_fam_a["null_calibrated"])

        r_z17 = predict_optimal_reset_layer(
            [0.320, 0.846], null_mean_per_layer=[0.236, 0.829], null_std_per_layer=[0.028, 0.034]
        )
        self.assertEqual(r_z17["k_star_pred"], 1)

        r_4l = predict_optimal_reset_layer(
            [0.75, 0.68, 0.30], null_mean_per_layer=[0.20, 0.25, 0.40], null_std_per_layer=[0.038, 0.033, 0.036]
        )
        self.assertEqual(r_4l["k_star_pred"], 2)
        self.assertEqual(r_4l["k_star_cliff"], 2)

        r_mem = predict_optimal_reset_layer(
            [0.21, 0.83], null_mean_per_layer=[0.20, 0.82], null_std_per_layer=[0.03, 0.03]
        )
        self.assertEqual(r_mem["k_star_pred"], 0)

        # retain_frac guard: drop below 25% of running max stops prefix even if Z > 2.
        r_drop = predict_optimal_reset_layer(
            [0.90, 0.35], null_mean_per_layer=[0.20, 0.20], null_std_per_layer=[0.02, 0.02], retain_frac=0.25
        )
        self.assertEqual(r_drop["k_star_pred"], 1)

        # Self-contained input-rotation null check on MLP and ResMLP.
        mlp = SmallMLP((8, 12, 12, 1), activation="relu").double()
        null_mlp = compute_self_contained_overlap_null(mlp, mlp, n_null=4, seed=21, n_restarts=2)
        self.assertEqual(len(null_mlp["null_mean_per_layer"]), 2)
        self.assertEqual(null_mlp["null_mode"], "input_haar_rotation")

        # Uncalibrated fallback emits warning and returns cliff.
        with self.assertWarns(UserWarning):
            r_uncal = predict_optimal_reset_layer([0.85, 0.78, 0.15])
        self.assertEqual(r_uncal["k_star_pred"], 2)
        self.assertFalse(r_uncal["null_calibrated"])

    def test_apply_layer_k_reset_preserves_and_norm_matches(self):
        # SmallMLP
        mlp = SmallMLP((12, 16, 16, 16, 2), bias=True).double()
        mlp_r = apply_layer_k_reset(mlp, k=2, match_kaiming_norm=True, seed=7)
        for i in (0, 1):
            self.assertTrue(torch.equal(mlp.linears[i].weight, mlp_r.linears[i].weight))
        for i in (2, 3):
            self.assertFalse(torch.equal(mlp.linears[i].weight, mlp_r.linears[i].weight))
            target_fro = math.sqrt(2.0 * mlp_r.linears[i].out_features)
            actual_fro = float(torch.linalg.norm(mlp_r.linears[i].weight, ord="fro").item())
            self.assertAlmostEqual(actual_fro, target_fro, places=11)

        # SmallResMLP: K = B + 1 components [W_in, B1..B4], so k=3 keeps W_in + B1 + B2!
        res = SmallResMLP(d_in=12, d_model=16, d_out=2, n_blocks=4, d_hidden=16, bias=True).double()
        res_r = apply_layer_k_reset(res, k=3, match_kaiming_norm=True, seed=8)
        self.assertTrue(torch.equal(res.in_proj.weight, res_r.in_proj.weight))
        self.assertTrue(torch.equal(res.blocks[0].w1.weight, res_r.blocks[0].w1.weight))
        self.assertTrue(torch.equal(res.blocks[1].w2.weight, res_r.blocks[1].w2.weight))
        self.assertFalse(torch.equal(res.blocks[2].w1.weight, res_r.blocks[2].w1.weight))
        self.assertFalse(torch.equal(res.out_proj.weight, res_r.out_proj.weight))

        # SmallTransformer integer prefix k=2 keeps Emb + L1-Attn (resets L1-FFN, L2, head)!
        tf = SmallTransformer(vocab_size=16, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2).double()
        tf_r = apply_layer_k_reset(tf, k=2, match_kaiming_norm=True, seed=9)
        self.assertTrue(torch.equal(tf.token_embed.weight, tf_r.token_embed.weight))
        self.assertTrue(torch.equal(tf.blocks[0].q_proj.weight, tf_r.blocks[0].q_proj.weight))
        self.assertFalse(torch.equal(tf.blocks[0].ff1.weight, tf_r.blocks[0].ff1.weight))
        self.assertFalse(torch.equal(tf.blocks[1].q_proj.weight, tf_r.blocks[1].q_proj.weight))
        self.assertFalse(torch.equal(tf.head.weight, tf_r.head.weight))

    def test_continuous_score_handles_isotropic_circuit_smoothly(self):
        # Simulated ultra-isotropic mixed_deg23 regime: Z_rot_energy = -0.16, Z_rot_rank = 5.0!
        m1 = {"Z_kappa2_max_abs": 1.2}
        m2 = {"K_ent_max": 3.1, "R_trap_max": 1.05}
        m3 = {"Z_align_max": 7.5, "Z_align_min": 6.2}
        m4 = {
            "F_NL": 0.96,
            "F_NL_null": 0.4044,
            "r_bend": 24.0,
            "r_bend_ratio": 0.75,
            "Z_rot_energy_max": -0.16,
            "Z_rot_rank_max": 5.0,
            "Z_rot_joint_max": math.sqrt(0.5 * (0.0 + 25.0)),
        }
        cs = compute_continuous_structural_score(m1, m2, m3, m4)
        self.assertGreater(cs["S_struct"], 0.85)
        self.assertAlmostEqual(cs["S_struct"], cs["continuous_structural_score"], places=15)
        self.assertLessEqual(cs["S_struct"], 1.0)

        # Single-interface Broken_Pi drops S_struct drastically via p_align = Phi(Z_align_min - 2.0)!
        cs_broken = compute_continuous_structural_score(m1, m2, {"Z_align_max": 7.5, "Z_align_min": 0.4}, m4)
        self.assertLess(cs_broken["S_struct"], 0.10)

        # Fail-closed when F_NL_null or p_rot is missing (no silent 0.4044 fallback or 1.0 pillar!).
        cs_no_null = compute_continuous_structural_score(
            m1, m2, m3, {"F_NL": 0.90, "r_bend": 12.0, "Z_rot_joint_max": 4.0}
        )
        self.assertIsNone(cs_no_null["S_struct"])
        self.assertEqual(cs_no_null["S_struct_status"], "incomplete_missing_pillars:p_fold")
        cs_partial = compute_continuous_structural_score(
            m1, m2, m3, {"F_NL": 0.90, "r_bend": 12.0, "Z_rot_joint_max": 4.0}, allow_partial=True
        )
        self.assertIsNotNone(cs_partial["S_struct"])
        self.assertIn("partial_missing_pillars:p_fold", cs_partial["S_struct_status"])

        # Non-ReLU MLP diagnose_mlp computes activation-matched F_NL_null (not None / not 0.4044 fallback!).
        mlp_gelu = SmallMLP((8, 12, 12, 1), activation="gelu").double()
        dg = diagnose_model(mlp_gelu, n_probes=128, n_rot=4, n_null_samples=32, seed=22, device=DEVICE)
        _assert_json_safe(dg)
        self.assertIsNotNone(dg["m4_F_NL_null"])
        self.assertNotAlmostEqual(dg["m4_F_NL_null"], 0.4044, places=3)
        self.assertIsNotNone(dg["S_struct"])
        self.assertEqual(dg["S_struct_status"], "complete")


# ---------------------------------------------------------------------------
# v0.2.0 Test Suites
# ---------------------------------------------------------------------------

class TestLoRATheorem3f(unittest.TestCase):
    def test_lora_gl_gauge_invariance_cond_1e3(self):
        from small_matrix_rmt import (
            apply_lora_gl_gauge,
            canonical_balance_lora,
            compute_lora_concept_overlap,
            diagnose_lora_adapter,
            wishart_product_kappa2_null,
        )

        rng = np.random.default_rng(2026)
        m, n, r = 32, 24, 8
        b = rng.standard_normal((m, r))
        a = rng.standard_normal((r, n))
        w0 = rng.standard_normal((m, n)) / math.sqrt(n)

        # Construct explicit G in GL(r) with cond(G) = 1e3
        u, _ = np.linalg.qr(rng.standard_normal((r, r)))
        v, _ = np.linalg.qr(rng.standard_normal((r, r)))
        g_mat = (u * np.geomspace(1.0, 1e3, r)[None, :]) @ v.T
        bg, ag, _ = apply_lora_gl_gauge(b, a, G=g_mat)

        c0 = canonical_balance_lora(b, a, alpha=16.0)
        c1 = canonical_balance_lora(bg, ag, alpha=16.0)
        self.assertLess(abs(c0["fro_B_bar"] - c0["fro_A_bar"]), 1e-12)
        np.testing.assert_allclose(c0["B_bal"] @ c0["A_bal"], c0["DeltaW"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(c0["DeltaW"], c1["DeltaW"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(c0["S"], c1["S"], rtol=1e-11, atol=1e-11)

        d0 = diagnose_lora_adapter(b, a, W_base=w0, alpha=16.0)
        d1 = diagnose_lora_adapter(bg, ag, W_base=w0, alpha=16.0)
        _assert_json_safe(d0)
        _assert_metrics_close(
            d0,
            d1,
            [
                "fro", "nuclear", "kappa2", "PR", "PR_ratio", "delta_kappa2_null",
                "erank", "Z_base_in", "Z_base_out", "Z_base_mean", "cos_base",
                "norm_ratio", "spectral_ratio",
            ],
            tol=1e-11,
        )

        # Check LoRA concept overlap exact GL(r) invariance (including Grassmann subspace)
        b2 = rng.standard_normal((m, r))
        a2 = rng.standard_normal((r, n))
        ov0 = compute_lora_concept_overlap([(b, a, 2.0)], [(b2, a2, 2.0)])
        ov1 = compute_lora_concept_overlap([(bg, ag, 2.0)], [(b2, a2, 2.0)])
        self.assertAlmostEqual(ov0["C_LoRA_mean"], ov1["C_LoRA_mean"], places=12)
        self.assertAlmostEqual(ov0["C_LoRA_subspace_mean"], ov1["C_LoRA_subspace_mean"], places=12)
        self.assertAlmostEqual(ov0["Z_LoRA_subspace_mean"], ov1["Z_LoRA_subspace_mean"], places=11)

        # Self-overlap with opposite sign: direct = -1, Grassmann subspace = +1!
        ov_neg = compute_lora_concept_overlap([(b, a, 1.0)], [(-b, a, 1.0)])
        self.assertAlmostEqual(ov_neg["C_LoRA_mean"], -1.0, places=12)
        self.assertAlmostEqual(ov_neg["C_LoRA_subspace_mean"], 1.0, places=12)

        # Exact finite-(m, n, r) Wishart-product null check vs MC
        exact_null = wishart_product_kappa2_null(32, 32, 8)
        self.assertAlmostEqual(exact_null, 1.54569, delta=1e-4)

    def test_lora_module_and_peft_extraction(self):
        from small_matrix_rmt import SmallViT, diagnose_lora_model, extract_lora_pairs

        vit = SmallViT(img_size=28, patch_size=7, d_model=16, n_heads=2, n_layers=1)
        replaced = vit.attach_lora(rank=4, alpha=8.0)
        self.assertEqual(len(replaced), 4)
        with torch.no_grad():
            for m in vit.modules():
                if hasattr(m, "lora_B"):
                    m.lora_B.normal_(0.0, 0.02)
        x = torch.randn(2, 1, 28, 28)
        out = vit(x)
        self.assertEqual(tuple(out.shape), (2, 10))
        d_mod = diagnose_lora_model(vit)
        _assert_json_safe(d_mod)
        self.assertEqual(d_mod["n_adapters"], 4)
        self.assertIsNotNone(d_mod["lora_cross_Z_comp_mean"])

        # Mock PEFT ModuleDict naming
        class MockPEFT(nn.Module):
            def __init__(self):
                super().__init__()
                self.base_layer = nn.Linear(16, 16, bias=False)
                self.lora_A = nn.ModuleDict({"default": nn.Linear(16, 4, bias=False)})
                self.lora_B = nn.ModuleDict({"default": nn.Linear(4, 16, bias=False)})
                self.scaling = {"default": 2.0}

        pairs = extract_lora_pairs(MockPEFT())
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["rank"], 4)
        self.assertAlmostEqual(pairs[0]["scale"], 2.0, places=12)
        self.assertIsNotNone(pairs[0]["W_base"])


class TestScalabilityEngine(unittest.TestCase):
    def test_hutchpp_kappa2_exact_and_accuracy(self):
        from small_matrix_rmt import fast_hutchinson_kappa2

        # Exact auto-switch at d <= 64
        rng = np.random.default_rng(123)
        w32 = rng.standard_normal((32, 32))
        ex32 = fast_hutchinson_kappa2(w32, method="auto", exact_threshold=64, device="cpu")
        self.assertEqual(ex32["method"], "exact")
        hp32 = fast_hutchinson_kappa2(w32, n_probes=64, method="hutchpp", seed=0, device="cpu")
        self.assertLess(abs(hp32["kappa2"] - ex32["kappa2"]) / ex32["kappa2"], 0.05)

        # Spiked rank-1 at d = 128: Hutch++ captures spike to < 0.1%
        u = rng.standard_normal((128, 1))
        v = rng.standard_normal((1, 128))
        ws = rng.standard_normal((128, 128)) * 0.1 + 5.0 * (u @ v)
        ex_s = fast_hutchinson_kappa2(ws, method="exact", device="cpu")
        hp_s = fast_hutchinson_kappa2(ws, n_probes=64, method="hutchpp", seed=0, device="cpu")
        self.assertLess(abs(hp_s["kappa2"] - ex_s["kappa2"]) / ex_s["kappa2"], 1e-3)

        # Gaussian d = 128: < 5% relative error
        w128 = rng.standard_normal((128, 128))
        ex128 = fast_hutchinson_kappa2(w128, method="exact", device="cpu")
        hp128 = fast_hutchinson_kappa2(w128, n_probes=64, method="hutchpp", seed=0, device="cpu")
        self.assertLess(abs(hp128["kappa2"] - ex128["kappa2"]) / ex128["kappa2"], 0.05)

    def test_fast_vjp_m4_accuracy_and_gpu_speed(self):
        from small_matrix_rmt import benchmark_scalability, fast_vjp_m4_bending

        torch.manual_seed(77)
        mlp = SmallMLP((32, 32, 32, 1), activation="gelu").double()
        m_ex = compute_m4_module(mlp, 32, n_probes=256, seed=0, device="cpu", dtype="float64")
        m_fv = fast_vjp_m4_bending(mlp, 32, n_probes=256, n_vjp_dirs=16, seed=0, device="cpu", dtype="float64")
        _assert_json_safe(m_fv)
        self.assertLess(abs(m_fv["F_NL"] - m_ex["F_NL"]) / max(m_ex["F_NL"], 1e-6), 0.01)
        self.assertLess(abs(m_fv["E_bend"] - m_ex["E_bend"]) / max(m_ex["E_bend"], 1e-12), 0.01)
        self.assertLess(abs(m_fv["r_bend"] - m_ex["r_bend"]) / max(m_ex["r_bend"], 1e-6), 0.01)
        self.assertLess(abs(m_fv["dirichlet_wh"] - m_ex["dirichlet_wh"]) / max(m_ex["dirichlet_wh"], 1e-6), 0.01)

        # Multi-output exactness when d_out <= n_vjp_dirs
        mlp10 = SmallMLP((16, 16, 10), activation="gelu").double()
        m10_ex = compute_m4_module(mlp10, 16, n_probes=128, seed=1, device="cpu", dtype="float64")
        m10_fv = fast_vjp_m4_bending(mlp10, 16, n_probes=128, n_vjp_dirs=16, seed=1, device="cpu", dtype="float64")
        self.assertTrue(m10_fv["output_exact"])
        self.assertLess(abs(m10_fv["F_NL"] - m10_ex["F_NL"]) / max(m10_ex["F_NL"], 1e-6), 1e-6)
        self.assertLess(abs(m10_fv["r_bend"] - m10_ex["r_bend"]) / max(m10_ex["r_bend"], 1e-6), 1e-6)

        # Speed benchmark on CUDA (if available) or CPU smoke
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        widths = [32, 256, 512] if dev == "cuda" else [32, 64]
        bm = benchmark_scalability(widths=widths, device=dev, n_probes=128, n_vjp_dirs=16, hutch_probes=64)
        _assert_json_safe(bm)
        if dev == "cuda":
            for r in bm["results"]:
                self.assertLess(r["m4_ms"], 1000.0)


class TestModernAdaptersAndNormMatch(unittest.TestCase):
    def test_small_vit_and_chargpt_and_nn_encoder(self):
        from small_matrix_rmt import SmallCharGPT, SmallViT, extract_nn_transformer_blocks

        vit = SmallViT(img_size=28, patch_size=7, in_chans=1, n_classes=10, d_model=16, n_heads=2, n_layers=1, bias=True, pool="cls").double()
        x = torch.randn(3, 1, 28, 28, dtype=torch.float64)
        y0 = vit(x).detach()
        blocks = vit.extract_weight_blocks()
        vit2 = SmallViT(img_size=28, patch_size=7, in_chans=1, n_classes=10, d_model=16, n_heads=2, n_layers=1, bias=True, pool="cls").double()
        vit2.load_weight_blocks(blocks)
        self.assertLess(float((y0 - vit2(x).detach()).abs().max().item()), 1e-13)
        dv = diagnose_transformer(vit, seq_len=16, n_probes=16, n_rot=4, device="cpu")
        _assert_json_safe(dv)
        self.assertIsNotNone(dv["S_struct_trf"])

        gpt = SmallCharGPT(vocab_size=32, d_model=16, n_heads=2, n_layers=2, max_seq_len=16).double()
        ids = torch.randint(0, 32, (2, 10))
        out1 = gpt(ids)
        ids2 = ids.clone()
        ids2[:, 5:] = (ids2[:, 5:] + 1) % 32
        out2 = gpt(ids2)
        self.assertEqual(tuple(out1.shape), (2, 10, 32))
        self.assertEqual(float((out1[:, :5] - out2[:, :5]).abs().max().item()), 0.0)
        dg = diagnose_transformer(gpt, seq_len=6, n_probes=16, n_rot=4, device="cpu")
        _assert_json_safe(dg)
        self.assertIsNotNone(dg["S_struct_trf"])

        enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=16, nhead=2, dim_feedforward=32, batch_first=True, norm_first=True),
            num_layers=2,
        )
        eb = extract_nn_transformer_blocks(enc)
        self.assertEqual(eb["n_layers"], 2)
        self.assertEqual(eb["blocks"][0]["W_Q"].shape, (2, 8, 16))
        self.assertEqual(eb["blocks"][0]["W_O"].shape, (2, 16, 8))

    def test_match_all_parameter_norms(self):
        from small_matrix_rmt import SmallCharGPT, SmallViT, match_all_parameter_norms

        vit_ref = SmallViT(img_size=28, patch_size=7, d_model=16, n_heads=2, n_layers=1, pool="cls")
        vit_tgt = SmallViT(img_size=28, patch_size=7, d_model=16, n_heads=2, n_layers=1, pool="cls")
        with torch.no_grad():
            vit_ref.cls_token.normal_(0.0, 2.0)
            vit_tgt.cls_token.normal_(0.0, 0.5)
        res_v = match_all_parameter_norms(vit_tgt, vit_ref)
        self.assertIn("patch_embed.weight", res_v["matched_names"])
        self.assertIn("cls_token", res_v["matched_names"])
        self.assertIn("pos_embed", res_v["matched_names"])
        self.assertLess(res_v["max_rel_diff"], 1e-6)

        gpt_ref = SmallCharGPT(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_seq_len=8)
        gpt_tgt = SmallCharGPT(vocab_size=32, d_model=16, n_heads=2, n_layers=1, max_seq_len=8)
        res_g = match_all_parameter_norms(gpt_tgt, gpt_ref)
        self.assertIn("token_embed.weight", res_g["matched_names"])
        self.assertIn("pos_embed.weight", res_g["matched_names"])
        self.assertLess(res_g["max_rel_diff"], 1e-6)

        # Custom continuous input projection wi_p
        class CustomNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.wi_p = nn.Parameter(torch.randn(16, 12))
                self.lin = nn.Linear(16, 4)

        cn_ref, cn_tgt = CustomNet(), CustomNet()
        res_c = match_all_parameter_norms(cn_tgt, cn_ref)
        self.assertIn("wi_p", res_c["matched_names"])
        self.assertIn("lin.weight", res_c["matched_names"])
        self.assertLess(res_c["max_rel_diff"], 1e-6)


class TestClosedResMLPAndTransformerV2(unittest.TestCase):
    def test_closed_s_struct_res_full_ortho_invariance(self):
        torch.manual_seed(9876)
        m = SmallResMLP(
            d_in=8, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        with torch.no_grad():
            for blk in m.blocks:
                blk.norm.weight.uniform_(0.5, 2.0)
            m.final_norm.weight.uniform_(0.5, 2.0)

        rng = np.random.default_rng(111)
        q_res, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        c = 2.7
        raw_g = m.extract_weight_blocks()
        raw_g["W_in"] = c * (q_res @ raw_g["W_in"])
        for blk in raw_g["blocks"]:
            g = blk["norm_weight"]
            blk["W1"] = (blk["W1"] * g[None, :]) @ q_res.T
            blk["W2"] = c * (q_res @ blk["W2"])
            blk["norm_weight"] = np.ones_like(g)
        gf = raw_g["final_norm_weight"]
        raw_g["W_out"] = (raw_g["W_out"] * gf[None, :]) @ q_res.T
        raw_g["final_norm_weight"] = np.ones_like(gf)

        mg = SmallResMLP(
            d_in=8, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", bias=False, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        mg.load_weight_blocks(raw_g)

        d0 = diagnose_resmlp(m, n_probes=64, n_rot=6, seed=5, compute_m4=True, device="cpu")
        d1 = diagnose_resmlp(mg, n_probes=64, n_rot=6, seed=5, compute_m4=True, device="cpu")
        _assert_json_safe(d0)
        self.assertIsNotNone(d0["S_struct_res"])
        _assert_metrics_close(
            d0,
            d1,
            [
                "S_struct", "S_struct_res", "m3_dag_Z_comp_rms", "m2_R_trap_orth",
                "m4_F_NL", "m4_dirichlet_wh", "m4_E_bend", "m4_r_bend",
                "res_rho_sum", "res_stream_energy_ratio", "res_jac_stream_amp",
                "res_blk_gain_mean", "m4_Z_rot_joint_max",
            ],
            tol=1e-11,
        )

    def test_closed_s_struct_trf_full_ortho_gl_invariance_and_per_head_catch(self):
        torch.manual_seed(5432)
        tf = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=False, use_final_norm=True,
        ).double()
        rng = np.random.default_rng(222)
        q_res, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        raw_g = tf.extract_weight_blocks()
        raw_g["token_embed"] = raw_g["token_embed"] @ q_res.T
        raw_g["pos_embed"] = raw_g["pos_embed"] @ q_res.T
        for blk in raw_g["blocks"]:
            blk["W_Q"] = np.einsum("hij,kj->hik", blk["W_Q"], q_res)
            blk["W_K"] = np.einsum("hij,kj->hik", blk["W_K"], q_res)
            blk["W_V"] = np.einsum("hij,kj->hik", blk["W_V"], q_res)
            blk["W_O"] = np.einsum("ij,hjk->hik", q_res, blk["W_O"])
            blk["W_ff1"] = blk["W_ff1"] @ q_res.T
            blk["W_ff2"] = q_res @ blk["W_ff2"]
        raw_g["W_head"] = raw_g["W_head"] @ q_res.T
        raw_g, _ = apply_attention_head_gl_gauge(raw_g, 0, 0, seed=11, cond_scale=2.5)
        raw_g, _ = apply_attention_head_permutation(raw_g, 1, perm=[1, 0])

        tf_g = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=False, use_final_norm=True,
        ).double()
        tf_g.load_weight_blocks(raw_g)

        d0 = diagnose_transformer(tf, seq_len=4, n_probes=32, n_rot=6, seed=3, compute_m4=True, device="cpu")
        d1 = diagnose_transformer(tf_g, seq_len=4, n_probes=32, n_rot=6, seed=3, compute_m4=True, device="cpu")
        _assert_json_safe(d0)
        self.assertIsNotNone(d0["S_struct_trf"])
        _assert_metrics_close(
            d0,
            d1,
            [
                "S_struct", "S_struct_trf", "m3_Z_comp_rms", "m2_R_trap_orth",
                "m4_F_NL", "m4_dirichlet_wh", "m4_E_bend", "m4_r_bend",
                "attn_rho_mean", "ffn_rho_mean", "res_rho_tot_sum",
                "res_stream_energy_ratio", "attn_qk_E_min", "attn_vo_E_min",
                "attn_qk_s4_min", "attn_vo_s4_min", "attn_qk_fro_rel_min",
                "attn_vo_fro_rel_min", "attn_qk_in_Z_comp_min",
                "attn_vo_path_ffn_Z_comp_min", "attn_head_sharp_min",
                "attn_head_logit_std_min", "attn_head_out_energy_min",
                "trf_vo_gain_mean", "trf_ffn_gain_mean", "m4_Z_rot_joint_max",
            ],
            tol=1e-11,
        )

        # Single-head weakest-link catch on equal-energy correlated multi-rank head circuits
        raw_s = tf.extract_weight_blocks()
        u_base, _ = np.linalg.qr(rng.standard_normal((16, 8)))
        v_base, _ = np.linalg.qr(rng.standard_normal((8, 8)))
        spec = np.diag([4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01])
        for l_i in range(2):
            for h_i in range(2):
                raw_s["blocks"][l_i]["W_Q"][h_i] = v_base @ spec @ u_base.T
                raw_s["blocks"][l_i]["W_K"][h_i] = v_base @ spec @ u_base.T
                raw_s["blocks"][l_i]["W_V"][h_i] = v_base @ spec @ u_base.T
                raw_s["blocks"][l_i]["W_O"][h_i] = u_base @ spec @ v_base.T
        tf_s = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=False, use_final_norm=True,
        ).double()
        tf_s.load_weight_blocks(raw_s)
        ds_ok = diagnose_transformer(tf_s, seq_len=4, n_probes=32, n_rot=0, compute_m4=True, device="cpu")
        self.assertIsNone(ds_ok["S_struct_trf"])  # fail-closed when n_rot == 0

        raw_bqk, _ = apply_attention_broken_permutation(raw_s, 0, 0, circuit="qk", perm=[7, 6, 5, 4, 3, 2, 1, 0])
        tf_bqk = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=False, use_final_norm=True,
        ).double()
        tf_bqk.load_weight_blocks(raw_bqk)
        ds_bqk = diagnose_transformer(tf_bqk, seq_len=4, n_probes=32, n_rot=0, compute_m4=True, device="cpu")
        self.assertGreater(ds_ok["attn_qk_E_min"], ds_bqk["attn_qk_E_min"])
        self.assertGreater(ds_ok["attn_qk_s4_min"], ds_bqk["attn_qk_s4_min"])

        raw_bvo, _ = apply_attention_broken_permutation(raw_s, 0, 0, circuit="vo", perm=[7, 6, 5, 4, 3, 2, 1, 0])
        tf_bvo = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=False, eps=0.0, norm_affine=False, use_final_norm=True,
        ).double()
        tf_bvo.load_weight_blocks(raw_bvo)
        ds_bvo = diagnose_transformer(tf_bvo, seq_len=4, n_probes=32, n_rot=0, compute_m4=True, device="cpu")
        self.assertGreater(ds_ok["attn_vo_E_min"], ds_bvo["attn_vo_E_min"])
        self.assertGreater(ds_ok["attn_vo_s4_min"], ds_bvo["attn_vo_s4_min"])

    def test_dirichlet_wh_affine_exact_and_nonlinear(self):
        # Strictly linear 1-layer MLP: F_NL == 0.0 exactly, D_WH -> 1.0 as M grows (finite-M Cov(z) vs I)!
        rng = np.random.default_rng(777)
        w1 = rng.standard_normal((4, 8))
        d_lin = diagnose_mlp([w1], activation="relu", n_probes=2048, n_rot=0, n_null_samples=16, seed=1, device="cpu")
        self.assertAlmostEqual(d_lin["m4_F_NL"], 0.0, places=12)
        self.assertAlmostEqual(d_lin["m4_dirichlet_wh"], 1.0, delta=0.05)

        # Antipodal even folding f(x) = sum |x_i| is strictly nonlinear => D_WH > 1.0!
        eye = np.eye(6, dtype=np.float64)
        d_even = diagnose_mlp(
            [np.vstack([eye, -eye]), np.hstack([eye, eye]), np.ones((1, 6))],
            activation="relu", n_probes=512, n_rot=0, n_null_samples=16, seed=2, device="cpu",
        )
        self.assertGreater(d_even["m4_dirichlet_wh"], 1.5)

    def test_probe_cka_resmlp_ortho_invariance(self):
        from small_matrix_rmt import compute_probe_cka_overlap

        torch.manual_seed(666)
        m = SmallResMLP(
            d_in=8, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        rng = np.random.default_rng(667)
        q_res, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        raw_g = m.extract_weight_blocks()
        raw_g["W_in"] = 2.3 * (q_res @ raw_g["W_in"])
        for blk in raw_g["blocks"]:
            blk["W1"] = blk["W1"] @ q_res.T
            blk["W2"] = 2.3 * (q_res @ blk["W2"])
        raw_g["W_out"] = raw_g["W_out"] @ q_res.T
        mg = SmallResMLP(
            d_in=8, d_model=16, d_out=2, n_blocks=3, d_hidden=16,
            activation="relu", eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        mg.load_weight_blocks(raw_g)
        ck = compute_probe_cka_overlap(m, mg, n_probes=128, n_null=6, seed=0, device="cpu")
        _assert_json_safe(ck)
        for c in ck["C_probe_per_layer"]:
            self.assertGreater(c, 1.0 - 1e-12)

    def test_cpu_fallback_all_new_apis(self):
        from small_matrix_rmt import (
            SmallCharGPT,
            SmallViT,
            fast_hutchinson_kappa2,
            fast_vjp_m4_bending,
        )

        mlp = SmallMLP((16, 16, 2), activation="gelu")
        f_k = fast_hutchinson_kappa2(mlp.linears[0].weight, n_probes=64, device="cpu")
        f_m = fast_vjp_m4_bending(mlp, 16, n_probes=64, n_vjp_dirs=8, device="cpu")
        vit = SmallViT(img_size=28, patch_size=7, d_model=16, n_heads=2, n_layers=1)
        f_v = fast_vjp_m4_bending(vit, (1, 28, 28), n_probes=16, n_vjp_dirs=4, device="cpu")
        gpt = SmallCharGPT(vocab_size=16, d_model=16, n_heads=2, n_layers=1, max_seq_len=16)
        f_g = fast_vjp_m4_bending(gpt, (4, 16), n_probes=16, n_vjp_dirs=4, device="cpu")
        for obj in (f_k, f_m, f_v, f_g):
            _assert_json_safe(obj)


class TestConceptV2AndCLI(unittest.TestCase):
    def test_pullback_active_subspace_and_probe_cka_invariance(self):
        from small_matrix_rmt import (
            compute_active_subspace_procrustes,
            compute_probe_cka_overlap,
            compute_transformer_pullback_overlap,
        )

        # 1. Active-subspace Procrustes exact O(r_act) recovery when V=12 < d_model=24
        rng = np.random.default_rng(314)
        ea = rng.standard_normal((12, 24))
        q, _ = np.linalg.qr(rng.standard_normal((24, 24)))
        eb = ea @ q.T
        ap = compute_active_subspace_procrustes(ea, eb, energy_thresh=0.99)
        self.assertLessEqual(ap["r_act"], 11)
        self.assertGreater(ap["cosine"], 1.0 - 1e-12)

        # 2. Transformer pullback overlap exact invariance & Z_emb_qap
        torch.manual_seed(414)
        tf = SmallTransformer(vocab_size=16, d_model=24, n_heads=2, n_layers=2, d_ff=24, d_out=2, max_seq_len=6).double()
        raw_g = tf.extract_weight_blocks()
        raw_g["token_embed"] = raw_g["token_embed"] @ q.T
        raw_g["pos_embed"] = raw_g["pos_embed"] @ q.T
        for blk in raw_g["blocks"]:
            blk["W_Q"] = np.einsum("hij,kj->hik", blk["W_Q"], q)
            blk["W_K"] = np.einsum("hij,kj->hik", blk["W_K"], q)
            blk["W_V"] = np.einsum("hij,kj->hik", blk["W_V"], q)
            blk["W_O"] = np.einsum("ij,hjk->hik", q, blk["W_O"])
            blk["W_ff1"] = blk["W_ff1"] @ q.T
            blk["W_ff2"] = q @ blk["W_ff2"]
        raw_g["W_head"] = raw_g["W_head"] @ q.T
        raw_g, _ = apply_attention_head_gl_gauge(raw_g, 0, 0, seed=5, cond_scale=2.0)
        raw_g, _ = apply_attention_head_permutation(raw_g, 1, perm=[1, 0])
        tf_g = SmallTransformer(vocab_size=16, d_model=24, n_heads=2, n_layers=2, d_ff=24, d_out=2, max_seq_len=6).double()
        tf_g.load_weight_blocks(raw_g)

        pb = compute_transformer_pullback_overlap(tf, tf_g, discrete_tokens=True, n_null=6, seed=0)
        _assert_json_safe(pb)
        for c in pb["C_core_per_layer"]:
            self.assertGreater(c, 1.0 - 1e-12)
        self.assertGreater(pb["Z_emb_qap"], 3.0)

        # 3. Probe-CKA exact invariance on MLP (G_full) & Transformer (GL x S_H x O(d))
        mlp = SmallMLP((8, 12, 12, 2), activation="relu", bias=True).double()
        ws, bs = mlp.extract_weights()
        ws_g, bs_g, _ = apply_full_gauge_transform(ws, bs, seed=17, scale_log10_range=6.0)
        mlp_g = SmallMLP((8, 12, 12, 2), activation="relu", bias=True).double()
        mlp_g.load_weights(ws_g, bs_g)
        ck_mlp = compute_probe_cka_overlap(mlp, mlp_g, n_probes=128, n_null=6, seed=0, device="cpu")
        _assert_json_safe(ck_mlp)
        for c in ck_mlp["C_probe_per_layer"]:
            self.assertGreater(c, 1.0 - 1e-12)
        self.assertEqual(ck_mlp["k_star_pred"], 2)

        ck_tf = compute_probe_cka_overlap(tf, tf_g, n_probes=64, n_null=6, seed=0, seq_len=3, device="cpu")
        _assert_json_safe(ck_tf)
        for c in ck_tf["C_probe_per_layer"]:
            self.assertGreater(c, 1.0 - 1e-12)

    def test_cli_smoke_diagnose_compare_benchmark(self):
        import os
        import subprocess
        import sys
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_a = os.path.join(tmp, "a.pt")
            ckpt_b = os.path.join(tmp, "b.pt")
            m_a = SmallMLP((8, 12, 12, 2), activation="relu")
            m_b = SmallMLP((8, 12, 12, 2), activation="relu")
            torch.save({"arch": "mlp", "config": {"dims": [8, 12, 12, 2], "activation": "relu"}, "state_dict": m_a.state_dict()}, ckpt_a)
            torch.save({"arch": "mlp", "config": {"dims": [8, 12, 12, 2], "activation": "relu"}, "state_dict": m_b.state_dict()}, ckpt_b)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            base = [sys.executable, "-m", "small_matrix_rmt.cli"]

            r_diag = subprocess.run(base + ["diagnose", "--ckpt", ckpt_a, "--device", "cpu", "--n-probes", "64", "--n-rot", "4", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_diag.returncode, 0, msg=r_diag.stderr)
            j_diag = json.loads(r_diag.stdout)
            self.assertEqual(j_diag["architecture"], "mlp")

            r_cmp = subprocess.run(base + ["compare", "--ckpt-a", ckpt_a, "--ckpt-b", ckpt_b, "--method", "probe-cka", "--device", "cpu", "--n-null", "4", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_cmp.returncode, 0, msg=r_cmp.stderr)
            j_cmp = json.loads(r_cmp.stdout)
            self.assertIn("k_star_pred", j_cmp)

            r_bm = subprocess.run(base + ["benchmark", "--widths", "16", "32", "--device", "cpu", "--n-probes", "64", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_bm.returncode, 0, msg=r_bm.stderr)
            j_bm = json.loads(r_bm.stdout)
            self.assertEqual(len(j_bm["results"]), 2)

            # Audit regression: ResMLP --n-rot 0 MUST fail closed (S_struct is None)!
            ckpt_res = os.path.join(tmp, "res.pt")
            m_res = SmallResMLP(d_in=8, d_model=16, d_out=2, n_blocks=2, d_hidden=16, activation="relu")
            torch.save({"arch": "resmlp", "config": {"d_in": 8, "d_model": 16, "d_out": 2, "n_blocks": 2, "d_hidden": 16, "activation": "relu"}, "state_dict": m_res.state_dict()}, ckpt_res)
            r_res0 = subprocess.run(base + ["diagnose", "--ckpt", ckpt_res, "--device", "cpu", "--n-probes", "32", "--n-rot", "0", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_res0.returncode, 0, msg=r_res0.stderr)
            j_res0 = json.loads(r_res0.stdout)
            self.assertIsNone(j_res0["S_struct"])
            self.assertIn("p_rot", j_res0["S_struct_status"])

            # Audit regression: raw state_dict without --config raises clean ValueError (not TypeError)!
            ckpt_raw = os.path.join(tmp, "raw.pt")
            torch.save(m_res.state_dict(), ckpt_raw)
            r_raw = subprocess.run(base + ["diagnose", "--ckpt", ckpt_raw, "--arch", "resmlp", "--device", "cpu"], capture_output=True, text=True, env=env)
            self.assertNotEqual(r_raw.returncode, 0)
            self.assertIn("Pass --config", r_raw.stderr)

            # Audit regression: CharGPT --fast uses input-anchored wrapper (d_in_flat == seq_len * vocab_size)!
            from small_matrix_rmt import SmallCharGPT
            ckpt_gpt = os.path.join(tmp, "gpt.pt")
            m_gpt = SmallCharGPT(vocab_size=17, d_model=16, n_heads=2, n_layers=1, max_seq_len=16)
            torch.save({"arch": "chargpt", "config": {"vocab_size": 17, "d_model": 16, "n_heads": 2, "n_layers": 1, "max_seq_len": 16}, "state_dict": m_gpt.state_dict()}, ckpt_gpt)
            r_gpt_f = subprocess.run(base + ["diagnose", "--ckpt", ckpt_gpt, "--fast", "--seq-len", "4", "--device", "cpu", "--n-probes", "32", "--n-vjp-dirs", "8", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_gpt_f.returncode, 0, msg=r_gpt_f.stderr)
            j_gpt_f = json.loads(r_gpt_f.stdout)
            self.assertEqual(j_gpt_f["d_in_flat"], 4 * 17)

            # Audit regression: compare --method pullback --continuous-tokens
            ckpt_tf = os.path.join(tmp, "tf.pt")
            m_tf = SmallTransformer(vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=16, d_out=2, max_seq_len=8)
            torch.save({"arch": "transformer", "config": {"vocab_size": 16, "d_model": 16, "n_heads": 2, "n_layers": 1, "d_ff": 16, "d_out": 2, "max_seq_len": 8}, "state_dict": m_tf.state_dict()}, ckpt_tf)
            r_pb = subprocess.run(base + ["compare", "--ckpt-a", ckpt_tf, "--ckpt-b", ckpt_tf, "--method", "pullback", "--continuous-tokens", "--device", "cpu", "--n-null", "4", "--json"], capture_output=True, text=True, env=env)
            self.assertEqual(r_pb.returncode, 0, msg=r_pb.stderr)
            j_pb = json.loads(r_pb.stdout)
            self.assertEqual(j_pb["null_mode"], "input_haar_rotation")


class TestV020AuditRegressions(unittest.TestCase):
    def test_transformer_pure_ffn_diagonal_D_invariance(self):
        """Pure within-FFN ReLU D_l scaling (P_l=I) leaves S_struct_trf invariant < 1e-12."""
        torch.manual_seed(20261)
        tf = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=True, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        with torch.no_grad():
            for blk in tf.blocks:
                blk.norm1.weight.uniform_(0.5, 2.0)
                blk.norm2.weight.uniform_(0.5, 2.0)
            tf.final_norm.weight.uniform_(0.5, 2.0)

        rng = np.random.default_rng(20262)
        raw_d = tf.extract_weight_blocks()
        for blk in raw_d["blocks"]:
            s_l = np.power(10.0, rng.uniform(-2.0, 2.0, size=16))
            blk["W_ff1"] = s_l[:, None] * blk["W_ff1"]
            blk["W_ff2"] = blk["W_ff2"] / s_l[None, :]
            blk["b_ff1"] = s_l * blk["b_ff1"]

        tf_d = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", bias=True, eps=0.0, norm_affine=True, use_final_norm=True,
        ).double()
        tf_d.load_weight_blocks(raw_d)

        ids = torch.randint(0, 12, (6, 4))
        self.assertLess(float((tf(ids) - tf_d(ids)).abs().max().item()), 1e-12)

        d0 = diagnose_transformer(tf, seq_len=4, n_probes=32, n_rot=6, seed=7, compute_m4=True, device="cpu")
        d1 = diagnose_transformer(tf_d, seq_len=4, n_probes=32, n_rot=6, seed=7, compute_m4=True, device="cpu")
        _assert_metrics_close(
            d0,
            d1,
            [
                "S_struct", "S_struct_trf", "cs_p_rot", "m4_Z_rot_joint_max",
                "m4_Z_rot_joint_min", "l1_ffn_Z_rot_joint", "l2_ffn_Z_rot_joint",
                "m4_E_bend", "m4_F_NL", "m4_dirichlet_wh",
            ],
            tol=1e-12,
        )

    def test_stiefel_projected_denominator_exact_on_affine_and_nonlinear(self):
        """Matching Stiefel-projected cov_y_denom fixes F_NL & D_WH when d_out > K."""
        from small_matrix_rmt import benchmark_scalability, fast_vjp_m4_bending

        # 1. Exact rank-1 affine map nn.Linear(32, 64) with d_out=64 > K=16
        torch.manual_seed(20263)
        lin = nn.Linear(32, 64, bias=True).double()
        with torch.no_grad():
            u = torch.randn(64, 1, dtype=torch.float64)
            v = torch.randn(1, 32, dtype=torch.float64)
            lin.weight.copy_(u @ v)
        res_aff = fast_vjp_m4_bending(lin, 32, n_probes=2048, n_vjp_dirs=16, seed=0, device="cpu", dtype="float64")
        self.assertFalse(res_aff["output_exact"])
        self.assertLess(abs(res_aff["F_NL"]), 0.05)
        self.assertAlmostEqual(res_aff["dirichlet_wh"], 1.0, delta=0.05)

        # 2. Multi-output nonlinear SmallMLP((32, 32, 32, 65)) with K=16 vs exact compute_m4_module
        # (verified across 6 seeds to avoid single-draw Stiefel sampling variance)
        mlp65 = SmallMLP((32, 32, 32, 65), activation="gelu").double()
        e_f, e_d, e_r = [], [], []
        for s in range(6):
            m_ex = compute_m4_module(mlp65, 32, n_probes=512, seed=s, device="cpu", dtype="float64")
            m_fv = fast_vjp_m4_bending(mlp65, 32, n_probes=512, n_vjp_dirs=16, seed=s, device="cpu", dtype="float64")
            self.assertFalse(m_fv["output_exact"])
            e_f.append(abs(m_fv["F_NL"] - m_ex["F_NL"]) / max(m_ex["F_NL"], 1e-6))
            e_d.append(abs(m_fv["dirichlet_wh"] - m_ex["dirichlet_wh"]) / max(m_ex["dirichlet_wh"], 1e-6))
            e_r.append(abs(m_fv["r_bend"] - m_ex["r_bend"]) / max(m_ex["r_bend"], 1e-6))
        self.assertLess(float(np.mean(e_f)), 0.06)
        self.assertLess(float(np.mean(e_d)), 0.03)
        self.assertLess(float(np.mean(e_r)), 0.05)

        # 3. benchmark_scalability supports multi-output d_out=64 exercising k_eff=16 < 64
        bm = benchmark_scalability(widths=[32], d_out=64, n_vjp_dirs=16, n_probes=64, device="cpu")
        self.assertEqual(bm["d_out"], 64)
        self.assertFalse(bm["results"][0]["output_exact"])

    def test_resmlp_o64_exact_and_transformer_global_c_e_bend(self):
        """Exact O(64) res_jac_* invariance & global-c Transformer m4_E_bend invariance."""
        # 1. ResMLP d_model=64 exact O(64)
        torch.manual_seed(20264)
        res = SmallResMLP(
            d_in=12, d_model=64, d_out=2, n_blocks=2, d_hidden=32,
            activation="relu", eps=0.0, use_final_norm=True,
        ).double()
        rng = np.random.default_rng(20265)
        q64, _ = np.linalg.qr(rng.standard_normal((64, 64)))
        raw_r = res.extract_weight_blocks()
        raw_r["W_in"] = q64 @ raw_r["W_in"]
        for blk in raw_r["blocks"]:
            blk["W1"] = blk["W1"] @ q64.T
            blk["W2"] = q64 @ blk["W2"]
        raw_r["W_out"] = raw_r["W_out"] @ q64.T
        res_g = SmallResMLP(
            d_in=12, d_model=64, d_out=2, n_blocks=2, d_hidden=32,
            activation="relu", eps=0.0, use_final_norm=True,
        ).double()
        res_g.load_weight_blocks(raw_r)
        dr0 = diagnose_resmlp(res, n_probes=32, n_rot=0, seed=1, compute_m4=True, device="cpu")
        dr1 = diagnose_resmlp(res_g, n_probes=32, n_rot=0, seed=1, compute_m4=True, device="cpu")
        _assert_metrics_close(dr0, dr1, ["res_jac_stream_amp", "res_jac_blk_mean"], tol=1e-11)

        # 2. Transformer global residual scalar c = 2.7 leaves m4_E_bend exact!
        tf = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", eps=0.0, use_final_norm=True,
        ).double()
        c = 2.7
        raw_t = tf.extract_weight_blocks()
        raw_t["token_embed"] = c * raw_t["token_embed"]
        raw_t["pos_embed"] = c * raw_t["pos_embed"]
        for blk in raw_t["blocks"]:
            blk["W_O"] = c * blk["W_O"]
            blk["W_ff2"] = c * blk["W_ff2"]
        tf_c = SmallTransformer(
            vocab_size=12, d_model=16, n_heads=2, n_layers=2, d_ff=16, d_out=2,
            max_seq_len=6, activation="relu", eps=0.0, use_final_norm=True,
        ).double()
        tf_c.load_weight_blocks(raw_t)
        dt0 = diagnose_transformer(tf, seq_len=4, n_probes=32, n_rot=0, seed=3, compute_m4=True, device="cpu")
        dt1 = diagnose_transformer(tf_c, seq_len=4, n_probes=32, n_rot=0, seed=3, compute_m4=True, device="cpu")
        _assert_metrics_close(dt0, dt1, ["m4_E_bend", "m4_F_NL", "m4_dirichlet_wh", "attn_vo_fro_rel_min"], tol=1e-11)

    def test_lora_sequential_pairs_and_norm_weighted_global_cosine(self):
        """Skip parallel/cross-block q/k/v pairs & verify norm-weighted C_LoRA_global."""
        from small_matrix_rmt import SmallViT, compute_lora_concept_overlap, diagnose_lora_model

        vit = SmallViT(img_size=28, patch_size=7, d_model=16, n_heads=2, n_layers=2)
        vit.attach_lora(rank=4, alpha=8.0, target_names=("q_proj", "k_proj", "v_proj", "o_proj"))
        with torch.no_grad():
            for m in vit.modules():
                if hasattr(m, "lora_B"):
                    m.lora_B.normal_(0.0, 0.02)
        d_m = diagnose_lora_model(vit)
        by_name = {a["name"]: a for a in d_m["per_adapter"]}
        # q_proj/k_proj must NOT compose within OR across blocks!
        for b_idx in (0, 1):
            self.assertIsNone(by_name[f"blocks.{b_idx}.q_proj"]["Z_comp_next"])
            self.assertIsNone(by_name[f"blocks.{b_idx}.k_proj"]["Z_comp_next"])
            # v_proj SHOULD compose with o_proj in the same block!
            self.assertIsNotNone(by_name[f"blocks.{b_idx}.v_proj"]["Z_comp_next"])

        # True norm-weighted C_LoRA_global != unweighted C_LoRA_mean when norms differ!
        w_big = np.eye(4, dtype=np.float64) * 10.0
        w_small = np.eye(4, dtype=np.float64) * 1.0
        ov = compute_lora_concept_overlap([w_big, w_small], [w_big, -w_small])
        self.assertAlmostEqual(ov["C_LoRA_mean"], 0.0, places=12)
        self.assertAlmostEqual(ov["C_LoRA_global"], (100.0 - 1.0) / 101.0, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
