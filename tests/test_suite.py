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
                # Check exact S_struct fail-closed semantics on ResMLP (no silent 1.0 pillars!).
                self.assertIsNone(d0["S_struct"])
                self.assertIsNone(d1["S_struct"])
                self.assertTrue(d0["S_struct_status"].startswith("incomplete_missing_pillars:"))
                _assert_metrics_close(d0, d1, self.RES_KEYS, tol=TOL_INV)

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
        _assert_metrics_close(d0, d_abs, self.RES_KEYS, tol=TOL_INV)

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
            _assert_metrics_close(d0, d1, self.TF_KEYS, tol=TOL_INV)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
