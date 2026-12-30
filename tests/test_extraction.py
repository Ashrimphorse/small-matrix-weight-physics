"""Exhaustive machine-precision unit tests for concept_extraction.operators."""

from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from small_matrix_rmt import SmallMLP, SmallResMLP, SmallTransformer
from small_matrix_rmt import extraction as ce
from small_matrix_rmt.extraction import operators as ce_ops


def _haar_ortho(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * s[None, :]


def _haar_stiefel(r: int, d: int, rng: np.random.Generator) -> np.ndarray:
    q, rm = np.linalg.qr(rng.standard_normal((d, r)), mode="reduced")
    s = np.where(np.diag(rm) >= 0.0, 1.0, -1.0)
    return q * s[None, :]


class TestEngineA(unittest.TestCase):
    def test_proj_mean_exact_gauge_and_gamma_invariance(self) -> None:
        rng = np.random.default_rng(42)
        d_in, d_hid, r_c, r_n, M = 32, 32, 6, 4, 3
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:r_c, :]  # (r_c, d_in)

        W_base = []
        W_transformed = []
        W_gamma = []
        gamma = 1.0e4

        for m in range(M):
            N_m = _haar_stiefel(r_n, d_in - r_c, rng).T @ basis[r_c:, :]  # (r_n, d_in)
            A_m = rng.standard_normal((d_hid, r_c))
            E_m = rng.standard_normal((d_hid, r_n))
            W_m = A_m @ U0 + E_m @ N_m
            W_base.append(W_m)

            # Left O(d) + intra-concept O(r) + global positive scale
            Q_left = _haar_ortho(d_hid, rng)
            R_c = _haar_ortho(r_c, rng)
            R_n = _haar_ortho(r_n, rng)
            scale_m = float(np.exp(rng.uniform(-2.0, 2.0)))
            W_t = scale_m * Q_left @ (A_m @ R_c @ U0 + E_m @ R_n @ N_m)
            W_transformed.append(W_t)

            # Strong active nuisance amplitude gamma = 1e4
            W_g = A_m @ U0 + gamma * (E_m @ N_m)
            W_gamma.append(W_g)

        res_base = ce.grassmann_proj_mean(
            W_base, r_list=[r_c + r_n] * M, r_out=r_c, use_deflated_null=False
        )
        res_tr = ce.grassmann_proj_mean(
            W_transformed, r_list=[r_c + r_n] * M, r_out=r_c, use_deflated_null=False
        )
        res_gm = ce.grassmann_proj_mean(
            W_gamma, r_list=[r_c + r_n] * M, r_out=r_c, use_deflated_null=False
        )

        # Projector P_bar exact invariance to O(d) x O(r) x R_+
        err_p_tr = float(np.max(np.abs(res_base["P_bar"] - res_tr["P_bar"])))
        self.assertLess(err_p_tr, 1e-12, f"O(d)xO(r) P_bar error too large: {err_p_tr}")

        # U0_hat subspace projector exact invariance
        proj_base = res_base["U0_hat"].T @ res_base["U0_hat"]
        proj_tr = res_tr["U0_hat"].T @ res_tr["U0_hat"]
        err_u_tr = float(np.max(np.abs(proj_base - proj_tr)))
        self.assertLess(err_u_tr, 1e-12, f"O(d)xO(r) U0_hat projector error too large: {err_u_tr}")

        # Exact subspace recovery = 1.000
        self.assertGreater(ce.subspace_overlap(res_base["U0_hat"], U0), 1.0 - 1e-12)
        self.assertGreater(ce.subspace_overlap(res_tr["U0_hat"], U0), 1.0 - 1e-12)

        # Note: at gamma=1e4, condition number of W_m is ~1e4 (double precision retains ~12 digits)
        # So P_bar matches to < 1e-11 (in fact singular vectors lose ~log10(gamma)=4 digits -> ~1e-11, still ultra-tight!)
        err_p_gm = float(np.max(np.abs(res_base["P_bar"] - res_gm["P_bar"])))
        self.assertLess(err_p_gm, 1e-10, f"gamma=1e4 P_bar error too large: {err_p_gm}")
        # Verify exact recovery even at gamma=1e4!
        ov_gm = ce.subspace_overlap(res_gm["U0_hat"], U0)
        self.assertGreater(ov_gm, 1.0 - 1e-12, f"gamma=1e4 overlap degraded: {ov_gm}")

        # Compare against SpecGram and SVD(NaiveAvg)-Proj collapsing at gamma=1e4!
        res_sg = ce.grassmann_spec_gram(W_gamma, r_out=r_c, use_deflated_null=False)
        _, v_svd = ce.svd_naive_avg_proj(W_gamma, r=r_c)
        self.assertLess(ce.subspace_overlap(res_sg["U0_hat"], U0), 0.1)
        self.assertLess(ce.subspace_overlap(v_svd, U0), 0.1)

        # Check DeflatedNull exact rank detection on clean active-nuisance case
        res_dn = ce.grassmann_proj_mean(
            W_base, r_list=[r_c + r_n] * M, r_out=None, use_deflated_null=True, n_null=32, seed=7
        )
        self.assertEqual(res_dn["r_hat"], r_c)

    def test_spec_gram_and_compilation_and_baselines(self) -> None:
        rng = np.random.default_rng(123)
        d_in, d_hid, r_c, r_n = 32, 32, 4, 4
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:r_c, :]
        W_list = []
        models = []
        for m in range(2):
            N_m = _haar_stiefel(r_n, d_in - r_c, rng).T @ basis[r_c:, :]
            # Isotropic mutually orthogonal A_m and E_m inside d_hid
            Q_an = _haar_stiefel(r_c + r_n, d_hid, rng)
            Q_a = Q_an[:, :r_c]
            Q_n = Q_an[:, r_c:]
            W1 = Q_a @ U0 + 0.4 * (Q_n @ N_m)
            W_list.append(W1)
            mdl = SmallMLP([d_in, d_hid, d_hid, 1], activation="relu", bias=True)
            with torch.no_grad():
                mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
            models.append(mdl)

        res_sg = ce.grassmann_spec_gram(W_list, r_out=None, use_deflated_null=True, n_null=32, seed=1)
        self.assertEqual(res_sg["r_hat"], r_c)
        self.assertGreater(ce.subspace_overlap(res_sg["U0_hat"], U0), 0.999)

        # Left O(d) invariance of SpecGram
        W_rot = [_haar_ortho(d_hid, rng) @ w * 3.7 for w in W_list]
        res_sg_rot = ce.grassmann_spec_gram(W_rot, r_out=r_c, use_deflated_null=False)
        self.assertLess(float(np.max(np.abs(res_sg["G_bar"] - res_sg_rot["G_bar"]))), 1e-12)

        # Compile modes
        w_proj = ce.compile_proj_core(W_list[0], res_sg["U0_hat"])
        # Orthogonal nuisance energy should be near zero
        nuis_e = float(np.linalg.norm(w_proj @ (np.eye(d_in) - U0.T @ U0), "fro"))
        self.assertLess(nuis_e, 1e-12)

        w_etf = ce.compile_etf_core(res_sg["U0_hat"], d_out=d_hid, seed=0)
        s_etf = np.linalg.svd(w_etf, compute_uv=False)
        s_nz = s_etf[s_etf > 1e-10]
        self.assertEqual(s_nz.size, r_c)
        self.assertAlmostEqual(float(s_nz[0] / s_nz[-1]), 1.0, places=12)

        # Baselines run cleanly and preserve shapes/finite values
        w_na = ce.naive_avg_baseline(W_list)
        w_sr = ce.svd_naive_avg_raw(W_list, r=r_c)
        w_sp, v_sp = ce.svd_naive_avg_proj(W_list, r=r_c)
        self.assertEqual(w_na.shape, (d_hid, d_in))
        self.assertEqual(w_sr.shape, (d_hid, d_in))
        self.assertEqual(w_sp.shape, (d_hid, d_in))
        self.assertEqual(v_sp.shape, (r_c, d_in))

        ac = ce.align_core_baseline(models, n_restarts=3, seed=0, trunk_only=True)
        self.assertEqual(ac["layer1_avg"].shape, (d_hid, d_in))
        self.assertEqual(len(ac["cosine_sims"]), 1)

    def test_proj_mean_sv15_and_energy95_anisotropic_and_gamma(self) -> None:
        rng = np.random.default_rng(314)
        d_in, d_hid, r_c, r_n, M = 32, 32, 4, 4, 3
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:r_c, :]

        # (a) Strongly anisotropic WD-decayed rank-4 matrices (no nuisance, skewed spectrum
        #     where Gavish-Donoho can under-select < 4) + small Gaussian noise floor
        s_skew = np.array([1.0, 0.55, 0.30, 0.18], dtype=np.float64)
        W_aniso = []
        for _ in range(M):
            Q_left = _haar_stiefel(r_c, d_hid, rng)
            R_c = _haar_ortho(r_c, rng)
            noise = 0.004 * rng.standard_normal((d_hid, d_in))
            W_m = (Q_left * s_skew[None, :]) @ R_c @ U0 + noise
            W_aniso.append(W_m)

        for mode in ("sv15", "energy95"):
            res = ce.grassmann_proj_mean(
                W_aniso, r_list=mode, r_out=None, use_deflated_null=True, n_null=32, seed=5
            )
            self.assertEqual(res["r_hat"], r_c, f"{mode} aniso r_hat={res['r_hat']}, ranks={res['ranks']}")
            ov = ce.subspace_overlap(res["U0_hat"], U0)
            self.assertGreater(ov, 0.99, f"{mode} aniso overlap={ov}")

        # (b) Strong active-nuisance gamma = 2.5 matrices:
        #     sv15 threshold is 0.15 * 2.5 = 0.375 < 1.0, so it recovers exact r_hat == 4.
        #     Note: for energy95, 1 signal SV contributes 1/(4*6.25+4)=3.45% < 5%, so
        #     energy95 drops 1 signal SV at gamma=2.5 (ranks=[7,7,7]) while recovering
        #     exact r_hat == 4 at gamma=1.5 (1/(4*2.25+4)=7.69% > 5%).
        gamma = 2.5
        W_gam = []
        for _ in range(M):
            N_m = _haar_stiefel(r_n, d_in - r_c, rng).T @ basis[r_c:, :]
            Q_an = _haar_stiefel(r_c + r_n, d_hid, rng)
            Q_a = Q_an[:, :r_c]
            Q_n = Q_an[:, r_c:]
            W_m = Q_a @ U0 + gamma * (Q_n @ N_m)
            W_gam.append(W_m)

        res_sv = ce.grassmann_proj_mean(
            W_gam, r_list="sv15", r_out=None, use_deflated_null=True, n_null=32, seed=9
        )
        self.assertEqual(res_sv["r_hat"], r_c, f"sv15 gamma=2.5 r_hat={res_sv['r_hat']}, ranks={res_sv['ranks']}")
        ov_sv = ce.subspace_overlap(res_sv["U0_hat"], U0)
        self.assertGreater(ov_sv, 0.99, f"sv15 gamma=2.5 overlap={ov_sv}")

        res_e_hi = ce.grassmann_proj_mean(
            W_gam, r_list="energy95", r_out=None, use_deflated_null=True, n_null=32, seed=9
        )
        self.assertEqual(res_e_hi["ranks"], [7, 7, 7])

        # Verify energy95 recovers exact r_hat == 4 at gamma = 1.5
        gamma_mid = 1.5
        W_gam_mid = []
        for _ in range(M):
            N_m = _haar_stiefel(r_n, d_in - r_c, rng).T @ basis[r_c:, :]
            Q_an = _haar_stiefel(r_c + r_n, d_hid, rng)
            Q_a = Q_an[:, :r_c]
            Q_n = Q_an[:, r_c:]
            W_m = Q_a @ U0 + gamma_mid * (Q_n @ N_m)
            W_gam_mid.append(W_m)

        res_e_mid = ce.grassmann_proj_mean(
            W_gam_mid, r_list="energy95", r_out=None, use_deflated_null=True, n_null=32, seed=9
        )
        self.assertEqual(res_e_mid["r_hat"], r_c, f"energy95 gamma=1.5 r_hat={res_e_mid['r_hat']}, ranks={res_e_mid['ranks']}")
        self.assertGreater(ce.subspace_overlap(res_e_mid["U0_hat"], U0), 0.99)

    def test_free_prob_bulk_edge_vs_mc(self) -> None:
        rng = np.random.default_rng(2026)
        D = 400
        cases = [(2, 0.15), (3, 0.25), (4, 0.20), (6, 0.15)]
        for M, alpha in cases:
            r_n = int(round(alpha * D))
            alpha_exact = r_n / D
            pred = ce.free_prob_bulk_edge(M, alpha_exact)
            P_bar = np.zeros((D, D), dtype=np.float64)
            for _ in range(M):
                q = _haar_stiefel(r_n, D, rng)
                P_bar += q @ q.T
            P_bar /= M
            ev = np.linalg.eigvalsh(0.5 * (P_bar + P_bar.T))
            emp_max = float(ev[-1])
            err = abs(emp_max - pred["lambda_plus"])
            self.assertLess(err, 0.015, f"M={M}, alpha={alpha_exact}: emp={emp_max}, pred={pred['lambda_plus']}, err={err}")
            # Also verify algebra identity between both Thm 1b formulas
            alt_edge = (1.0 + (M - 2) * alpha_exact + 2.0 * math.sqrt((M - 1) * alpha_exact * (1.0 - alpha_exact))) / M
            self.assertAlmostEqual(pred["lambda_plus"], alt_edge, places=14)
            self.assertAlmostEqual(pred["lambda_plus"] + pred["delta_gap"], 1.0, places=14)


class TestTheorem2eGramGates(unittest.TestCase):
    def test_zero_diag_off_gram_exact_zero_mean_and_gauge_invariance(self) -> None:
        rng = np.random.default_rng(11)
        V, d_model = 17, 32
        E_a = rng.standard_normal((V, d_model))
        E_b = rng.standard_normal((V, d_model))
        Q_res = _haar_ortho(d_model, rng)

        res = ce.zero_diag_off_gram_overlap(E_a, E_b, n_perm=512, seed=0)
        self.assertLess(abs(res["exact_null_mean"]), 1e-14)
        self.assertLess(abs(res["null_mean"]), 0.03)

        # Exact O(d_model) invariance & self-overlap = 1.0
        res_same = ce.zero_diag_off_gram_overlap(E_a, E_a @ Q_res.T, n_perm=128, seed=0)
        self.assertAlmostEqual(res_same["raw_overlap"], 1.0, places=13)
        self.assertLess(abs(res_same["exact_null_mean"]), 1e-14)

    def test_zero_diag_off_gram_exhaustive_tiny_v(self) -> None:
        import itertools

        rng = np.random.default_rng(5)
        V, d_model = 5, 16
        E_a = rng.standard_normal((V, d_model))
        E_b = rng.standard_normal((V, d_model))
        A = ce_ops._off_diag_zero_center_gram(E_a)
        B = ce_ops._off_diag_zero_center_gram(E_b)
        denom = float(np.linalg.norm(A, "fro") * np.linalg.norm(B, "fro"))
        vals = [
            float(np.sum(A * B[np.ix_(pi, pi)]) / denom)
            for pi in itertools.permutations(range(V))
        ]
        self.assertLess(abs(float(np.mean(vals))), 1e-14)

    def test_zero_diag_trace_gram_symmetric_schur_variance(self) -> None:
        rng = np.random.default_rng(99)
        d_in, d_model = 16, 32
        W_a = rng.standard_normal((d_in, d_model))
        W_b = rng.standard_normal((d_in, d_model))

        res = ce.zero_diag_trace_gram_overlap(W_a, W_b, symmetric=True, n_haar=2000, seed=7)
        exact_var = 2.0 / ((d_in - 1) * (d_in + 2))
        self.assertAlmostEqual(res["exact_null_var"], exact_var, places=15)
        self.assertEqual(res["null_mean"], 0.0)
        self.assertLess(abs(res["mc_null_mean"]), 0.015)
        mc_var = res["mc_null_std"] ** 2
        rel_var_err = abs(mc_var - exact_var) / exact_var
        self.assertLess(rel_var_err, 0.12, f"Schur var mismatch: mc={mc_var}, exact={exact_var}")

        # Non-symmetric pullback mode
        K_a = rng.standard_normal((d_in, d_in))
        K_b = rng.standard_normal((d_in, d_in))
        res_ns = ce.zero_diag_trace_gram_overlap(K_a, K_b, symmetric=False, n_haar=512, seed=3)
        self.assertIsNone(res_ns["exact_null_var"])
        self.assertLess(abs(res_ns["null_mean"]), 0.03)
        self.assertTrue(math.isfinite(res_ns["z_gram"]))

        # Exact Transformer G_res x (GL(d_head)^2)^H gauge invariance on E, K_QK, K_VO
        import copy

        t_mdl = SmallTransformer(vocab_size=17, d_model=16, n_heads=2, n_layers=2, bias=False)
        pb1 = ce.compute_transformer_pullbacks(t_mdl)
        t_rot = copy.deepcopy(t_mdl)
        Q_res = _haar_ortho(16, rng)
        with torch.no_grad():
            e_t = t_rot.token_embed.weight.double().numpy()
            t_rot.token_embed.weight.copy_(torch.tensor(e_t @ Q_res.T, dtype=torch.float32))
            for blk in t_rot.blocks:
                n_h, d_h = blk.n_heads, blk.d_head
                wq = blk.q_proj.weight.double().numpy().reshape(n_h, d_h, 16)
                wk = blk.k_proj.weight.double().numpy().reshape(n_h, d_h, 16)
                wv = blk.v_proj.weight.double().numpy().reshape(n_h, d_h, 16)
                wo = blk.o_proj.weight.double().numpy().reshape(16, n_h, d_h).transpose(1, 0, 2)
                wq_n, wk_n, wv_n, wo_n = np.empty_like(wq), np.empty_like(wk), np.empty_like(wv), np.empty_like(wo)
                for h in range(n_h):
                    g_qk = rng.standard_normal((d_h, d_h)) + 3.0 * np.eye(d_h)
                    g_vo = rng.standard_normal((d_h, d_h)) + 3.0 * np.eye(d_h)
                    wq_n[h] = g_qk @ wq[h] @ Q_res.T
                    wk_n[h] = np.linalg.inv(g_qk).T @ wk[h] @ Q_res.T
                    wv_n[h] = g_vo @ wv[h] @ Q_res.T
                    wo_n[h] = Q_res @ wo[h] @ np.linalg.inv(g_vo)
                blk.q_proj.weight.copy_(torch.tensor(wq_n.reshape(16, 16), dtype=torch.float32))
                blk.k_proj.weight.copy_(torch.tensor(wk_n.reshape(16, 16), dtype=torch.float32))
                blk.v_proj.weight.copy_(torch.tensor(wv_n.reshape(16, 16), dtype=torch.float32))
                blk.o_proj.weight.copy_(torch.tensor(wo_n.transpose(1, 0, 2).reshape(16, 16), dtype=torch.float32))
        pb2 = ce.compute_transformer_pullbacks(t_rot)
        ov_e = ce.zero_diag_off_gram_overlap(pb1["E"], pb2["E"], n_perm=64)["raw_overlap"]
        ov_qk = ce.zero_diag_trace_gram_overlap(pb1["K_QK"][0][0], pb2["K_QK"][0][0], symmetric=False, n_haar=64)["raw_overlap"]
        ov_vo = ce.zero_diag_trace_gram_overlap(pb1["K_VO"][1][1], pb2["K_VO"][1][1], symmetric=False, n_haar=64)["raw_overlap"]
        self.assertAlmostEqual(ov_e, 1.0, places=5)
        self.assertAlmostEqual(ov_qk, 1.0, places=5)
        self.assertAlmostEqual(ov_vo, 1.0, places=5)


class TestRepCoreAndPRCondRepCore(unittest.TestCase):
    def test_adaptive_probe_sigma_dead_relu_rescue(self) -> None:
        rng = np.random.default_rng(7)
        W1 = rng.standard_normal((64, 32))
        W1 /= np.linalg.norm(W1, axis=1, keepdims=True)
        b1_neg = np.full(64, -4.0)
        sig = ce.adaptive_probe_sigma(W1, b1_neg)
        self.assertAlmostEqual(sig, 6.0, places=12)

        Z1 = rng.normal(0.0, 1.0, size=(2000, 32))
        Za = rng.normal(0.0, sig, size=(2000, 32))
        frac_1 = float(np.mean((Z1 @ W1.T + b1_neg) > 0.0))
        frac_a = float(np.mean((Za @ W1.T + b1_neg) > 0.0))
        self.assertLess(frac_1, 0.02)
        self.assertGreater(frac_a, 0.20)

    def test_repcore_maxvar_cca_exact_equivalence(self) -> None:
        rng = np.random.default_rng(13)
        N, r_s, r_n, M = 600, 5, 4, 3
        shared = rng.standard_normal((N, r_s))
        H_list = []
        Q_list = []
        for _ in range(M):
            nuis = rng.standard_normal((N, r_n))
            mix_s = rng.standard_normal((r_s, 12))
            mix_n = rng.standard_normal((r_n, 12))
            H = shared @ mix_s + nuis @ mix_n
            H_list.append(H)
            hc = H - H.mean(axis=0, keepdims=True)
            u, s, _ = np.linalg.svd(hc, full_matrices=False)
            Q_list.append(u[:, (s * s) > 1e-4 * s[0] ** 2])

        res = ce.repcore_maxvar_cca(H_list, reg=1e-4, return_functions=True)
        # Dual C eigenvalues must match N x N projector mean P_bar exactly!
        P_bar = sum(q @ q.T for q in Q_list) / M
        ev_p = np.sort(np.linalg.eigvalsh(0.5 * (P_bar + P_bar.T)))[::-1]
        k = len(res["evals"])
        self.assertLess(float(np.max(np.abs(res["evals"] - ev_p[:k]))), 1e-12)
        # First r_s eigenvalues should equal 1.0 identically
        self.assertLess(float(np.max(np.abs(res["evals"][:r_s] - 1.0))), 1e-12)
        # Orthonormality of canonical functions (1/N) Psi^T Psi = I
        psi = res["psi"][:, :r_s]
        self.assertLess(float(np.max(np.abs((psi.T @ psi) / N - np.eye(r_s)))), 1e-12)

    def test_pr_cond_repcore_exact_active_pr_norm_preservation(self) -> None:
        """Verify Proof A.11 exact Frobenius norm identities to < 1e-13."""
        rng = np.random.default_rng(55)
        N, d = 1024, 32
        # Construct strongly anisotropic H_prev (rank ~ 8 active PCs)
        s_spec = np.array([10.0 / (1.0 + 0.5 * i) if i < 8 else 1e-2 for i in range(d)])
        u = _haar_stiefel(d, N, rng)
        v = _haar_ortho(d, rng)
        H_prev = u @ np.diag(s_spec) @ v.T
        H_prev_c = H_prev - H_prev.mean(axis=0, keepdims=True)
        V_eff, r_eff = ce_ops._active_pr_subspace(H_prev_c)
        self.assertLess(r_eff, d)
        Pi_perp = np.eye(d) - V_eff @ V_eff.T

        W_l = rng.standard_normal((d, d))
        orig_eff = float(np.linalg.norm(W_l @ V_eff, "fro") ** 2)
        orig_perp = float(np.linalg.norm(W_l @ Pi_perp, "fro") ** 2)
        orig_tot = float(np.linalg.norm(W_l, "fro") ** 2)

        for _ in range(16):
            Q_b = _haar_ortho(r_eff, rng)
            Q_full = V_eff @ Q_b @ V_eff.T + Pi_perp
            # Orthogonality of Q_full
            self.assertLess(float(np.max(np.abs(Q_full.T @ Q_full - np.eye(d)))), 1e-13)
            rot_eff = float(np.linalg.norm(W_l @ Q_full @ V_eff, "fro") ** 2)
            rot_perp = float(np.linalg.norm(W_l @ Q_full @ Pi_perp, "fro") ** 2)
            rot_tot = float(np.linalg.norm(W_l @ Q_full, "fro") ** 2)
            self.assertLess(abs(rot_eff - orig_eff), 1e-12)
            self.assertLess(abs(rot_perp - orig_perp), 1e-12)
            self.assertLess(abs(rot_tot - orig_tot), 1e-12)

    def test_pr_cond_repcore_smoke_all_archs_and_repcore_ops(self) -> None:
        torch.manual_seed(0)
        ma = SmallMLP([16, 16, 16, 1], activation="relu", bias=True)
        mb = SmallMLP([16, 16, 16, 1], activation="relu", bias=True)
        # Random independent models -> fail-closed k=0
        loc_mlp = ce.pr_cond_repcore_localize(ma, mb, arch="mlp", n_probes=512, n_null=12, seed=0)
        self.assertEqual(loc_mlp["k_star_pred"], 0)
        self.assertEqual(len(loc_mlp["z_cond_per_layer"]), 2)

        # Identical models -> positive detection at Layer 1+
        loc_same = ce.pr_cond_repcore_localize(ma, ma, arch="mlp", n_probes=512, n_null=12, seed=0)
        self.assertGreaterEqual(loc_same["k_star_pred"], 1)

        # ResMLP smoke
        ra = SmallResMLP(16, 16, 1, n_blocks=2, bias=True)
        rb = SmallResMLP(16, 16, 1, n_blocks=2, bias=True)
        loc_res = ce.pr_cond_repcore_localize(ra, rb, arch="resmlp", n_probes=512, n_null=12, seed=0)
        self.assertEqual(len(loc_res["z_cond_per_layer"]), 3)
        self.assertEqual(loc_res["k_star_pred"], 0)

        # Transformer smoke
        ta = SmallTransformer(vocab_size=17, d_model=16, n_heads=2, n_layers=2, d_out=1, bias=True)
        tb = SmallTransformer(vocab_size=17, d_model=16, n_heads=2, n_layers=2, d_out=1, bias=True)
        loc_tr = ce.pr_cond_repcore_localize(ta, tb, arch="transformer", n_probes=289, n_null=12, seed=0)
        self.assertEqual(len(loc_tr["z_cond_per_layer"]), 3)

        # RepCore-Proj & RepCore-Distill smoke on identical-trunk models
        mc = SmallMLP([16, 16, 16, 1], activation="relu", bias=True)
        with torch.no_grad():
            mc.linears[0].weight.copy_(ma.linears[0].weight)
            mc.linears[0].bias.copy_(ma.linears[0].bias)
        rp = ce.repcore_proj([ma, mc], layer_k=1, n_probes=512, n_null=8, seed=0)
        self.assertGreater(rp["r_used"], 0)
        rd = ce.repcore_distill([ma, mc], layer_k=1, steps=20, n_probes=512, n_null=8, r_out=4, seed=0)
        self.assertTrue(math.isfinite(rd["distill_r2"]))

    def test_repcore_rank_null_recovers_depth2(self) -> None:
        """Verify fixed Thm-4 input-rotation null recovers shared Depth-2 & rejects ortho."""
        rng = np.random.default_rng(2718)
        d_in, d_hid = 32, 32
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:8, :]  # shared 8D Layer-1 concept
        N1 = basis[8:14, :]  # model 1 nuisance
        N2 = basis[14:20, :]  # model 2 nuisance

        # Shared 4D Layer-2 concept mapping built identically on top of U0 x
        W1_sh_a = _haar_stiefel(8, 12, rng) @ U0  # (12, 32)
        # Signed-permuted Layer-1 basis (exact ReLU equivariance) -> same L2 function
        perm = rng.permutation(12)
        W1_sh_b = W1_sh_a[perm, :]
        L2_core = rng.standard_normal((4, 12))
        L2_core_b = L2_core[:, perm]

        def make_mlp(W1_sh: np.ndarray, N_m: np.ndarray, W2_core: np.ndarray, nuis_seed: int) -> SmallMLP:
            rr = np.random.default_rng(nuis_seed)
            mdl = SmallMLP([d_in, d_hid, d_hid, 1], activation="relu", bias=True)
            with torch.no_grad():
                W1 = np.zeros((d_hid, d_in), dtype=np.float64)
                W1[:12, :] = W1_sh
                W1[12:24, :] = rr.standard_normal((12, N_m.shape[0])) @ N_m / math.sqrt(N_m.shape[0])
                W1[24:, :] = 0.05 * rr.standard_normal((d_hid - 24, d_in)) / math.sqrt(d_in)
                b1 = np.zeros(d_hid, dtype=np.float64)

                # Layer 2: first 8 units carry shared 4D antithetic L2 concept; next 12 carry L1/L2 nuisance
                W2 = np.zeros((d_hid, d_hid), dtype=np.float64)
                W2[:4, :12] = W2_core / math.sqrt(12.0)
                W2[4:8, :12] = -W2_core / math.sqrt(12.0)
                W2[8:20, 12:24] = rr.standard_normal((12, 12)) / math.sqrt(12.0)
                W2[20:, :] = 0.02 * rr.standard_normal((d_hid - 20, d_hid)) / math.sqrt(d_hid)
                b2 = np.zeros(d_hid, dtype=np.float64)

                mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
                mdl.linears[0].bias.copy_(torch.tensor(b1, dtype=torch.float32))
                mdl.linears[1].weight.copy_(torch.tensor(W2, dtype=torch.float32))
                mdl.linears[1].bias.copy_(torch.tensor(b2, dtype=torch.float32))
            return mdl

        m1 = make_mlp(W1_sh_a, N1, L2_core, nuis_seed=1)
        m2 = make_mlp(W1_sh_b, N2, L2_core_b, nuis_seed=2)
        rp_shared = ce.repcore_proj([m1, m2], layer_k=2, n_probes=2048, reg=2e-3, n_null=16, seed=0)
        self.assertGreaterEqual(
            rp_shared["r_hat"], 2,
            f"Expected r_hat>=2 on shared Depth-2 pair, got {rp_shared['r_hat']} "
            f"(top evals={rp_shared['evals'][:5]}, null_mu={rp_shared['null_mean']:.4f}, sd={rp_shared['null_std']:.4f})",
        )

        # Orthogonal concept pair (disjoint input subspaces U0 vs basis[20:28]) -> r_hat == 0
        U_orth = basis[20:28, :]
        W1_orth = _haar_stiefel(8, 12, rng) @ U_orth
        m_orth = make_mlp(W1_orth, basis[28:32, :], L2_core, nuis_seed=3)
        rp_orth = ce.repcore_proj([m1, m_orth], layer_k=2, n_probes=2048, reg=2e-3, n_null=16, seed=0)
        self.assertEqual(
            rp_orth["r_hat"], 0,
            f"Expected r_hat==0 on orthogonal Depth-2 pair, got {rp_orth['r_hat']} "
            f"(top evals={rp_orth['evals'][:5]}, null_mu={rp_orth['null_mean']:.4f}, sd={rp_orth['null_std']:.4f})",
        )

    def test_repcore_proj_survives_downstream_reset(self) -> None:
        """Test #20: frozen post-activation buffer pi_a1 survives linears[2:] reset."""
        rng = np.random.default_rng(2027)
        d_in, d_hid = 32, 32
        basis = _haar_ortho(d_in, rng)
        U0 = basis[:8, :]
        N1 = basis[8:14, :]
        N2 = basis[14:20, :]

        W1_sh_a = _haar_stiefel(8, 12, rng) @ U0
        perm = rng.permutation(12)
        W1_sh_b = W1_sh_a[perm, :]
        L2_core = rng.standard_normal((4, 12))
        L2_core_b = L2_core[:, perm]

        def make_mlp(W1_sh: np.ndarray, N_m: np.ndarray, W2_core: np.ndarray, nuis_seed: int) -> SmallMLP:
            rr = np.random.default_rng(nuis_seed)
            mdl = SmallMLP([d_in, d_hid, d_hid, 1], activation="relu", bias=True)
            with torch.no_grad():
                W1 = np.zeros((d_hid, d_in), dtype=np.float64)
                W1[:12, :] = W1_sh
                W1[12:24, :] = rr.standard_normal((12, N_m.shape[0])) @ N_m / math.sqrt(N_m.shape[0])
                W1[24:, :] = 0.05 * rr.standard_normal((d_hid - 24, d_in)) / math.sqrt(d_in)
                b1 = np.zeros(d_hid, dtype=np.float64)

                W2 = np.zeros((d_hid, d_hid), dtype=np.float64)
                W2[:4, :12] = W2_core / math.sqrt(12.0)
                W2[4:8, :12] = -W2_core / math.sqrt(12.0)
                W2[8:20, 12:24] = rr.standard_normal((12, 12)) / math.sqrt(12.0)
                W2[20:, :] = 0.02 * rr.standard_normal((d_hid - 20, d_hid)) / math.sqrt(d_hid)
                b2 = np.zeros(d_hid, dtype=np.float64)

                mdl.linears[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
                mdl.linears[0].bias.copy_(torch.tensor(b1, dtype=torch.float32))
                mdl.linears[1].weight.copy_(torch.tensor(W2, dtype=torch.float32))
                mdl.linears[1].bias.copy_(torch.tensor(b2, dtype=torch.float32))
            return mdl

        m1 = make_mlp(W1_sh_a, N1, L2_core, nuis_seed=11)
        m2 = make_mlp(W1_sh_b, N2, L2_core_b, nuis_seed=12)

        rp = ce.repcore_proj([m1, m2], layer_k=2, n_probes=2048, reg=2e-3, n_null=16, seed=0)
        proj_model = rp["proj_model"]
        self.assertIsInstance(proj_model, ce.ProjectedTrunkMLP)
        self.assertIs(proj_model, rp["model"])
        self.assertGreaterEqual(rp["r_used"], 2)
        self.assertLess(rp["r_used"], d_hid)

        b1_only = copy.deepcopy(m1)
        pi_before = proj_model.pi_a1.detach().clone()

        # Matched-seed downstream reset on all layers >= 2 (linears[2:])
        torch.manual_seed(9001)
        for lin in proj_model.linears[2:]:
            lin.reset_parameters()
        torch.manual_seed(9001)
        for lin in b1_only.linears[2:]:
            lin.reset_parameters()

        # Confirm frozen buffer pi_a1 was untouched by reset_parameters()
        self.assertLess(float(torch.max(torch.abs(proj_model.pi_a1 - pi_before)).item()), 1e-12)

        captured_in = {}

        def _pre_hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...]) -> None:
            captured_in["h2"] = inp[0].detach().clone()

        handle = proj_model.linears[2].register_forward_pre_hook(_pre_hook)
        try:
            x = torch.tensor(rng.standard_normal((256, d_in)), dtype=torch.float32)
            with torch.no_grad():
                out_proj = proj_model(x)
                out_b1 = b1_only(x)
                h2_method = proj_model.forward_layer_k(x)
        finally:
            handle.remove()

        # (a) Layer-2 post-activation entering linears[2] lies strictly in im(Pi_A1)
        h2_np = captured_in["h2"].double().numpy()
        pi_np = rp["Pi_A1"]
        resid = float(np.linalg.norm(h2_np - h2_np @ pi_np, "fro") / max(np.linalg.norm(h2_np, "fro"), 1e-12))
        max_abs_resid = float(np.max(np.abs(h2_np - h2_np @ pi_np)))
        self.assertLess(resid, 1e-5, f"Relative orthogonal residual too large: {resid}")
        self.assertLess(max_abs_resid, 1e-5, f"Max abs orthogonal residual too large: {max_abs_resid}")
        self.assertLess(float(torch.max(torch.abs(captured_in["h2"] - h2_method)).item()), 1e-6)

        # (b) Projected model differs nontrivially from unprojected B1_only_k2
        mean_diff = float(torch.mean(torch.abs(out_proj - out_b1)).item())
        max_diff = float(torch.max(torch.abs(out_proj - out_b1)).item())
        self.assertGreater(mean_diff, 1e-2, f"proj_model matched B1_only_k2 too closely: mean_diff={mean_diff}")
        self.assertGreater(max_diff, 5e-2, f"proj_model matched B1_only_k2 too closely: max_diff={max_diff}")

        # (c) full_tensor_norm_match unwraps ProjectedTrunkMLP <-> SmallMLP cleanly (all 6 tensors)
        nm_res = ce.full_tensor_norm_match(proj_model, m1, inplace=False, tol=1e-6, strict=True)
        self.assertEqual(nm_res["n_matched"], 6)
        self.assertEqual(nm_res["n_skipped"], 0)
        self.assertLess(nm_res["max_rel_err"], 1e-6)
        self.assertIsInstance(nm_res["model"], ce.ProjectedTrunkMLP)
        with self.assertRaises(ValueError):
            ce.full_tensor_norm_match(proj_model, {"nonexistent.weight": 1.0}, strict=True)

        # (d) Linear-only nn.Sequential preserves identity activation (no spurious ReLU)
        lin_a = nn.Sequential(nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False), nn.Linear(8, 2, bias=False))
        lin_b = copy.deepcopy(lin_a)
        rp_lin = ce.repcore_proj([lin_a, lin_b], layer_k=1, n_probes=512, n_null=8, r_out=8, seed=0)
        pm_lin = rp_lin["proj_model"]
        self.assertEqual(pm_lin.activation_name, "identity")
        x_lin = torch.tensor(rng.standard_normal((16, 8)), dtype=torch.float32)
        with torch.no_grad():
            h1_lin = pm_lin.forward_layer_k(x_lin)
            expected_h1 = torch.nn.functional.linear(lin_a[0](x_lin), pm_lin.pi_a1)
            self.assertLess(float(torch.min(h1_lin).item()), -0.1, "Identity activation collapsed negative values!")
            self.assertLess(float(torch.max(torch.abs(h1_lin - expected_h1)).item()), 1e-6)

        # Direct ProjectedTrunkMLP on GELU nn.Sequential infers 'gelu' accurately
        gelu_seq = nn.Sequential(nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 4))
        pm_gelu = ce.ProjectedTrunkMLP(gelu_seq, layer_k=1, pi_a1=np.eye(8))
        self.assertEqual(pm_gelu.activation_name, "gelu")

        # (e) Confirm zero _compat duplication
        self.assertNotIn("concept_extraction._compat", sys.modules)


class TestCompositionOperators(unittest.TestCase):
    def test_regime_i_direct_sum_exact_zero_mixing(self) -> None:
        rng = np.random.default_rng(17)
        d_in, d_out, r = 32, 32, 4
        basis = _haar_ortho(d_in, rng)
        U_list = [basis[i * r : (i + 1) * r, :] for i in range(2)]
        info = ce.compose_direct_sum_2r(U_list, d_out=d_out, seed=0, return_info=True)
        W_ds = info["W_comp"]
        Q_list = info["Q_list"]

        x = rng.standard_normal((500, d_in))
        h = np.maximum(x @ W_ds.T, 0.0)
        # Exact linear reconstruction s_a = sqrt(2) * Q_a^T (h_+ - h_-)!
        for a, u_a in enumerate(U_list):
            sl_p, sl_n = info["block_slices"][a]
            diff = h[:, sl_p] - h[:, sl_n]
            q_a = Q_list[a][sl_p, :] * math.sqrt(2.0)  # (half, r)
            s_hat = math.sqrt(2.0) * (diff @ q_a)
            s_true = x @ u_a.T
            self.assertLess(float(np.max(np.abs(s_hat - s_true))), 1e-12)
            # Also verify full Q_list[a] linear decoder: 2 * h @ Q_list[a] == s_true
            self.assertLess(float(np.max(np.abs(2.0 * (h @ Q_list[a]) - s_true))), 1e-12)

            # Zero cross-talk when perturbing the OTHER concept!
            x_pert = x + rng.standard_normal((500, r)) @ U_list[1 - a]
            h_pert = np.maximum(x_pert @ W_ds.T, 0.0)
            self.assertLess(float(np.max(np.abs(h_pert[:, sl_p] - h[:, sl_p]))), 1e-12)
            self.assertLess(float(np.max(np.abs(h_pert[:, sl_n] - h[:, sl_n]))), 1e-12)

        # DirectSum_r and Rotated_Ortho_Q shapes
        W_r = ce.compose_direct_sum_r(U_list, d_out=d_out, seed=0)
        W_rot = ce.compose_rotated_ortho_q(W_ds, seed=0)
        self.assertEqual(W_r.shape, (d_out, d_in))
        self.assertEqual(W_rot.shape, (d_out, d_in))
        # Orthogonal subspace preserved by Q_mix, yet ReLU mixes coordinates!
        s_ds = np.linalg.svd(W_ds, compute_uv=False)
        s_rot = np.linalg.svd(W_rot, compute_uv=False)
        self.assertLess(float(np.max(np.abs(s_ds - s_rot))), 1e-12)
        h_rot = np.maximum(x @ W_rot.T, 0.0)
        self.assertGreater(float(np.mean(np.abs(h_rot - h))), 0.1)

    def test_grassmann_etf_kappa2_and_welch_optimality(self) -> None:
        rng = np.random.default_rng(77)
        cases = [(16, 4, 5), (16, 4, 6), (16, 4, 8), (32, 8, 6)]
        for d, r, M in cases:
            d_in = M * r
            basis = _haar_ortho(d_in, rng)
            U_list = [basis[i * r : (i + 1) * r, :] for i in range(M)]
            etf = ce.compose_grassmann_etf(U_list, d_out=d, n_iters=400, seed=0)
            i_w = ce.chordal_welch_bound(d, r, M)

            self.assertAlmostEqual(etf["kappa2"], 1.0, delta=1e-5, msg=f"case {(d,r,M)}: kappa2={etf['kappa2']}")
            self.assertAlmostEqual(etf["sv_ratio"], 1.0, delta=1e-5)
            self.assertLess(etf["tightness_err"], 1e-5)
            self.assertLess(etf["isometry_err"], 1e-4)
            # Near-exact chordal Welch equality!
            self.assertLess(
                abs(etf["max_interf"] - i_w), 0.015,
                f"case {(d,r,M)}: max_interf={etf['max_interf']}, Welch={i_w}",
            )

            # Strictly dominates RandOrtho on max and mean interference
            ro = ce.compose_rand_ortho(U_list, d_out=d, seed=0, return_info=True)
            self.assertLess(etf["max_interf"], ro["max_interf"])
            self.assertLess(etf["mean_interf"], ro["mean_interf"])
            self.assertGreater(ro["kappa2"], 1.05)

            # Iso-C gives kappa2 = 1.000
            W_list = [q @ u for q, u in zip(ro["Q_list"], U_list)]
            iso = ce.compose_iso_c(W_list, return_info=True)
            self.assertAlmostEqual(iso["kappa2"], 1.0, delta=1e-10)

        # Verify exact theoretical SNR law (Thm 4c)
        self.assertTrue(math.isinf(ce.theoretical_snr_etf(1.5, 6, 1)))
        self.assertAlmostEqual(ce.theoretical_snr_etf(1.5, 6, 2), 10.0, places=12)
        self.assertAlmostEqual(ce.theoretical_snr_etf(2.0, 8, 8), 1.0, places=12)
        self.assertAlmostEqual(ce.theoretical_snr_etf(3.0, 12, 12), 0.5, places=12)


class TestGuardrails(unittest.TestCase):
    def test_full_tensor_norm_match_all_archs(self) -> None:
        torch.manual_seed(0)
        models = [
            ("mlp", SmallMLP([16, 24, 16, 1], bias=True), SmallMLP([16, 24, 16, 1], bias=True)),
            ("resmlp", SmallResMLP(16, 24, 1, n_blocks=3, bias=True, norm_affine=True),
             SmallResMLP(16, 24, 1, n_blocks=3, bias=True, norm_affine=True)),
            ("transformer",
             SmallTransformer(vocab_size=17, d_model=16, n_heads=2, n_layers=2, d_out=1, bias=True, norm_affine=True),
             SmallTransformer(vocab_size=17, d_model=16, n_heads=2, n_layers=2, d_out=1, bias=True, norm_affine=True)),
        ]
        for name, m_tgt, m_ref in models:
            target_dict = {
                k: float(torch.linalg.norm(p.detach().double()).item())
                for k, p in m_ref.named_parameters()
                if p.requires_grad
            }
            res = ce.full_tensor_norm_match(m_tgt, target_dict, inplace=True, tol=1e-6, strict=True)
            self.assertLess(res["max_rel_err"], 1e-6, f"{name}: max_rel_err={res['max_rel_err']}")
            self.assertEqual(res["n_skipped"], 0, f"{name}: skipped={res['skipped_names']}")
            if name == "transformer":
                self.assertIn("token_embed.weight", res["matched_names"])
                self.assertIn("pos_embed.weight", res["matched_names"])
            if name == "resmlp":
                self.assertIn("in_proj.weight", res["matched_names"])

    def test_exact_signed_auroc_no_flip(self) -> None:
        pos = np.array([1.0, 2.0, 3.0, 4.0])
        neg = np.array([10.0, 11.0, 12.0, 13.0])
        # Wrong direction MUST return 0.0, NEVER 1.0!
        r_bad = ce.exact_signed_auroc(pos, neg, expected_direction=+1)
        self.assertEqual(r_bad["auroc_signed"], 0.0)
        self.assertGreater(r_bad["p_one_sided"], 0.95)
        # Pre-declared negative direction returns 1.0
        r_neg = ce.exact_signed_auroc(pos, neg, expected_direction=-1)
        self.assertEqual(r_neg["auroc_signed"], 1.0)
        self.assertLess(r_neg["p_one_sided"], 0.02)

    def test_loso_interior_peak_test(self) -> None:
        rng = np.random.default_rng(0)
        # Depth index 1 clearly beats keep_all (col -1) across 12 seeds
        mat = np.column_stack([
            0.60 + 0.02 * rng.standard_normal(12),
            0.80 + 0.02 * rng.standard_normal(12),
            0.70 + 0.02 * rng.standard_normal(12),
            0.52 + 0.02 * rng.standard_normal(12),
        ])
        res = ce.loso_interior_peak_test(mat, keep_all_col=-1)
        self.assertEqual(res["k_mode"], 1)
        self.assertGreater(res["mean_diff"], 0.20)
        self.assertLess(res["p_two_sided"], 0.005)

    def test_stratified_permutation_spearman(self) -> None:
        rng = np.random.default_rng(1)
        # Simpson/stratum confounding: pure stratum offset with ZERO within-stratum signal!
        strata = np.repeat(np.arange(4), 25)
        scores = strata * 10.0 + rng.standard_normal(100)
        gains = strata * 10.0 + rng.standard_normal(100)
        res_null = ce.stratified_permutation_spearman(scores, gains, strata, n_perm=2000, seed=0)
        # Within-stratum permutation must NOT return tiny false p-value!
        self.assertGreater(res_null["p_two_sided"], 0.05)

        # Genuine within-stratum correlation -> tiny p-value
        gains_true = strata * 10.0 + 3.0 * (scores - strata * 10.0) + 0.5 * rng.standard_normal(100)
        res_pos = ce.stratified_permutation_spearman(scores, gains_true, strata, n_perm=2000, seed=0)
        self.assertGreater(res_pos["mean_within_rho"], 0.80)
        self.assertLess(res_pos["p_two_sided"], 0.002)

    def test_empirical_joint_bayes_and_json_safe(self) -> None:
        rng = np.random.default_rng(0)
        n = 4000
        b1 = rng.integers(0, 2, size=n)
        b2 = rng.integers(0, 2, size=n)
        y_ind = rng.integers(0, 2, size=n)
        jb_ind = ce.empirical_joint_bayes([b1, b2], y_ind)
        self.assertLess(jb_ind, 0.54)
        self.assertEqual(ce.empirical_joint_bayes([b1, b2], b1 ^ b2), 1.0)

        payload = ce.to_json_safe({"a": np.float64(1.5), "b": np.array([1, 2]), "c": torch.tensor(3.0)})
        s = json.dumps(payload, allow_nan=False)
        self.assertIn('"a": 1.5', s)


if __name__ == "__main__":
    unittest.main(verbosity=2)
