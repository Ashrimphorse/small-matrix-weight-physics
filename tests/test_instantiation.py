"""Unit tests for standalone ``concept_instantiation`` v0.1.0 (I <-> E).

Run with:
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B -m unittest discover -s tests -p "test_operators.py" -v
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from small_matrix_rmt import instantiation as ci
from small_matrix_rmt import SmallMLP
from small_matrix_rmt.extraction import full_tensor_norm_match


class TestConceptInstantiationOperators(unittest.TestCase):
    def test_01_zero_compat_duplication_and_subpackage_imports(self) -> None:
        self.assertNotIn("concept_extraction._compat", sys.modules)
        self.assertNotIn("concept_instantiation._ce_compat", sys.modules)
        self.assertTrue(hasattr(ci, "select_onebit_quotient"))

    def test_02_disjoint_three_way_splits(self) -> None:
        x_tr, x_few, x_va = ci.make_disjoint_splits(500, 150, 300, d_in=32, seed=42)
        self.assertEqual(x_tr.shape, (500, 32))
        self.assertEqual(x_few.shape, (150, 32))
        self.assertEqual(x_va.shape, (300, 32))
        self.assertEqual(x_tr.dtype, np.float64)

        k_tr = {x_tr[i].tobytes() for i in range(500)}
        k_few = {x_few[i].tobytes() for i in range(150)}
        k_va = {x_va[i].tobytes() for i in range(300)}
        self.assertEqual(len(k_tr), 500)
        self.assertEqual(len(k_few), 150)
        self.assertEqual(len(k_va), 300)
        self.assertEqual(len(k_tr & k_few), 0)
        self.assertEqual(len(k_tr & k_va), 0)
        self.assertEqual(len(k_few & k_va), 0)

    def test_03_helmert_simplex_exact_conditioning(self) -> None:
        for p in (5, 17, 23):
            e = ci.helmert_simplex_embedding(p)
            self.assertEqual(e.shape, (p, p - 1))
            self.assertAlmostEqual(float(np.linalg.cond(e)), 1.0, places=12)
            self.assertLess(float(np.max(np.abs(np.sum(e, axis=0)))), 1e-12)
            self.assertLess(float(np.max(np.abs(e.T @ e - np.eye(p - 1)))), 1e-12)

            e_unit = ci.helmert_simplex_embedding(p, unit_row_norm=True)
            self.assertAlmostEqual(float(np.linalg.cond(e_unit)), 1.0, places=12)
            row_norms = np.linalg.norm(e_unit, axis=1)
            self.assertLess(float(np.max(np.abs(row_norms - 1.0))), 1e-12)

    def test_04_primitive1_all_regimes_and_jb_gate(self) -> None:
        for reg in (
            "R0_Clean",
            "R1_IID_HeavyTail",
            "R2_NuisMod",
            "R2H_NuisMod_Heavy",
            "Shift_c1.5",
            "AsymBias_0.5",
            "R3_Radial",
        ):
            ds = ci.generate_primitive1_dataset(
                n_tr=1200, n_few=200, n_va=800, d_in=32, r=4, regime=reg, seed=7
            )
            self.assertLessEqual(ds["jb_bnew_given_bsrc_tr"], 0.55)
            self.assertLessEqual(ds["jb_bnew_given_bsrc_va"], 0.55)
            self.assertLess(float(np.max(np.abs(ds["U0"] @ ds["U0"].T - np.eye(4)))), 1e-12)
            self.assertLess(float(np.max(np.abs(ds["U0"] @ ds["V_nuis"].T))), 1e-12)
            self.assertLess(float(np.max(np.abs(ds["U0"] @ ds["U_wrong"].T))), 1e-12)
            self.assertIn("b_leap4", ds["splits"]["va"])
            self.assertIn("b_new", ds["splits"]["va"])

            if reg in ("R0_Clean", "R1_IID_HeavyTail", "R2_NuisMod", "R2H_NuisMod_Heavy"):
                np.testing.assert_array_equal(
                    ds["splits"]["tr"]["b_obs"], ds["splits"]["tr"]["b_src"]
                )
            elif reg == "R3_Radial":
                self.assertTrue(np.all(ds["splits"]["va"]["b_rad_pos_sign"] == 1.0))
                r2_tr = np.sum((ds["X_tr"] @ ds["U0"].T) ** 2, axis=1)
                self.assertAlmostEqual(ds["tau_med_tr"], float(np.median(r2_tr)), places=12)
            elif reg in ("Shift_c1.5", "AsymBias_0.5"):
                mismatch = float(
                    np.mean(ds["splits"]["tr"]["b_obs"] != ds["splits"]["tr"]["b_src"])
                )
                self.assertGreater(mismatch, 0.05)

    def test_05_primitive1_shortcut_starvation_split(self) -> None:
        ds = ci.generate_primitive1_dataset(
            n_tr=2000, n_few=200, n_va=1000, d_in=32, r=4,
            regime="R0_Clean", shortcut_frac=0.995, seed=11
        )
        self.assertAlmostEqual(ds["shortcut_agree_tr"], 0.995, places=3)
        self.assertLess(abs(ds["shortcut_agree_va"] - 0.5), 0.06)
        self.assertLess(float(np.max(np.abs(ds["U0"] @ ds["U_short"].T))), 1e-12)
        self.assertLess(float(np.max(np.abs(ds["V_nuis"] @ ds["U_short"].T))), 1e-12)

    def test_06_train_only_rank_norm_and_adaptive_mad(self) -> None:
        rng = np.random.default_rng(123)
        y_tr = rng.standard_normal(400)
        y_va_a = rng.standard_normal(200)
        y_va_b = y_va_a * 1000.0 + 5000.0

        z_tr_a, z_va_a = ci.rank_norm_transform(y_tr, y_va_a, mode="gaussian")
        z_tr_b, z_va_b = ci.rank_norm_transform(y_tr, y_va_b, mode="gaussian")
        np.testing.assert_array_equal(z_tr_a, z_tr_b)
        self.assertTrue(np.all(np.isfinite(z_va_a)))
        self.assertTrue(np.all(np.isfinite(z_va_b)))

        u_tr, u_va = ci.rank_norm_transform(y_tr, y_va_a, mode="uniform")
        self.assertGreaterEqual(float(np.min(u_tr)), -1.0)
        self.assertLessEqual(float(np.max(u_tr)), 1.0)
        self.assertTrue(np.all(np.isfinite(u_va)))
        u_tr_2, _ = ci.rank_norm_transform(y_tr, y_va_b, mode="uniform")
        np.testing.assert_array_equal(u_tr, u_tr_2)

        mad_expected = 1.345 * float(np.median(np.abs(y_tr - np.median(y_tr))))
        self.assertAlmostEqual(ci.adaptive_mad_delta(y_tr), mad_expected, places=12)
        self.assertAlmostEqual(ci.adaptive_mad_delta(np.ones(50)), 1e-6, places=12)

        ls_np = ci.log_sign_transform(y_tr, eps=0.1)
        ls_pt = ci.log_sign_transform(torch.tensor(y_tr, dtype=torch.float64), eps=0.1).numpy()
        np.testing.assert_allclose(ls_np, ls_pt, rtol=0.0, atol=1e-12)

        pred = y_tr + rng.normal(0.0, 0.2, size=y_tr.shape)
        pred_outlier = pred.copy()
        pred_outlier[0] += 1e4
        t_clean = ci.trimmed_mse_loss(pred, y_tr, trim_frac=0.05)
        t_out = ci.trimmed_mse_loss(pred_outlier, y_tr, trim_frac=0.05)
        self.assertLess(abs(t_out - t_clean), 0.1)
        t_pt = ci.trimmed_mse_loss(
            torch.tensor(pred, dtype=torch.float64, requires_grad=True),
            torch.tensor(y_tr, dtype=torch.float64),
            trim_frac=0.05,
        )
        t_pt.backward()
        self.assertAlmostEqual(float(t_pt.item()), float(t_clean), places=12)

        h_np = ci.huber_loss(pred, y_tr, delta=0.5)
        h_pt = float(
            ci.huber_loss(
                torch.tensor(pred, dtype=torch.float64),
                torch.tensor(y_tr, dtype=torch.float64),
                delta=0.5,
            ).item()
        )
        self.assertAlmostEqual(h_np, h_pt, places=12)

    def test_07_primitive2_zp_zero_val_leakage(self) -> None:
        split_a = ci.generate_zp_split(p=23, frac=0.45, seed=9)
        self.assertEqual(np.intersect1d(split_a["tr_idx"], split_a["va_idx"]).size, 0)
        self.assertEqual(split_a["n_tr"] + split_a["n_va"], 23 * 23)
        self.assertAlmostEqual(float(np.linalg.cond(split_a["helmert_E"])), 1.0, places=12)

        split_b = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in split_a.items()}
        split_b["y_va"] = (split_b["y_va"] + 7) % 23
        split_b["a_va"] = (split_b["a_va"] + 5) % 23
        split_b["b_va"] = (split_b["b_va"] + 11) % 23

        for mode in (
            "Continuous_SinCos_Clean",
            "Continuous_SinCos_Corrupt",
            "1Bit_Cyclic_Corrupt",
            "RandomLookup_1Bit",
            "WrongOp_Mult_1Bit",
        ):
            out_a = ci.build_zp_aux_targets(split_a, mode=mode, seed=99)
            out_b = ci.build_zp_aux_targets(split_b, mode=mode, seed=99)
            self.assertFalse(out_a["val_leaked"])
            self.assertEqual(out_a["targets"].shape, (split_a["n_tr"], 6))
            np.testing.assert_array_equal(out_a["targets"], out_b["targets"])

        clean = ci.build_zp_aux_targets(split_a, "Continuous_SinCos_Clean", seed=99)["targets"]
        b_cor = ci.build_zp_aux_targets(split_a, "1Bit_Cyclic_Corrupt", seed=99)["targets"]
        nz = np.abs(clean) > 1e-12
        np.testing.assert_array_equal(b_cor[nz], (clean[nz] > 0.0).astype(np.float64))

    def test_08_primitive3_causality_and_kalman_beats_linear_rawx(self) -> None:
        ou = ci.generate_ou_sequence_dataset(
            n_tr=1200, n_few=150, n_va=800, T=16, H=8, burn=30, d_in=32, r=2, seed=5
        )
        self.assertGreater(ou["params"]["ds_next_idx"], ou["params"]["obs_slice"][1] - 1)
        self.assertAlmostEqual(ou["r2_kalman_theory"], 0.7678, delta=0.002)

        tr = ou["splits"]["tr"]
        va = ou["splits"]["va"]
        np.testing.assert_array_equal(tr["1Bit_Axis0_Clean"], tr["1Bit_Axis0_Corrupt"])
        np.testing.assert_array_equal(va["1Bit_Axis0_Clean"], va["1Bit_Axis0_Corrupt"])
        self.assertEqual(tr["1Bit_BothAxes"].shape, (1200, 2))
        self.assertEqual(tr["WrongAxis1_1Bit"].shape, (1200,))
        self.assertEqual(tr["Nuisance_1Bit"].shape, (1200,))
        self.assertEqual(tr["asym_target"].shape, (1200, 2))
        self.assertEqual(tr["conv_target"].shape, (1200, 2))

        y_va = va["vT_true"][:, 0]
        v_kf_va = va["vT_kalman"][:, 0]
        r2_kalman = 1.0 - float(np.mean((y_va - v_kf_va) ** 2) / np.var(y_va))

        few = ou["splits"]["few"]
        x_few_flat = few["X"].reshape(few["X"].shape[0], -1)
        x_tr_flat = tr["X"].reshape(tr["X"].shape[0], -1)
        x_va_flat = va["X"].reshape(va["X"].shape[0], -1)
        lam = 50.0
        w_ridge_few = np.linalg.solve(
            x_few_flat.T @ x_few_flat + lam * np.eye(x_few_flat.shape[1]),
            x_few_flat.T @ few["vT_true"][:, 0],
        )
        r2_lin_few = 1.0 - float(np.mean((y_va - x_va_flat @ w_ridge_few) ** 2) / np.var(y_va))

        w_ridge_tr = np.linalg.solve(
            x_tr_flat.T @ x_tr_flat + lam * np.eye(x_tr_flat.shape[1]),
            x_tr_flat.T @ tr["vT_true"][:, 0],
        )
        r2_lin_tr = 1.0 - float(np.mean((y_va - x_va_flat @ w_ridge_tr) ** 2) / np.var(y_va))
        self.assertGreater(r2_kalman, 0.70)
        self.assertGreater(r2_kalman, r2_lin_few + 0.18)
        self.assertGreater(r2_kalman, r2_lin_tr + 0.05)

        kf_obs = ci.exact_kalman_filter_ou(va["ds_obs"], rho_v=0.94, sigma_v=0.28, sigma_s=0.45)
        np.testing.assert_allclose(kf_obs["v_hat"], va["vT_kalman"], atol=1e-12)

    def test_09_etf_vs_zeropad_vs_svd_naive_avg_raw(self) -> None:
        u0 = ci.sample_orthonormal_basis(4, 32, seed=1)
        etf = ci.build_geometry_core(u0, "ETF", d_hid=32, seed=2)
        zp = ci.build_geometry_core(u0, "ZeroPad_RankR", d_hid=32, seed=2)
        svd_raw = ci.build_geometry_core(u0, "SVD_NaiveAvg_Raw", d_hid=32, seed=2)

        self.assertEqual(etf["n_nonzero_rows"], 32)
        self.assertEqual(zp["n_nonzero_rows"], 4)
        self.assertEqual(svd_raw["n_nonzero_rows"], 32)

        m_etf = ci.compute_cone_metrics(etf["W_core"], u0, n_z=4096, seed=0)
        m_zp = ci.compute_cone_metrics(zp["W_core"], u0, n_z=4096, seed=0)
        m_svd = ci.compute_cone_metrics(svd_raw["W_core"], u0, n_z=4096, seed=0)

        self.assertAlmostEqual(m_etf["kappa2_sub"], 1.0, delta=1e-4)
        self.assertEqual(m_etf["mu_dead"], 0.0)
        self.assertAlmostEqual(m_etf["cone_aperture"], 1.0 / (2.0 * 4), delta=1e-4)
        self.assertAlmostEqual(m_etf["delta_cone"], 0.0, delta=1e-4)

        self.assertAlmostEqual(m_zp["kappa2_sub"], 1.0, delta=1e-4)
        self.assertAlmostEqual(m_zp["mu_dead"], 1.0 - 2.0 ** (-4), delta=0.02)
        self.assertAlmostEqual(m_zp["cone_aperture"], 0.0, delta=1e-6)

        self.assertGreater(m_svd["cone_aperture"], 0.01)

        with self.assertRaises(ValueError):
            ci.build_geometry_core(u0, "RawSVD", d_hid=32, seed=2)

    def test_10_heavy_tail_half_cone_mild_skew_proj(self) -> None:
        u0 = ci.sample_orthonormal_basis(4, 32, seed=3)
        ht = ci.build_geometry_core(u0, "HeavyTail", d_hid=32, seed=4, skew_ratio=6.0)
        hc = ci.build_geometry_core(u0, "HalfCone", d_hid=32, seed=4)
        ms = ci.build_geometry_core(u0, "MildSkew", d_hid=32, seed=4, mild_skew_ratio=2.0)
        pi = ci.build_geometry_core(u0, "Proj_Iso", d_hid=32, seed=4)
        pa = ci.build_geometry_core(u0, "Proj_Aniso", d_hid=32, seed=4, aniso_ratio=4.0)

        m_ht = ci.compute_cone_metrics(ht["W_core"], u0, n_z=4096, seed=0)
        m_hc = ci.compute_cone_metrics(hc["W_core"], u0, n_z=4096, seed=0)
        m_ms = ci.compute_cone_metrics(ms["W_core"], u0, n_z=4096, seed=0)
        m_pi = ci.compute_cone_metrics(pi["W_core"], u0, n_z=4096, seed=0)
        m_pa = ci.compute_cone_metrics(pa["W_core"], u0, n_z=4096, seed=0)

        self.assertEqual(m_ht["mu_dead"], 0.0)
        self.assertGreater(m_ht["kappa2_sub"], 2.0)
        self.assertGreater(m_ms["kappa2_sub"], 1.1)
        self.assertLess(m_ms["kappa2_sub"], m_ht["kappa2_sub"])
        self.assertAlmostEqual(m_hc["cone_aperture"], 0.0, delta=1e-6)
        self.assertGreater(m_hc["mu_dead"], 0.05)
        self.assertLess(m_pi["kappa2_sub"], m_pa["kappa2_sub"])

    def test_11_exact_delta_cone_zero_boundary(self) -> None:
        for r in (2, 4, 6):
            u0 = ci.sample_orthonormal_basis(r, 32, seed=r)
            m_zero = ci.compute_cone_metrics(np.zeros((32, 32)), u0, n_z=512, seed=0)
            expected = 2.0 - 1.0 / float(r)
            self.assertTrue(m_zero["is_zero_boundary"])
            self.assertAlmostEqual(m_zero["delta_cone"], expected, places=12)
            self.assertNotAlmostEqual(m_zero["delta_cone"], 4.0)

            u_perp = ci.sample_orthonormal_basis(r, 32, seed=r + 50, exclude_basis=u0)
            w_perp = np.vstack([u_perp, np.zeros((32 - r, 32))])
            m_perp = ci.compute_cone_metrics(w_perp, u0, n_z=512, seed=0)
            self.assertTrue(m_perp["is_zero_boundary"])
            self.assertAlmostEqual(m_perp["delta_cone"], expected, places=12)

    def test_12_full_tensor_norm_match_all_geometry_cores(self) -> None:
        torch.manual_seed(0)
        ref_model = SmallMLP(dims=[32, 32, 32, 1], activation="relu", bias=False)
        u0 = ci.sample_orthonormal_basis(4, 32, seed=8)
        for mode in ci.GEOMETRY_MODES:
            res = ci.build_geometry_core(
                u0, mode=mode, d_hid=32, ref_model=ref_model, seed=10, tol=1e-6
            )
            self.assertIsNotNone(res["model"])
            self.assertIsNotNone(res["norm_match"])
            self.assertLess(res["norm_match"]["max_rel_err"], 1e-6)
            check = full_tensor_norm_match(
                res["model"], ref_model, inplace=False, tol=1e-6, strict=True
            )
            self.assertLess(check["max_rel_err"], 1e-6)

    def test_13_delta_sub_and_round_trip_defect_formula(self) -> None:
        u0 = ci.sample_orthonormal_basis(4, 32, seed=21)
        u_orth = ci.sample_orthonormal_basis(4, 32, seed=22, exclude_basis=u0)

        w_etf = ci.build_geometry_core(u0, "ETF", d_hid=32, seed=0)["W_core"]
        w_orth = ci.build_geometry_core(u_orth, "ETF", d_hid=32, seed=0)["W_core"]
        w_zero = np.zeros((32, 32), dtype=np.float64)

        d_exact = ci.compute_round_trip_defect(w_etf, u0, fr_core=0.95, fr_oracle=0.95)
        self.assertAlmostEqual(d_exact["ov_u0"], 1.0, places=10)
        self.assertAlmostEqual(d_exact["delta_sub"], 0.0, places=10)
        self.assertAlmostEqual(d_exact["delta_cone"], 0.0, delta=1e-4)
        self.assertAlmostEqual(d_exact["delta_func"], 0.0, places=12)
        self.assertAlmostEqual(d_exact["composite_c025"], 0.0, delta=1e-4)

        d_orth = ci.compute_round_trip_defect(w_orth, u0, fr_core=0.50, fr_oracle=0.95)
        self.assertAlmostEqual(d_orth["ov_u0"], 0.0, places=10)
        self.assertAlmostEqual(d_orth["delta_sub"], math.sqrt(2.0), places=10)
        self.assertAlmostEqual(d_orth["delta_func"], 0.45, places=12)
        self.assertAlmostEqual(d_orth["delta_cone"], 0.0, delta=1e-4)
        self.assertAlmostEqual(d_orth["composite_c025"], math.sqrt(2.0), delta=1e-4)

        d_zero = ci.compute_round_trip_defect(w_zero, u0, fr_core=0.50, fr_oracle=0.95)
        self.assertAlmostEqual(d_zero["delta_sub"], math.sqrt(2.0), places=12)
        self.assertAlmostEqual(d_zero["delta_cone"], 1.75, places=12)
        self.assertAlmostEqual(d_zero["composite_c025"], math.sqrt(2.0) + 0.25 * 1.75, places=12)

        d_neg = ci.compute_round_trip_defect(w_etf, u0, fr_core=0.96, fr_oracle=0.95)
        self.assertEqual(d_neg["delta_func"], 0.0)
        self.assertAlmostEqual(d_neg["delta_func_raw"], -0.01, places=12)

        w_rank1 = np.zeros((32, 32), dtype=np.float64)
        w_rank1[0, :] = u0[0, :]
        self.assertAlmostEqual(ci.subspace_overlap_u0(w_rank1, u0), 0.25, places=12)

    def test_14_two_sided_wilcoxon_and_mann_whitney(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        b = a - 1.5
        w_res = ci.paired_wilcoxon_two_sided(a, b)
        self.assertAlmostEqual(w_res["mean_diff"], 1.5, places=12)
        self.assertAlmostEqual(w_res["median_diff"], 1.5, places=12)
        self.assertEqual(w_res["n"], 10)
        self.assertLess(w_res["p_two_sided"], 0.005)
        w_rev = ci.paired_wilcoxon_two_sided(b, a)
        self.assertAlmostEqual(w_res["p_two_sided"], w_rev["p_two_sided"], places=12)

        w_eq = ci.paired_wilcoxon_two_sided(a, a)
        self.assertEqual(w_eq["p_two_sided"], 1.0)

        mw_res = ci.mann_whitney_two_sided(a + 20.0, a)
        self.assertLess(mw_res["p_two_sided"], 0.001)
        mw_rev = ci.mann_whitney_two_sided(a, a + 20.0)
        self.assertAlmostEqual(mw_res["p_two_sided"], mw_rev["p_two_sided"], places=12)

    def test_15_seed_stratified_perm_spearman_and_degeneracy_guard(self) -> None:
        x_vals, y_vals, s_ids = [], [], []
        rng = np.random.default_rng(77)
        for s in range(5):
            for lvl in range(5):
                x_vals.append(float(lvl))
                y_vals.append(float(lvl) * 0.2 + float(s) * 2.0 + float(rng.normal(0.0, 0.01)))
                s_ids.append(s)
        res = ci.seed_stratified_perm_spearman(x_vals, y_vals, s_ids, n_perm=2000, seed=0)
        self.assertFalse(res["degenerate"])
        self.assertGreater(res["mean_within_rho"], 0.99)
        self.assertLess(res["p_two_sided_within"], 0.005)
        self.assertEqual(res["n_valid_within_strata"], 5)

        deg_ids = [(s, lvl) for s in range(5) for lvl in range(5)]
        with self.assertRaises(ValueError):
            ci.seed_stratified_perm_spearman(x_vals, y_vals, deg_ids, n_perm=200, seed=0)

    def test_16_assert_finite_json_and_sha256_file(self) -> None:
        payload = {
            "scalar": np.float64(1.25),
            "int": np.int64(7),
            "arr": np.array([1.0, 2.0, 3.0]),
            "flag": np.bool_(True),
            "path": Path("example/file.json"),
        }
        safe = ci.assert_finite_json(payload)
        encoded = json.dumps(safe, allow_nan=False)
        self.assertIsInstance(encoded, str)

        for bad in (float("nan"), float("inf"), float("-inf"), {"nested": [np.nan]}):
            with self.assertRaises(ValueError):
                ci.assert_finite_json(bad)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "digest_test.bin"
            fp.write_bytes(b"concept-instantiation-theory")
            h1 = ci.sha256_file(fp)
            self.assertEqual(len(h1), 64)
            self.assertEqual(h1, ci.sha256_file(fp))
            self.assertEqual(h1, hashlib.sha256(b"concept-instantiation-theory").hexdigest())

    def test_17_disjoint_splits_n_few_zero(self) -> None:
        x_tr, x_few, x_va = ci.make_disjoint_splits(64, 0, 32, 16, seed=0)
        self.assertEqual(x_tr.shape, (64, 16))
        self.assertEqual(x_few.shape, (0, 16))
        self.assertEqual(x_va.shape, (32, 16))
        self.assertEqual(x_few.dtype, np.float64)
        k_tr = {x_tr[i].tobytes() for i in range(64)}
        k_va = {x_va[i].tobytes() for i in range(32)}
        self.assertEqual(len(k_tr), 64)
        self.assertEqual(len(k_va), 32)
        self.assertEqual(len(k_tr & k_va), 0)

    def test_18_round_trip_defect_zero_row_u_hat_exact_bounds(self) -> None:
        d_in = 32
        for r in (2, 4, 6):
            u0 = ci.sample_orthonormal_basis(r, d_in, seed=30 + r)
            w_etf = ci.build_geometry_core(u0, "ETF", d_hid=32, seed=0)["W_core"]
            w_zero = np.zeros((32, d_in), dtype=np.float64)
            u_empty = np.zeros((0, d_in), dtype=np.float64)

            expected_sub = math.sqrt(2.0)
            expected_cone = 2.0 - 1.0 / float(r)
            expected_comp = expected_sub + 0.25 * expected_cone

            # Case 1: 0-row U_hat with nonzero W_core
            res_empty_nz = ci.compute_round_trip_defect(
                w_etf, u0, fr_core=0.50, fr_oracle=0.95, U_hat=u_empty
            )
            self.assertEqual(res_empty_nz["delta_sub"], expected_sub)
            self.assertEqual(res_empty_nz["delta_cone"], expected_cone)
            self.assertEqual(res_empty_nz["composite_c025"], expected_comp)
            self.assertTrue(res_empty_nz["is_zero_boundary"])

            # Case 2: 0-row U_hat with zero W_core
            res_empty_z = ci.compute_round_trip_defect(
                w_zero, u0, fr_core=0.50, fr_oracle=0.95, U_hat=u_empty
            )
            self.assertEqual(res_empty_z["delta_sub"], expected_sub)
            self.assertEqual(res_empty_z["delta_cone"], expected_cone)
            self.assertEqual(res_empty_z["composite_c025"], expected_comp)
            self.assertTrue(res_empty_z["is_zero_boundary"])

            # Case 3: zero W_core with non-empty U_hat
            res_zero_w = ci.compute_round_trip_defect(
                w_zero, u0, fr_core=0.50, fr_oracle=0.95, U_hat=u0
            )
            self.assertEqual(res_zero_w["delta_sub"], expected_sub)
            self.assertEqual(res_zero_w["delta_cone"], expected_cone)
            self.assertEqual(res_zero_w["composite_c025"], expected_comp)
            self.assertTrue(res_zero_w["is_zero_boundary"])

            # Case 4: non-empty all-zero U_hat with nonzero W_core
            u_all_zero = np.zeros((r, d_in), dtype=np.float64)
            res_all_zero_u = ci.compute_round_trip_defect(
                w_etf, u0, fr_core=0.50, fr_oracle=0.95, U_hat=u_all_zero
            )
            self.assertEqual(res_all_zero_u["delta_sub"], expected_sub)
            self.assertEqual(res_all_zero_u["delta_cone"], expected_cone)
            self.assertEqual(res_all_zero_u["composite_c025"], expected_comp)
            self.assertTrue(res_all_zero_u["is_zero_boundary"])


if __name__ == "__main__":
    unittest.main()
