"""Unified v1.0.0 tests for Direction A, Direction B, ConceptProgram, VJP & CLI."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import concept_extraction as ce_shim
import concept_instantiation as ci_shim
import small_matrix_rmt as smr
from small_matrix_rmt import (
    ConceptCore,
    ConceptProgram,
    MultiModelOutlineScratchpad,
    OutlineScratchpadModel,
    ResidualScratchpad,
    SmallMLP,
    SmallTransformer,
    angular_sector_1bit_target,
    apply_lora_gl_gauge,
    attach_lora_to_model,
    compile_multimodel_outline_scratchpad,
    compile_outline_scratchpad,
    compile_program,
    compose_lora_tsv_polar,
    compute_m4_module,
    cyclic_parity_1bit_target,
    diagnostics,
    extraction,
    fast_vjp_m4_bending,
    instantiation,
    median_sign_1bit_target,
    pairwise_rank_1bit_loss,
    pairwise_rank_1bit_targets,
    procrustes_align_frame,
    programming,
    sample_orthonormal_basis,
    select_onebit_quotient,
    verify_round_trip,
)


def _haar_ortho(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * s[None, :]


class TestDirectionASymmetryCenterMatching(unittest.TestCase):
    def test_select_onebit_quotient_all_geometries_and_aliases(self) -> None:
        cases = {
            "multiplicative": ("sign_zero", True),
            "R2H_NuisMod_Heavy": ("sign_zero", True),
            "R2H_Skew": ("sign_zero", True),
            "additive_shift_mult": ("median_sign", True),
            "Shift_c1.5": ("median_sign", True),
            "AsymBias_0.5": ("median_sign", True),
            "skew_shift": ("median_sign", True),
            "additive_shift": ("pairwise_rank", True),
            "AddShift_Mono": ("pairwise_rank", True),
            "planar_phase": ("angular_sector_1bit", True),
            "PhaseRot_SO2": ("angular_sector_1bit", True),
            "cyclic_phase": ("cyclic_parity_1bit", True),
            "Cyclic_Zp": ("cyclic_parity_1bit", True),
            "Cyclic_Wrap2pi": ("cyclic_parity_1bit", True),
            "radial": ("radial_threshold_1bit", False),
            "R3_Radial": ("radial_threshold_1bit", False),
        }
        for geom, (exp_q, exp_feas) in cases.items():
            spec = select_onebit_quotient(geom)
            self.assertEqual(spec["quotient"], exp_q, msg=geom)
            self.assertEqual(spec["feasible"], exp_feas, msg=geom)
            json.dumps(spec, allow_nan=False)

        with self.assertRaises(ValueError):
            select_onebit_quotient("nonexistent_geometry")

    def test_pairwise_rank_1bit_exact_affine_invariance_and_grad(self) -> None:
        rng = np.random.default_rng(101)
        y = rng.standard_normal(64)
        pred = y * 0.8 + 0.3 * rng.standard_normal(64)

        i0, j0, b0 = pairwise_rank_1bit_targets(y, n_pairs=256, seed=7)
        i1, j1, b1 = pairwise_rank_1bit_targets(17.5 * y - 42.0, n_pairs=256, seed=7)
        np.testing.assert_array_equal(i0, i1)
        np.testing.assert_array_equal(j0, j1)
        np.testing.assert_array_equal(b0, b1)

        l_np0 = pairwise_rank_1bit_loss(pred, y, n_pairs=256, seed=7)
        l_np1 = pairwise_rank_1bit_loss(pred + 99.0, 12.3 * y - 7.5, n_pairs=256, seed=7)
        self.assertAlmostEqual(float(l_np0), float(l_np1), places=12)

        p_t = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
        t_t = torch.tensor(y, dtype=torch.float64)
        l_t = pairwise_rank_1bit_loss(p_t, t_t, n_pairs=256, seed=7)
        l_t.backward()
        self.assertAlmostEqual(float(l_t.item()), float(l_np0), places=12)
        self.assertIsNotNone(p_t.grad)
        self.assertTrue(torch.all(torch.isfinite(p_t.grad)))
        self.assertGreater(float(p_t.grad.abs().sum().item()), 0.0)

        # Ties handled safely (all-tie returns 0.0)
        self.assertEqual(pairwise_rank_1bit_loss(pred, np.ones_like(y), seed=0), 0.0)

    def test_angular_sector_and_cyclic_parity_targets(self) -> None:
        rng = np.random.default_rng(202)
        pts = rng.standard_normal((128, 2))
        scales = np.exp(rng.uniform(-3.0, 3.0, size=(128, 1)))

        b_np = angular_sector_1bit_target(pts, n_sectors=4, mode="parity")
        b_scaled = angular_sector_1bit_target(pts * scales, n_sectors=4, mode="parity")
        np.testing.assert_array_equal(b_np, b_scaled)

        b_t = angular_sector_1bit_target(
            torch.tensor(pts[:, 0], dtype=torch.float64),
            torch.tensor(pts[:, 1], dtype=torch.float64),
            n_sectors=4,
            mode="parity",
        )
        np.testing.assert_array_equal(b_t.numpy(), b_np)

        # Exact origin maps to 0.0 cleanly
        orig = angular_sector_1bit_target(np.array([[0.0, 0.0]]), n_sectors=4)
        self.assertEqual(float(orig[0]), 0.0)

        # Cyclic parity wrap-around invariance mod p
        y_int = np.arange(0, 17, dtype=np.int64)
        for mode in ("sin_sign", "cos_sign", "parity"):
            c0 = cyclic_parity_1bit_target(y_int, modulus=17, harmonic=2, mode=mode)
            c1 = cyclic_parity_1bit_target(y_int + 17 * 5, modulus=17, harmonic=2, mode=mode)
            np.testing.assert_array_equal(c0, c1)
            ct = cyclic_parity_1bit_target(torch.tensor(y_int), modulus=17, harmonic=2, mode=mode)
            np.testing.assert_array_equal(ct.numpy(), c0)


class TestDirectionBOutlineScratchpadAndProgram(unittest.TestCase):
    def test_outline_scratchpad_exact_reconstruction_and_alignment_ablation(self) -> None:
        torch.manual_seed(42)
        d_in, d_hid, r = 32, 48, 8
        teacher = SmallMLP((d_in, d_hid, d_hid, 4), activation="relu", bias=True).double()
        u0 = sample_orthonormal_basis(r, d_in, seed=11)

        # 1. Exact lossless decomposition with full residual rank
        os_aligned = compile_outline_scratchpad(
            teacher, U_hat=u0, depth_k=2, residual_rank=None, aligned=True, seed=3
        )
        self.assertIsInstance(os_aligned, OutlineScratchpadModel)
        x = torch.randn(128, d_in, dtype=torch.float64)
        with torch.no_grad():
            y_t = teacher(x)
            y_a = os_aligned(x)
        err_aligned = float((y_a - y_t).abs().max().item())
        self.assertLess(err_aligned, 1e-11, f"Exact reconstruction failed: {err_aligned}")

        # 2. Verify canonical Layer-1 ETF core conditioning (kappa2 = 1.0, mu_dead = 0.0)
        cone = instantiation.compute_cone_metrics(
            os_aligned.W_core.detach().numpy(), u0, n_z=2048, seed=0
        )
        self.assertAlmostEqual(cone["kappa2_sub"], 1.0, delta=1e-6)
        self.assertEqual(cone["mu_dead"], 0.0)

        # 3. Coordinate-alignment invariance under arbitrary O(r) ETF frame rotation
        rng = np.random.default_rng(77)
        q_rot = _haar_ortho(r, rng)
        os_rot = copy.deepcopy(os_aligned)
        os_rot.apply_frame_rotation(q_rot, update_alignment=True)
        with torch.no_grad():
            y_rot = os_rot(x)
        err_rot_aligned = float((y_rot - y_a).abs().max().item())
        self.assertLess(err_rot_aligned, 1e-11, f"Alignment invariance failed: {err_rot_aligned}")

        # 4. Unaligned rotation ablation breaks reconstruction while preserving norm & spectrum!
        os_unaligned = compile_outline_scratchpad(
            teacher, U_hat=u0, depth_k=2, residual_rank=None, aligned=False, seed=3, misalign_seed=555
        )
        with torch.no_grad():
            y_u = os_unaligned(x)
        err_unaligned = float((y_u - y_t).abs().mean().item())
        self.assertGreater(err_unaligned, 1e-2, f"Unaligned ablation did not degrade: {err_unaligned}")
        # Verify identical scratchpad parameter count, norms, and singular spectra!
        sp_a = os_aligned.get_scratchpad()
        sp_u = os_unaligned.get_scratchpad()
        self.assertIsInstance(sp_a, ResidualScratchpad)
        self.assertEqual(sp_a.total_params(), sp_u.total_params())
        for ba, bu in zip(sp_a.bypasses, sp_u.bypasses):
            sa = np.linalg.svd(ba.effective_residual_weight(), compute_uv=False)
            su = np.linalg.svd(bu.effective_residual_weight(), compute_uv=False)
            np.testing.assert_allclose(sa, su, rtol=1e-10, atol=1e-10)

        # 5. Downstream reset leaves ETF outline core AND scratchpad buffers untouched!
        w_core_before = os_aligned.W_core.detach().clone()
        res_u_before = os_aligned.res_u_0.detach().clone()
        os_aligned.reset_downstream(seed=909, match_kaiming_norm=True)
        self.assertTrue(torch.equal(os_aligned.W_core, w_core_before))
        self.assertTrue(torch.equal(os_aligned.res_u_0, res_u_before))

        # 6. Verify compact residual rank budget produces compression_ratio < 1.0
        os_cmp = compile_outline_scratchpad(
            teacher, U_hat=u0, depth_k=2, residual_rank=6, aligned=True, seed=3
        )
        sp_cmp = os_cmp.get_scratchpad()
        self.assertLess(sp_cmp.compression_ratio(), 0.5)
        json.dumps(sp_cmp.to_dict(), allow_nan=False)

    def test_compile_program_and_verify_round_trip_all_modes(self) -> None:
        torch.manual_seed(7)
        d_in, d_hid, r = 24, 32, 4
        u0 = sample_orthonormal_basis(r, d_in, seed=19)
        m1 = SmallMLP((d_in, d_hid, d_hid, 2), activation="relu", bias=True).double()
        m2 = SmallMLP((d_in, d_hid, d_hid, 2), activation="relu", bias=True).double()
        # Plant shared Layer-1 concept subspace U0 in both models
        rng = np.random.default_rng(19)
        with torch.no_grad():
            for m in (m1, m2):
                a_m = rng.standard_normal((d_hid, r))
                m.linears[0].weight.copy_(torch.tensor(a_m @ u0, dtype=torch.float64))

        x_eval = rng.standard_normal((64, d_in))
        for mode in ("etf", "proj", "outline_scratchpad"):
            prog = compile_program(
                [m1, m2],
                compile_mode=mode,
                noise_geometry="Shift_c1.5",
                r_concept=r,
                depth_k=(2 if mode == "outline_scratchpad" else 1),
                diagnose=True,
                localize=False,
                n_probes=128,
                n_null=8,
                n_z=512,
                seed=0,
                U0_true=u0,
                X_eval=x_eval,
            )
            self.assertIsInstance(prog, ConceptProgram)
            self.assertIsInstance(prog.core, ConceptCore)
            self.assertEqual(prog.onebit_spec["quotient"], "median_sign")
            self.assertIsNotNone(prog.round_trip)
            self.assertLess(prog.round_trip["delta_sub"], 1e-6)
            if mode == "outline_scratchpad":
                self.assertLess(prog.round_trip["rel_l2_error"], 1e-10)
                self.assertAlmostEqual(prog.round_trip["delta_func"], 0.0, places=10)
                self.assertIsNotNone(prog.scratchpad)
            summary = prog.to_dict()
            json.dumps(summary, allow_nan=False)

        # Direct-sum & ETF composition modes via compile_program
        u_a = sample_orthonormal_basis(4, d_in, seed=31)
        u_b = sample_orthonormal_basis(4, d_in, seed=32, exclude_basis=u_a)
        p_ds = compile_program(
            [], compile_mode="direct_sum", U_list=[u_a, u_b], d_out=32, diagnose=False, localize=False, n_z=512
        )
        self.assertEqual(p_ds.core.geometry, "DirectSum_2r")
        self.assertEqual(p_ds.core.W_core.shape, (32, d_in))

        p_etfc = compile_program(
            [], compile_mode="etf_comp", U_list=[u_a, u_b], d_out=6, diagnose=False, localize=False, n_z=512
        )
        self.assertEqual(p_etfc.core.geometry, "ETF_Comp")

        # Direct verify_round_trip call on ConceptCore
        rt = verify_round_trip(p_ds.core, np.vstack([u_a, u_b]), fr_core=0.95, fr_oracle=0.95, n_z=512)
        self.assertLess(rt["delta_sub"], 1e-10)


class TestVJPUpgradeAndBackwardCompatibility(unittest.TestCase):
    def test_vjp_multi_output_under_5pct_both_fnl_and_dwh(self) -> None:
        torch.manual_seed(20263)
        mlp65 = SmallMLP((32, 32, 32, 65), activation="gelu").double()
        e_f, e_d, e_r = [], [], []
        for s in range(6):
            m_ex = compute_m4_module(mlp65, 32, n_probes=512, seed=s, device="cpu", dtype="float64")
            # Default n_vjp_dirs=None auto-selects 32 for d_out > 16 with pca_stiefel splitting
            m_fv = fast_vjp_m4_bending(mlp65, 32, n_probes=512, seed=s, device="cpu", dtype="float64")
            self.assertEqual(m_fv["n_vjp_dirs"], 32)
            self.assertFalse(m_fv["output_exact"])
            self.assertEqual(m_fv["output_variance_reduction"], "pca_stiefel")
            e_f.append(abs(m_fv["F_NL"] - m_ex["F_NL"]) / max(m_ex["F_NL"], 1e-6))
            e_d.append(abs(m_fv["dirichlet_wh"] - m_ex["dirichlet_wh"]) / max(m_ex["dirichlet_wh"], 1e-6))
            e_r.append(abs(m_fv["r_bend"] - m_ex["r_bend"]) / max(m_ex["r_bend"], 1e-6))
        self.assertLess(float(np.mean(e_f)), 0.05)
        self.assertLess(float(np.mean(e_d)), 0.05)
        self.assertLess(float(np.mean(e_r)), 0.05)

        # Also verify explicit n_vjp_dirs=16 on ReLU SmallMLP((32,32,32,65)) achieves <5% mean rel error
        torch.manual_seed(20264)
        mlp_relu = SmallMLP((32, 32, 32, 65), activation="relu").double()
        ef_r, ed_r = [], []
        for s in range(6):
            m_ex = compute_m4_module(mlp_relu, 32, n_probes=512, seed=s, device="cpu", dtype="float64")
            m_fv = fast_vjp_m4_bending(mlp_relu, 32, n_probes=512, n_vjp_dirs=16, seed=s, device="cpu", dtype="float64")
            ef_r.append(abs(m_fv["F_NL"] - m_ex["F_NL"]) / max(m_ex["F_NL"], 1e-6))
            ed_r.append(abs(m_fv["dirichlet_wh"] - m_ex["dirichlet_wh"]) / max(m_ex["dirichlet_wh"], 1e-6))
        self.assertLess(float(np.mean(ef_r)), 0.05)
        self.assertLess(float(np.mean(ed_r)), 0.05)

    def test_v1_subpackages_and_backcompat_shims(self) -> None:
        self.assertEqual(smr.__version__, "1.1.0")
        self.assertEqual(ce_shim.__version__, "1.1.0")
        self.assertEqual(ci_shim.__version__, "1.1.0")
        # Zero _compat / _ce_compat duplication
        self.assertNotIn("concept_extraction._compat", sys.modules)
        self.assertNotIn("concept_instantiation._ce_compat", sys.modules)
        # Identity re-exports (no copied implementations!)
        self.assertIs(ce_shim.grassmann_proj_mean, extraction.grassmann_proj_mean)
        self.assertIs(ce_shim.ProjectedTrunkMLP, extraction.ProjectedTrunkMLP)
        self.assertIs(ci_shim.compute_round_trip_defect, instantiation.compute_round_trip_defect)
        self.assertIs(ci_shim.select_onebit_quotient, instantiation.select_onebit_quotient)
        self.assertIs(diagnostics.diagnose_model, smr.diagnose_model)
        self.assertIs(programming.OutlineScratchpadModel, smr.OutlineScratchpadModel)
        # Submodule operators attribute works on both shims
        self.assertIs(ce_shim.operators, extraction.operators)
        self.assertIs(ci_shim.operators, instantiation.operators)

    def test_cli_extract_compose_program_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ck_a = os.path.join(tmp, "a.pt")
            ck_b = os.path.join(tmp, "b.pt")
            ck_c = os.path.join(tmp, "c.pt")
            out_ext = os.path.join(tmp, "ext.pt")
            out_cmp = os.path.join(tmp, "cmp.pt")
            out_prg = os.path.join(tmp, "prg.pt")
            cfg = {"dims": [16, 24, 24, 2], "activation": "relu"}
            for p, s in ((ck_a, 1), (ck_b, 2), (ck_c, 3)):
                torch.manual_seed(s)
                m = SmallMLP(**cfg)
                torch.save({"arch": "mlp", "config": cfg, "state_dict": m.state_dict()}, p)

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            base = [sys.executable, "-B", "-m", "small_matrix_rmt.cli"]

            r_ext = subprocess.run(
                base + ["extract", "--ckpts", ck_a, ck_b, ck_c, "--r-out", "4", "--n-null", "8", "--device", "cpu", "--out", out_ext, "--json"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_ext.returncode, 0, msg=r_ext.stderr)
            j_ext = json.loads(r_ext.stdout)
            self.assertEqual(j_ext["method"], "grassmann_proj_mean")
            self.assertEqual(j_ext["r_used"], 4)
            self.assertTrue(os.path.isfile(out_ext))

            r_cmp = subprocess.run(
                base + ["compose", "--ckpts", ck_a, ck_b, "--mode", "etf", "--r", "4", "--d-out", "24", "--n-iters", "40", "--device", "cpu", "--out", out_cmp, "--json"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_cmp.returncode, 0, msg=r_cmp.stderr)
            j_cmp = json.loads(r_cmp.stdout)
            self.assertEqual(j_cmp["mode"], "etf")
            self.assertEqual(j_cmp["w_comp_shape"], [24, 16])
            self.assertTrue(os.path.isfile(out_cmp))

            r_prg = subprocess.run(
                base + ["program", "--ckpts", ck_a, ck_b, "--mode", "outline_scratchpad", "--noise-geometry", "Shift_c1.5", "--r-concept", "4", "--depth-k", "2", "--residual-rank", "4", "--no-diagnose", "--no-localize", "--device", "cpu", "--n-z", "256", "--out", out_prg, "--json"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_prg.returncode, 0, msg=r_prg.stderr)
            j_prg = json.loads(r_prg.stdout)
            self.assertEqual(j_prg["compile_mode"], "outline_scratchpad")
            self.assertEqual(j_prg["onebit_spec"]["quotient"], "median_sign")
            self.assertIsNotNone(j_prg["scratchpad"])
            self.assertTrue(os.path.isfile(out_prg))

            r_inst = subprocess.run(
                base + ["instantiate", "--noise-geometry", "Shift_c1.5", "--d-in", "16", "--r", "4", "--d-hid", "16", "--mode", "ETF", "--n-z", "256", "--json"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_inst.returncode, 0, msg=r_inst.stderr)
            j_inst = json.loads(r_inst.stdout)
            self.assertEqual(j_inst["onebit_spec"]["quotient"], "median_sign")
            self.assertAlmostEqual(j_inst["core"]["kappa2_sub"], 1.0, delta=1e-4)
            self.assertEqual(j_inst["core"]["mu_dead"], 0.0)


class TestV100SpecSyncAdditions(unittest.TestCase):
    def test_median_sign_zero_leakage_and_chirality_so2_invariance(self) -> None:
        rng = np.random.default_rng(303)
        y_tr = rng.standard_normal(400) + 1.5
        y_va = rng.standard_normal(200) + 1.5
        b_tr_a, b_va_a = median_sign_1bit_target(y_tr, y_va)
        b_tr_b, b_va_b = median_sign_1bit_target(y_tr, y_va * 1000.0 + 5000.0)
        np.testing.assert_array_equal(b_tr_a, b_tr_b)
        self.assertTrue(np.all(np.isin(b_va_a, [0.0, 1.0])))
        self.assertTrue(np.all(np.isin(b_va_b, [0.0, 1.0])))

        # Exact SO(2) x R_{>0}^2 invariance of chirality mode
        ya = rng.standard_normal((128, 2))
        yb = rng.standard_normal((128, 2))
        angles = rng.uniform(-math.pi, math.pi, size=128)
        ra = np.exp(rng.uniform(-2.0, 2.0, size=(128, 1)))
        rb = np.exp(rng.uniform(-2.0, 2.0, size=(128, 1)))
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        ya_rot = ra * np.stack([cos_a * ya[:, 0] - sin_a * ya[:, 1], sin_a * ya[:, 0] + cos_a * ya[:, 1]], axis=1)
        yb_rot = rb * np.stack([cos_a * yb[:, 0] - sin_a * yb[:, 1], sin_a * yb[:, 0] + cos_a * yb[:, 1]], axis=1)

        ch0 = angular_sector_1bit_target(ya, yb, mode="chirality")
        ch1 = angular_sector_1bit_target(ya_rot, yb_rot, mode="chirality")
        ch4 = angular_sector_1bit_target(np.hstack([ya, yb]), mode="chirality")
        ch_t = angular_sector_1bit_target(
            torch.tensor(ya, dtype=torch.float64),
            torch.tensor(yb, dtype=torch.float64),
            mode="chirality",
        )
        np.testing.assert_array_equal(ch0, ch1)
        np.testing.assert_array_equal(ch0, ch4)
        np.testing.assert_array_equal(ch0, ch_t.numpy())

    def test_multimodel_outline_scratchpad_nuisance_silencing_and_rotation(self) -> None:
        rng = np.random.default_rng(404)
        d_in, d_hid, r_c, r_n = 32, 64, 8, 4
        basis = _haar_ortho(d_in, rng)
        u0 = basis[:r_c, :]
        src_models = []
        for m in range(3):
            torch.manual_seed(50 + m)
            mdl = SmallMLP((d_in, d_hid, d_hid, 1), activation="relu", bias=True).double()
            n_m = basis[r_c + m * r_n : r_c + (m + 1) * r_n, :]
            a_m = rng.standard_normal((d_hid, r_c))
            e_m = rng.standard_normal((d_hid, r_n)) * 1.5
            with torch.no_grad():
                mdl.linears[0].weight.copy_(torch.tensor(a_m @ u0 + e_m @ n_m, dtype=torch.float64))
            src_models.append(mdl)

        res = compile_multimodel_outline_scratchpad(
            src_models, d_hid=64, r_res=32, w2_svd_rank=24, n_probes=1024, n_null=16, seed=0, dtype=torch.float64
        )
        mm = res["model"]
        self.assertIsInstance(mm, MultiModelOutlineScratchpad)
        self.assertAlmostEqual(res["kappa2_outline"], 1.0, delta=1e-4)
        self.assertEqual(res["mu_dead_outline"], 0.0)

        x = torch.tensor(rng.standard_normal((64, d_in)), dtype=torch.float64)
        out = mm.encode(x)
        self.assertEqual(tuple(out.shape), (64, 64))

        # Exact orthogonal nuisance silencing: adding x_perp in S_0^perp leaves output unchanged!
        x_perp = torch.tensor((rng.standard_normal((64, r_n)) @ basis[r_c : r_c + r_n, :]) * 10.0, dtype=torch.float64)
        out_p = mm.encode(x + x_perp)
        self.assertLess(float((out_p - out).abs().max().item()), 1e-4)

        # Frame rotation invariance on decoded scratchpad coordinates h_res when aligned=True
        # (first 32 dims are h_core in the rotated ETF basis; last 32 dims are h_res in the
        # aligned canonical frame and MUST match < 1e-10!).
        q_rot = _haar_ortho(res["r_used"], rng)
        mm_rot = copy.deepcopy(mm)
        mm_rot.apply_frame_rotation(q_rot, update_alignment=True)
        out_rot = mm_rot.encode(x)
        self.assertLess(float((out_rot[:, 32:] - out[:, 32:]).abs().max().item()), 1e-10)
        # Re-decoded coordinate s_aligned also invariant < 1e-10
        s_orig = torch.nn.functional.linear(torch.nn.functional.linear(out[:, :32], mm.d_etf), mm.core_frame_rot)
        s_rot = torch.nn.functional.linear(torch.nn.functional.linear(out_rot[:, :32], mm_rot.d_etf), mm_rot.core_frame_rot)
        self.assertLess(float((s_rot - s_orig).abs().max().item()), 1e-10)

        mm_un = copy.deepcopy(mm)
        mm_un.set_aligned(False, seed=77)
        out_un = mm_un.encode(x)
        self.assertGreater(float((out_un[:, 32:] - out[:, 32:]).abs().mean().item()), 1e-2)

        # Single-model (M=1) ablation path uses identical [h_core || h_res] layout
        res_m1 = compile_multimodel_outline_scratchpad(
            [src_models[0]], d_hid=64, r_res=32, w2_svd_rank=24, n_probes=512, seed=0, dtype=torch.float64
        )
        self.assertEqual(res_m1["model"].n_models, 1)
        self.assertEqual(tuple(res_m1["model"].encode(x).shape), (64, 64))
        self.assertAlmostEqual(res_m1["kappa2_outline"], 1.0, delta=1e-4)

    def test_compose_lora_tsv_polar_gl_invariance(self) -> None:
        torch.manual_seed(606)
        bb = SmallTransformer(vocab_size=16, d_model=16, n_heads=2, n_layers=1, d_ff=16, d_out=4, max_seq_len=8).double()
        m1 = copy.deepcopy(bb)
        m2 = copy.deepcopy(bb)
        attach_lora_to_model(m1, rank=4, alpha=8.0, target_names=("q_proj", "v_proj", "o_proj"))
        attach_lora_to_model(m2, rank=4, alpha=8.0, target_names=("q_proj", "v_proj", "o_proj"))
        with torch.no_grad():
            for mdl, sd in ((m1, 1), (m2, 2)):
                torch.manual_seed(sd)
                for mod in mdl.modules():
                    if hasattr(mod, "lora_B"):
                        mod.lora_B.normal_(0.0, 0.05)

        merged_a = compose_lora_tsv_polar(bb, [m1, m2], scale=0.7)
        # Apply strong GL(4) gauge transform (cond=100) to m1 -> merged weights identical!
        m1_g = copy.deepcopy(m1)
        with torch.no_grad():
            for mod in m1_g.modules():
                if hasattr(mod, "lora_B"):
                    bg, ag, _ = apply_lora_gl_gauge(
                        mod.lora_B.detach().numpy(), mod.lora_A.detach().numpy(), seed=9, cond_scale=100.0
                    )
                    mod.lora_B.copy_(torch.tensor(bg, dtype=torch.float64))
                    mod.lora_A.copy_(torch.tensor(ag, dtype=torch.float64))
        merged_b = compose_lora_tsv_polar(bb, [m1_g, m2], scale=0.7)

        for (na, pa), (nb, pb) in zip(merged_a.named_parameters(), merged_b.named_parameters()):
            self.assertEqual(na, nb)
            self.assertLess(float((pa - pb).abs().max().item()), 1e-11, msg=na)

        # Ensure merged differs from unmerged backbone
        diff_bb = sum(float((pm - pb).abs().sum().item()) for pm, pb in zip(merged_a.parameters(), bb.parameters()))
        self.assertGreater(diff_bb, 1e-2)

    def test_vjp_independent_sketch_flag_and_dwh_bound(self) -> None:
        torch.manual_seed(20263)
        mlp65 = SmallMLP((32, 32, 32, 65), activation="gelu").double()
        ex = compute_m4_module(mlp65, 32, n_probes=512, seed=0, device="cpu", dtype="float64")
        fv_ind = fast_vjp_m4_bending(
            mlp65, 32, n_probes=512, n_vjp_dirs=32, seed=0, device="cpu", dtype="float64",
            independent_sketch=True, n_sketch=64,
        )
        self.assertTrue(fv_ind["independent_sketch"])
        self.assertGreaterEqual(fv_ind["dirichlet_wh"], 1.0)
        self.assertLess(abs(fv_ind["F_NL"] - ex["F_NL"]) / max(ex["F_NL"], 1e-6), 0.05)
        self.assertLess(abs(fv_ind["dirichlet_wh"] - ex["dirichlet_wh"]) / max(ex["dirichlet_wh"], 1e-6), 0.05)

    def test_procrustes_align_frame_exact_and_perturbed(self) -> None:
        rng = np.random.default_rng(707)
        d_in, r = 32, 6
        u_ref = sample_orthonormal_basis(r, d_in, seed=707)
        q_true = _haar_ortho(r, rng)
        u_rot = q_true @ u_ref

        q_star, err_exact = procrustes_align_frame(u_ref, u_rot)
        self.assertEqual(q_star.shape, (r, r))
        np.testing.assert_allclose(q_star.T @ q_star, np.eye(r), atol=1e-12)
        np.testing.assert_allclose(q_star @ u_rot, u_ref, atol=1e-12)
        self.assertLess(err_exact, 1e-12)
        np.testing.assert_allclose(q_star, q_true.T, atol=1e-12)

        # Slightly perturbed subspace: align_err bounded by sqrt(r) * delta_sub (Thm U3(3))
        noise = 0.02 * rng.standard_normal((r, d_in))
        u_pert, _ = np.linalg.qr((u_rot + noise).T, mode="reduced")
        u_pert = u_pert.T
        q_p, err_p = procrustes_align_frame(u_ref, u_pert)
        np.testing.assert_allclose(q_p.T @ q_p, np.eye(r), atol=1e-12)
        p_ref = u_ref.T @ u_ref
        p_pert = u_pert.T @ u_pert
        delta_sub = float(np.linalg.norm(p_pert - p_ref, "fro") / math.sqrt(float(r)))
        self.assertLessEqual(err_p, math.sqrt(float(r)) * delta_sub + 1e-12)
        self.assertLess(err_p, float(np.linalg.norm(u_pert - u_ref, "fro")))

        # Exported from both subpackage and top-level
        self.assertIs(programming.procrustes_align_frame, procrustes_align_frame)

        # Empty edge case
        q_empty, err_empty = procrustes_align_frame(
            np.zeros((0, d_in)), np.zeros((0, d_in))
        )
        self.assertEqual(q_empty.shape, (0, 0))
        self.assertEqual(err_empty, 0.0)

        # Shape mismatch raises cleanly
        with self.assertRaises(ValueError):
            procrustes_align_frame(u_ref, u_ref[: r - 1])

    def test_cli_friendly_error_handling_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            base = [sys.executable, "-B", "-m", "small_matrix_rmt.cli"]

            # 1. Pickled nn.Module rejected without --unsafe-pickle -> clean 1-line stderr, exit 2, no traceback
            ck_pkl = os.path.join(tmp, "pickled.pt")
            torch.save(SmallMLP((8, 8, 2)), ck_pkl)
            r_pkl = subprocess.run(
                base + ["diagnose", "--ckpt", ck_pkl, "--device", "cpu"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_pkl.returncode, 2, msg=r_pkl.stderr)
            self.assertIn("--unsafe-pickle", r_pkl.stderr)
            self.assertNotIn("Traceback", r_pkl.stderr)

            # 2. Missing checkpoint file -> clean stderr, exit 2, no traceback
            r_miss = subprocess.run(
                base + ["diagnose", "--ckpt", os.path.join(tmp, "does_not_exist.pt"), "--device", "cpu"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_miss.returncode, 2, msg=r_miss.stderr)
            self.assertIn("Error:", r_miss.stderr)
            self.assertNotIn("Traceback", r_miss.stderr)

            # 3. Malformed --config JSON -> clean stderr, exit 2, no traceback
            ck_ok = os.path.join(tmp, "ok.pt")
            m_ok = SmallMLP((8, 8, 2))
            torch.save(m_ok.state_dict(), ck_ok)
            r_badjson = subprocess.run(
                base + ["diagnose", "--ckpt", ck_ok, "--arch", "mlp", "--config", "{bad", "--device", "cpu"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_badjson.returncode, 2, msg=r_badjson.stderr)
            self.assertIn("JSON", r_badjson.stderr)
            self.assertNotIn("Traceback", r_badjson.stderr)

            # 4. Raw state_dict missing --config -> clean stderr, exit 2, no traceback
            r_nocfg = subprocess.run(
                base + ["diagnose", "--ckpt", ck_ok, "--arch", "mlp", "--device", "cpu"],
                capture_output=True, text=True, env=env,
            )
            self.assertEqual(r_nocfg.returncode, 2, msg=r_nocfg.stderr)
            self.assertIn("Pass --config", r_nocfg.stderr)
            self.assertNotIn("Traceback", r_nocfg.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
