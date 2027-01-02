"""Unit tests for small-matrix-weight-physics v1.1.0 dynamical & ecological APIs (CPU)."""

from __future__ import annotations

import itertools
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import torch
import torch.nn as nn

import small_matrix_rmt as smr
from small_matrix_rmt import (
    CenteredETFBlock,
    ConceptProgram,
    MultiModelOutlineScratchpad,
    SmallRecurrentTrunk,
    TrainingHealthProbe,
    allocate_family_quotas,
    compile_multimodel_outline_scratchpad,
    compose_direct_sum_2r,
    compute_matrix_m1,
    diagnose_recurrent_stability,
    diagnostics,
    distill_to_single_trunk,
    extract_orthogonal_sensitivity,
    extraction,
    fast_vjp_m4_bending,
    grassmann_proj_mean,
    instantiation,
    pr_cond_repcore_localize,
    procrustes_align_frame,
    programming,
    runtime as rt,
    triple_gate_admit,
)

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"


class TestDynamicalV11(unittest.TestCase):
    def test_small_recurrent_trunk_to_numpy_fp64_parity(self) -> None:
        rng = np.random.default_rng(101)
        x_np = rng.normal(size=(3, 14, 12))
        for cell in ("gru", "rnn"):
            torch.manual_seed(101)
            mod = SmallRecurrentTrunk(12, 32, n_layers=3, d_out=6, cell=cell).double()
            states = mod.forward_states(torch.from_numpy(x_np))
            self.assertEqual(len(states), 3)
            self.assertEqual(tuple(states[-1].shape), (3, 14, 32))
            with torch.no_grad():
                y_pt = mod(torch.from_numpy(x_np)).numpy()
            # 1-line handoff into zero-dependency NumpyFP64RecurrentTrunk
            sd_np = {k: v.detach().cpu().numpy() for k, v in mod.state_dict().items()}
            np_trunk = rt.NumpyFP64RecurrentTrunk.from_state_dict_numpy(sd_np, cell=cell)
            self.assertLess(float(np.max(np.abs(np_trunk.forward(x_np) - y_pt))), 1e-12)
            ver = rt.verify_streaming_fp64_equivalence(np_trunk, x_np, split_points=[3, 7, 11], atol=1e-12)
            self.assertTrue(ver["passed"], msg=str(ver))
        self.assertIs(smr.SmallRecurrentTrunk, diagnostics.SmallRecurrentTrunk)

    def test_m1_sv_keys_and_diagnose_recurrent_stability(self) -> None:
        rng = np.random.default_rng(2)
        w = rng.normal(size=(16, 12))
        m1 = compute_matrix_m1(w)
        for key in ("sv", "s_med", "s1_over_smed", "kappa2", "PR", "PR_ratio"):
            self.assertIn(key, m1)
        self.assertEqual(len(m1["sv"]), 12)
        self.assertEqual(m1["sv"], sorted(m1["sv"], reverse=True))
        self.assertAlmostEqual(m1["s_med"], float(np.median(m1["sv"])), places=12)
        self.assertAlmostEqual(m1["s1_over_smed"], m1["sv"][0] / m1["s_med"], places=12)

        # Continuous non-normal eigenvalue-stable matrix vs normal control
        g_nn = np.array([[-0.25, 4.0], [0.0, -0.25]])
        r_nn = diagnose_recurrent_stability(g_nn, mode="continuous")
        self.assertTrue(r_nn["eigen_stable"])
        self.assertFalse(r_nn["crouzeix_contracting"])
        self.assertTrue(r_nn["non_normal_transient_risk"])
        self.assertAlmostEqual(r_nn["numerical_abscissa"], -0.25 + 2.0, places=12)
        self.assertGreater(r_nn["peak_transient_gain"], 5.0)
        self.assertGreater(r_nn["henrici_departure"], 3.9)

        g_norm = np.array([[-0.25, 0.0], [0.0, -0.25]])
        r_norm = diagnose_recurrent_stability(g_norm, mode="continuous")
        self.assertTrue(r_norm["crouzeix_contracting"])
        self.assertFalse(r_norm["non_normal_transient_risk"])
        self.assertAlmostEqual(r_norm["peak_transient_gain"], 1.0, places=12)

        # Discrete non-normal vs normal control
        a_nn = np.array([[0.85, 1.2], [0.0, 0.85]])
        rd_nn = diagnose_recurrent_stability(a_nn, mode="discrete", max_steps=64)
        self.assertTrue(rd_nn["eigen_stable"])
        self.assertFalse(rd_nn["crouzeix_contracting"])
        self.assertTrue(rd_nn["non_normal_transient_risk"])
        self.assertGreater(rd_nn["operator_norm"], 1.0)
        self.assertGreater(rd_nn["numerical_radius"], 1.0)
        self.assertGreater(rd_nn["peak_transient_gain"], 2.0)

        a_norm = np.array([[0.85, 0.0], [0.0, 0.85]])
        rd_norm = diagnose_recurrent_stability(a_norm, mode="discrete")
        self.assertTrue(rd_norm["crouzeix_contracting"])
        self.assertFalse(rd_norm["non_normal_transient_risk"])
        self.assertAlmostEqual(rd_norm["peak_transient_gain"], 1.0, places=12)

    def test_training_health_probe_and_per_head_vjp(self) -> None:
        rng = np.random.default_rng(7)
        probe = TrainingHealthProbe(mu_warn=5.0, pr_min=2.0, pr_drop_frac=0.5, dead_relu_warn=0.5)
        h_clean = rng.normal(0.0, 1.0, size=(256, 16))
        r0 = probe.update(0, h_clean, loss=0.5)
        self.assertTrue(r0["is_finite"])
        self.assertEqual(r0["alerts"], [])

        h_drift = h_clean + 10.0
        r1 = probe.update(1, h_drift, loss=0.4)
        self.assertIn("dc_drift", r1["alerts"])
        self.assertIn("pr_collapse", r1["alerts"])

        h_dead = -np.abs(h_clean)
        r2 = probe.update(2, h_dead, loss=float("nan"))
        self.assertFalse(r2["is_finite"])
        self.assertIn("non_finite", r2["alerts"])

        # Per-head VJP unmasks low-variance quadratic Head 1 masked by high-variance linear Head 0
        class _TwoHeadModel(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h0 = 20.0 * x[:, 0]
                h1 = 0.4 * (x[:, 1] ** 2 - 1.0)
                return torch.stack([h0, h1], dim=-1)

        mod = _TwoHeadModel()
        pooled = fast_vjp_m4_bending(mod, 4, n_probes=4096, seed=3, device="cpu", dtype="float64", per_head=False)
        self.assertNotIn("per_head_metrics", pooled)
        self.assertLess(pooled["F_NL"], 0.05)

        ph = fast_vjp_m4_bending(mod, 4, n_probes=4096, seed=3, device="cpu", dtype="float64", per_head=True)
        self.assertIn("per_head_metrics", ph)
        self.assertEqual(len(ph["per_head_metrics"]), 2)
        h0_m, h1_m = ph["per_head_metrics"]
        self.assertLess(h0_m["F_NL"], 0.05)
        self.assertGreater(h1_m["F_NL"], 0.90)
        self.assertGreater(h1_m["dirichlet_wh"], 1.8)

    def test_centered_etf_block_zero_dc_grad_and_ortho_feedback(self) -> None:
        rng = np.random.default_rng(13)
        q, _ = np.linalg.qr(rng.normal(size=(16, 4)))
        u0 = q.T  # (4, 16)
        blk = CenteredETFBlock(
            u0, d_core=16, d_perp=8, center_relu=True, norm_mode="diff_bn", freeze_etf=True, use_etf_bias=False, seed=13
        )
        self.assertFalse(blk.etf_proj.weight.requires_grad)
        self.assertIsNone(blk.etf_proj.bias)

        # Exact zero-DC gradient identity for diff_bn: 1_B^T grad_h L == 0
        x = torch.randn(64, 16)
        h_pre = blk.forward_core_pre(x).detach().requires_grad_(True)
        h_bn = blk._apply_norm(h_pre)
        # Asymmetric upstream gradient would drive DC treadmill under detached_bn
        loss = (h_bn * torch.linspace(0.5, 2.0, 16)).sum()
        g_diff = torch.autograd.grad(loss, h_pre)[0]
        self.assertLess(float(torch.abs(g_diff.sum(dim=0)).max().item()), 1e-5)

        # Parallel complement weight stays strictly orthogonal to U0
        w_eff = blk.effective_perp_weight().detach().double().numpy()
        self.assertLess(float(np.linalg.norm(w_eff @ u0.T, "fro")), 1e-6)

        # Two-pass recalibration + optimizer param-group split
        batches = [torch.randn(32, 16) for _ in range(4)]
        rec = blk.recalibrate_two_pass(batches)
        self.assertLess(rec["running_mean_norm"], 1.5)
        groups = blk.split_optimizer_param_groups(wd_base=0.05, wd_perp=0.02)
        self.assertTrue(any(abs(g["weight_decay"] - 0.02) < 1e-12 for g in groups))

        # Detached BN contrast: nonzero DC gradient under identical loss
        blk_det = CenteredETFBlock(u0, d_core=16, center_relu=True, norm_mode="detached_bn", seed=13)
        h_pre_d = blk_det.forward_core_pre(x).detach().requires_grad_(True)
        h_det = blk_det._apply_norm(h_pre_d)
        g_det = torch.autograd.grad((h_det * torch.linspace(0.5, 2.0, 16)).sum(), h_pre_d)[0]
        self.assertGreater(float(torch.abs(g_det.sum(dim=0)).max().item()), 1.0)

        # Exact orthogonal P_perp sensitivity feedback
        q_full, _ = np.linalg.qr(rng.normal(size=(16, 6)))
        u0_f = q_full[:, :4].T
        u_novel = q_full[:, 4:6].T

        class _NovelFn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("un", torch.tensor(u_novel, dtype=torch.float64))

            def forward(self, z: torch.Tensor) -> torch.Tensor:
                return torch.tanh(z @ self.un.T)

        fb = extract_orthogonal_sensitivity(_NovelFn(), rng.normal(size=(256, 16)), u0_f, k=2)
        self.assertLess(fb["ortho_leak_fro"], 1e-13)
        ov = extraction.subspace_overlap(fb["U_fb"], u_novel)
        self.assertGreater(ov, 0.999)
        self.assertIs(smr.CenteredETFBlock, instantiation.CenteredETFBlock)

        # Regression [MAJOR-4]: exact G_perp == 0 and rank-1 G_perp with k=3
        u0_std = np.eye(16, dtype=np.float64)[:4]

        class _U0OnlyFn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("u0b", torch.tensor(u0_std, dtype=torch.float64))

            def forward(self, z: torch.Tensor) -> torch.Tensor:
                return z @ self.u0b.T

        fb_zero = extract_orthogonal_sensitivity(_U0OnlyFn(), rng.normal(size=(128, 16)), u0_std, k=3)
        self.assertEqual(fb_zero["U_fb"].shape, (0, 16))
        self.assertEqual(fb_zero["sv"], [])
        self.assertEqual(fb_zero["ortho_leak_fro"], 0.0)

        u_r1 = np.eye(16, dtype=np.float64)[7:8]

        class _Rank1PerpFn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("ur", torch.tensor(u_r1, dtype=torch.float64))

            def forward(self, z: torch.Tensor) -> torch.Tensor:
                return z @ self.ur.T

        fb_r1 = extract_orthogonal_sensitivity(_Rank1PerpFn(), rng.normal(size=(128, 16)), u0_std, k=3)
        self.assertEqual(fb_r1["U_fb"].shape, (1, 16))
        self.assertLess(fb_r1["ortho_leak_fro"], 1e-14)
        self.assertGreater(extraction.subspace_overlap(fb_r1["U_fb"], u_r1), 0.999999)

        # Regression [MINOR-2]: recalibrate_two_pass handles float64 module with float32 batches (and vice versa)
        blk64 = CenteredETFBlock(u0, d_core=16, norm_mode="diff_bn", seed=13).double()
        rec64 = blk64.recalibrate_two_pass([torch.randn(32, 16, dtype=torch.float32) for _ in range(2)])
        self.assertTrue(math.isfinite(rec64["running_mean_norm"]))
        blk32 = CenteredETFBlock(u0, d_core=16, norm_mode="diff_bn", seed=13).float()
        rec32 = blk32.recalibrate_two_pass([torch.randn(32, 16, dtype=torch.float64) for _ in range(2)])
        self.assertTrue(math.isfinite(rec32["running_mean_norm"]))

        # Regression [MINOR-7]: thin backcompat shim identity re-exports
        import concept_extraction as ce_shim
        import concept_instantiation as ci_shim

        self.assertIs(ce_shim.allocate_family_quotas, extraction.allocate_family_quotas)
        self.assertIs(ci_shim.CenteredETFBlock, instantiation.CenteredETFBlock)
        self.assertIs(ci_shim.extract_orthogonal_sensitivity, instantiation.extract_orthogonal_sensitivity)

    def test_grassmann_gd_sv15_and_temporal_haar_null_0fp(self) -> None:
        rng = np.random.default_rng(21)
        q, _ = np.linalg.qr(rng.normal(size=(24, 3)))
        u_true = q.T
        w_list = []
        for _ in range(4):
            a = rng.normal(size=(24, 3))
            noise = rng.normal(scale=0.1, size=(24, 24))
            w_list.append(3.0 * (a @ u_true) + noise)
        res = grassmann_proj_mean(w_list, r_list="gd_sv15", n_null=24, seed=21)
        self.assertIn("rank_crosscheck", res)
        self.assertIn("lambda_plus_free", res)
        self.assertIn("discrepancy_haar_minus_free", res)
        self.assertIsInstance(res["discrepancy_haar_minus_free"], float)
        self.assertGreater(extraction.subspace_overlap(res["U0_hat"], u_true), 0.98)

        # Untrained RNN temporal Haar null: 0 FP across layers
        torch.manual_seed(301)
        ma = SmallRecurrentTrunk(12, 24, n_layers=3, d_out=1, cell="rnn")
        torch.manual_seed(302)
        mb = SmallRecurrentTrunk(12, 24, n_layers=3, d_out=1, cell="rnn")
        loc = pr_cond_repcore_localize(
            ma, mb, temporal_mode=True, n_probes=600, n_null=24, seq_len=8, z_thresh=2.5, seed=303
        )
        self.assertEqual(loc["arch"], "recurrent")
        self.assertEqual(len(loc["z_cond_per_layer"]), 3)
        self.assertEqual(len(loc["p_emp_per_layer"]), 3)
        self.assertEqual(loc["k_star_pred"], 0)

    def test_water_filling_quotas_and_direct_sum_2r(self) -> None:
        sv_list = [
            np.array([10.0, 8.0, 6.0, 1.0]),
            np.array([9.0, 7.0, 5.0, 1.0]),
            np.array([8.0, 6.0, 4.0, 1.0]),
            np.array([7.0, 5.0, 3.0, 1.0]),
        ]
        alloc = allocate_family_quotas(sv_list, max_total_rank=10, min_quota=1)
        self.assertEqual(sum(alloc["quotas"]), 10)
        # Verify global minimax optimality by brute-force enumeration over all feasible quotas
        p_cum = [np.cumsum((s ** 2) / np.sum(s ** 2)) for s in sv_list]
        best_bruteforce = 0.0
        for qs in itertools.product(range(1, 5), repeat=4):
            if sum(qs) <= 10:
                val = min(float(p_cum[j][qs[j] - 1]) for j in range(4))
                if val > best_bruteforce:
                    best_bruteforce = val
        self.assertAlmostEqual(alloc["min_captured_energy"], best_bruteforce, places=14)

        # Direct-sum compilation with fair quotas preserves >= allocated capture
        rng = np.random.default_rng(44)
        u_list = [np.linalg.qr(rng.normal(size=(24, 4)))[0].T for _ in range(4)]
        out = compose_direct_sum_2r(
            u_list, d_out=20, max_total_rank=10, sv_list=sv_list, return_info=True, seed=44
        )
        self.assertEqual(out["quotas"], alloc["quotas"])
        for c_act, c_wf in zip(out["captured_energy_per_family"], alloc["captured_energy_per_family"]):
            self.assertGreaterEqual(c_act + 1e-12, c_wf)
        self.assertIs(smr.allocate_family_quotas, extraction.allocate_family_quotas)

    def test_procrustes_guard_triple_gate_chunk_encode_and_distill(self) -> None:
        rng = np.random.default_rng(55)
        u_ref = np.linalg.qr(rng.normal(size=(16, 4)))[0].T
        q_rot = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        u_new = q_rot @ u_ref
        q_star, err = procrustes_align_frame(u_ref, u_new)
        self.assertLess(err, 1e-12)
        info = procrustes_align_frame(u_ref, u_new, return_info=True)
        self.assertFalse(info["is_degenerate"])
        # Rank-degenerate orthogonal basis triggers guard
        q8 = np.linalg.qr(rng.normal(size=(16, 8)))[0]
        u_ref_o, u_ortho = q8[:, :4].T, q8[:, 4:].T
        deg = procrustes_align_frame(u_ref_o, u_ortho, min_sv_tol=1e-6, return_info=True)
        self.assertTrue(deg["is_degenerate"])

        # Triple-Gate Admission (admits robust, rejects conflicting & brittle)
        feats = rng.normal(size=(256, 8))
        u_cand = np.eye(8)[:2]
        true_w = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        y = feats @ true_w
        eval_mse = lambda f: float(np.mean((f @ true_w - y) ** 2))
        ok = triple_gate_admit(6.0, eval_mse, feats, u_cand, lambda x, u: 1.5, feats, tau_zero=0.5, tau_flip=2.0, tau_sens=10.0)
        self.assertTrue(ok["admitted"])
        self.assertAlmostEqual(ok["flip_over_zero_ratio"], 4.0, places=10)
        rej_conf = triple_gate_admit(6.0, eval_mse, feats, np.eye(8)[4:6], lambda x, u: 1.5, feats, tau_zero=0.5, tau_flip=2.0)
        self.assertFalse(rej_conf["admitted"])
        self.assertFalse(rej_conf["gate2_causal"])
        rej_sens = triple_gate_admit(6.0, eval_mse, feats, u_cand, lambda x, u: 25.0, feats, tau_zero=0.5, tau_flip=2.0, tau_sens=10.0)
        self.assertFalse(rej_sens["admitted"])
        self.assertFalse(rej_sens["gate3_sens"])

        # Chunked MultiModelOutlineScratchpad.encode parity + single-trunk distillation + FP64 check
        torch.manual_seed(66)
        models = [smr.SmallMLP((12, 24, 16, 2), activation="relu", bias=False) for _ in range(3)]
        sp = compile_multimodel_outline_scratchpad(
            models,
            d_hid=20,
            r_res=4,
            w2_svd_rank=8,
            n_probes=128,
            u0_anchor=np.linalg.qr(rng.normal(size=(12, 2)))[0].T,
            seed=66,
        )["model"]
        x_big = torch.randn(300, 12)
        with torch.no_grad():
            y_full = sp.encode(x_big)
            y_chk = sp.encode(x_big, chunk_size=64)
        self.assertLess(float((y_full - y_chk).abs().max().item()), 1e-6)

        dist = distill_to_single_trunk(sp, d_in=12, hidden_dims=(32, 32), n_train=1024, n_eval=256, steps=150, seed=66)
        self.assertIsNotNone(dist["fp64_export_weights"])
        mlp_fp64 = rt.NumpyFP64MLP.from_state_dict_numpy(dist["fp64_export_weights"], activation="relu")
        ver = rt.verify_streaming_fp64_equivalence(mlp_fp64, rng.normal(size=(2, 10, 12)))
        self.assertTrue(ver["passed"])

        # ConceptProgram convenience methods
        self.assertTrue(hasattr(ConceptProgram, "admit_candidate"))
        self.assertTrue(hasattr(ConceptProgram, "distill_trunk"))
        self.assertIs(smr.triple_gate_admit, programming.triple_gate_admit)
        self.assertIs(smr.distill_to_single_trunk, programming.distill_to_single_trunk)

    def test_lazy_runtime_still_zero_torch_zero_scipy(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_SRC_DIR)
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; import small_matrix_rmt.runtime as rt; "
                "assert 'torch' not in sys.modules and 'scipy' not in sys.modules; print('OK')",
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
