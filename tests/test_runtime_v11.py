"""Tests for small_matrix_rmt.runtime (v1.1.0) and PEP 562 lazy root imports."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from scipy import special, stats
import torch
import torch.nn as nn

import small_matrix_rmt as smr
from small_matrix_rmt import runtime as rt

_PKG_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PKG_ROOT / "src"
_RUNTIME_DIR = _SRC_DIR / "small_matrix_rmt" / "runtime"


def _brute_signed_auroc(pos: np.ndarray, neg: np.ndarray, direction: int, tol: float) -> float:
    p = np.asarray(pos, dtype=np.float64).ravel() * float(direction)
    n = np.asarray(neg, dtype=np.float64).ravel() * float(direction)
    diff = p[:, None] - n[None, :]
    wins = float(np.sum(diff > tol))
    ties = float(np.sum(np.abs(diff) <= tol))
    return (wins + 0.5 * ties) / float(p.size * n.size)


class TestRuntimeV11(unittest.TestCase):
    def test_subprocess_zero_torch_zero_scipy_isolation(self) -> None:
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(_SRC_DIR) if not existing else f"{_SRC_DIR}{os.pathsep}{existing}"

        # Test 1: Hard-block torch & scipy via sys.modules sentinel = None
        script_blocked = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            "sys.modules['scipy'] = None\n"
            "import numpy as np\n"
            "import small_matrix_rmt.runtime as rt\n"
            "assert sys.modules['torch'] is None\n"
            "assert sys.modules['scipy'] is None\n"
            "rng = np.random.default_rng(7)\n"
            "x = rng.normal(0.4, 1.0, 24)\n"
            "y = rng.normal(-0.2, 1.3, 28)\n"
            "assert 0.0 <= rt.reg_incomplete_beta(2.5, 4.0, 0.37) <= 1.0\n"
            "t_res = rt.student_t_test(x, y, paired=False)\n"
            "assert 0.0 <= t_res['p_two_sided'] <= 1.0\n"
            "mw = rt.mann_whitney_u(x[:8], y[:8])\n"
            "assert 0.0 <= mw['auroc'] <= 1.0\n"
            "au = rt.exact_signed_auroc(x, y, direction=1, tol=1e-12)\n"
            "assert 0.0 <= au['auroc'] <= 1.0\n"
            "mlp = rt.NumpyFP64MLP([rng.normal(size=(8, 12)), rng.normal(size=(3, 8))], activation='gelu')\n"
            "assert rt.verify_streaming_fp64_equivalence(mlp, rng.normal(size=(2, 9, 12)))['passed']\n"
            "trunk = rt.NumpyFP64RecurrentTrunk.random(12, 64, n_layers=3, d_out=8, seed=3)\n"
            "seq = rng.normal(size=(2, 17, 12))\n"
            "ver = rt.verify_streaming_fp64_equivalence(trunk, seq, split_points=[3, 7, 11, 14])\n"
            "assert ver['passed'], ver\n"
            "assert ver['max_abs_diff_stream'] < 1e-12\n"
            "assert ver['max_abs_diff_chunk'] < 1e-12\n"
            "assert sys.modules['torch'] is None\n"
            "assert sys.modules['scipy'] is None\n"
            "print('ISOLATION_OK', ver['max_abs_diff_stream'], ver['max_abs_diff_chunk'])\n"
        )
        proc1 = subprocess.run(
            [sys.executable, "-B", "-c", script_blocked],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc1.returncode, 0, msg=f"STDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}")
        self.assertIn("ISOLATION_OK", proc1.stdout)

        # Test 2: Normal import without sentinel still never loads torch or scipy
        script_clean = (
            "import sys\n"
            "import small_matrix_rmt.runtime as rt\n"
            "assert 'torch' not in sys.modules, 'torch unexpectedly imported'\n"
            "assert 'scipy' not in sys.modules, 'scipy unexpectedly imported'\n"
            "print('CLEAN_SYS_MODULES_OK')\n"
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-c", script_clean],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc2.returncode, 0, msg=f"STDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}")
        self.assertIn("CLEAN_SYS_MODULES_OK", proc2.stdout)

        # AST audit: runtime/*.py contains zero torch or scipy imports
        for py_file in sorted(_RUNTIME_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, ("torch", "scipy"), f"{py_file}: imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, ("torch", "scipy"), f"{py_file}: imports from {node.module}")

    def test_reg_incomplete_beta_vs_scipy(self) -> None:
        cases = [
            (0.5, 0.5, 0.0),
            (0.5, 0.5, 1.0),
            (0.5, 0.5, 0.25),
            (0.5, 0.5, 0.8),
            (1.0, 3.0, 0.4),
            (2.5, 5.5, 0.15),
            (2.5, 5.5, 0.85),
            (12.0, 7.0, 0.62),
            (200.0, 0.5, 0.96),
            (200.0, 0.5, 0.995),
            (5000.0, 0.5, 0.99),
            (15.0, 15.0, 0.5),
            (0.3, 4.2, 1e-4),
        ]
        for a, b, x in cases:
            got = rt.reg_incomplete_beta(a, b, x)
            ref = float(special.betainc(a, b, x))
            self.assertLess(abs(got - ref), 1e-12, msg=f"Mismatch at a={a}, b={b}, x={x}: {got} vs {ref}")
        with self.assertRaises(ValueError):
            rt.reg_incomplete_beta(0.0, 1.0, 0.5)
        with self.assertRaises(ValueError):
            rt.reg_incomplete_beta(1.0, 1.0, 1.2)

    def test_student_t_test_vs_scipy(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.normal(0.6, 1.2, 27)
        y = rng.normal(-0.1, 2.3, 19)
        y_pair = x + rng.normal(-0.35, 0.8, 27)

        # One-sample
        r1 = rt.student_t_test(x)
        s1 = stats.ttest_1samp(x, 0.0)
        self.assertLess(abs(r1["t_stat"] - float(s1.statistic)), 1e-12)
        self.assertLess(abs(r1["p_two_sided"] - float(s1.pvalue)), 1e-11)
        self.assertAlmostEqual(r1["df"], len(x) - 1, places=12)
        self.assertAlmostEqual(r1["mean_diff"], float(np.mean(x)), places=12)

        # Paired
        rp = rt.student_t_test(x, y_pair, paired=True)
        sp = stats.ttest_rel(x, y_pair)
        self.assertLess(abs(rp["t_stat"] - float(sp.statistic)), 1e-12)
        self.assertLess(abs(rp["p_two_sided"] - float(sp.pvalue)), 1e-11)
        self.assertAlmostEqual(rp["df"], len(x) - 1, places=12)
        self.assertAlmostEqual(rp["mean_diff"], float(np.mean(x - y_pair)), places=12)

        # Welch two-sample
        rw = rt.student_t_test(x, y, paired=False)
        sw = stats.ttest_ind(x, y, equal_var=False)
        self.assertLess(abs(rw["t_stat"] - float(sw.statistic)), 1e-12)
        self.assertLess(abs(rw["df"] - float(sw.df)), 1e-11)
        self.assertLess(abs(rw["p_two_sided"] - float(sw.pvalue)), 1e-11)
        self.assertAlmostEqual(rw["mean_diff"], float(np.mean(x) - np.mean(y)), places=12)

        # Zero-variance degenerate cases
        rz = rt.student_t_test([2.0, 2.0, 2.0], [2.0, 2.0, 2.0])
        self.assertEqual(rz["t_stat"], 0.0)
        self.assertEqual(rz["p_two_sided"], 1.0)
        ri = rt.student_t_test([3.0, 3.0, 3.0], [1.0, 1.0, 1.0])
        self.assertTrue(np.isinf(ri["t_stat"]) and ri["t_stat"] > 0.0)
        self.assertEqual(ri["p_two_sided"], 0.0)

    def test_mann_whitney_u_vs_scipy(self) -> None:
        rng = np.random.default_rng(456)
        # Small no-tie exact DP vs scipy exact
        xs = rng.normal(0.7, 1.0, 9)
        ys = rng.normal(-0.3, 1.1, 11)
        res_ex = rt.mann_whitney_u(xs, ys)
        ref_ex = stats.mannwhitneyu(xs, ys, alternative="two-sided", method="exact")
        self.assertEqual(res_ex["u_stat"], float(ref_ex.statistic))
        self.assertAlmostEqual(res_ex["auroc"], float(ref_ex.statistic) / (len(xs) * len(ys)), places=14)
        self.assertLess(abs(res_ex["p_two_sided"] - float(ref_ex.pvalue)), 1e-12)

        # Ties + asymptotic with continuity=True and continuity=False
        xt = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 8.0, 9.0, 2.0])
        yt = np.array([0.0, 1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 7.0, 7.0, 1.0, 5.0])
        for cont in (True, False):
            res_t = rt.mann_whitney_u(xt, yt, continuity=cont)
            ref_t = stats.mannwhitneyu(
                xt, yt, alternative="two-sided", method="asymptotic", use_continuity=cont
            )
            self.assertEqual(res_t["u_stat"], float(ref_t.statistic))
            self.assertAlmostEqual(res_t["auroc"], float(ref_t.statistic) / (len(xt) * len(yt)), places=14)
            self.assertLess(abs(res_t["p_two_sided"] - float(ref_t.pvalue)), 1e-12)

        # Large untied normal approx vs scipy
        xl = rng.normal(0.2, 1.0, 35)
        yl = rng.normal(-0.1, 1.0, 30)
        for cont in (True, False):
            res_l = rt.mann_whitney_u(xl, yl, continuity=cont)
            ref_l = stats.mannwhitneyu(
                xl, yl, alternative="two-sided", method="asymptotic", use_continuity=cont
            )
            self.assertEqual(res_l["u_stat"], float(ref_l.statistic))
            self.assertLess(abs(res_l["p_two_sided"] - float(ref_l.pvalue)), 1e-12)

        # All-equal degenerate case
        eq = rt.mann_whitney_u([1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        self.assertEqual(eq["z_stat"], 0.0)
        self.assertEqual(eq["p_two_sided"], 1.0)
        self.assertEqual(eq["auroc"], 0.5)

        # |U - mu| == 0.5 with continuity=True clamps z to 0 and p to 1
        x_tie_half = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_tie_half = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
        r_half = rt.mann_whitney_u(x_tie_half, y_tie_half, continuity=True, method="asymptotic")
        ref_half = stats.mannwhitneyu(
            x_tie_half, y_tie_half, alternative="two-sided", method="asymptotic", use_continuity=True
        )
        self.assertLess(abs(r_half["p_two_sided"] - float(ref_half.pvalue)), 1e-12)

    def test_exact_signed_auroc_directional_and_tol(self) -> None:
        # Strict directional property: never flips via max(A, 1 - A)
        pos = np.array([1.0, 2.0, 3.0])
        neg = np.array([4.0, 5.0, 6.0])
        r_up = rt.exact_signed_auroc(pos, neg, direction=+1, tol=1e-12)
        r_dn = rt.exact_signed_auroc(pos, neg, direction=-1, tol=1e-12)
        self.assertEqual(r_up["auroc"], 0.0)
        self.assertEqual(r_dn["auroc"], 1.0)

        # 1e-12 tie tolerance boundary
        p_tol = np.array([1.0])
        n_tol = np.array([1.0 - 0.5e-12, 1.0 + 0.5e-12, 1.0 - 2.0e-12, 1.0 + 2.0e-12])
        # 2 ties (0.5 each) + 1 win (1.0) + 1 loss (0.0) => 2.0 / 4 = 0.5
        r_tol = rt.exact_signed_auroc(p_tol, n_tol, direction=+1, tol=1e-12)
        self.assertEqual(r_tol["ties"], 2)
        self.assertAlmostEqual(r_tol["auroc"], 0.5, places=15)

        # Brute-force parity with ties and near-ties
        rng = np.random.default_rng(789)
        p_rnd = np.round(rng.normal(0.0, 1.0, 80), 2)
        n_rnd = np.round(rng.normal(0.1, 1.0, 95), 2)
        for d in (+1, -1):
            for tol in (0.0, 1e-12, 1e-2):
                got = rt.exact_signed_auroc(p_rnd, n_rnd, direction=d, tol=tol)["auroc"]
                ref = _brute_signed_auroc(p_rnd, n_rnd, d, tol)
                self.assertLess(abs(got - ref), 1e-15)

        with self.assertRaises(ValueError):
            rt.exact_signed_auroc(pos, neg, direction=0)
        with self.assertRaises(ValueError):
            rt.exact_signed_auroc(pos, neg, tol=-1e-9)

    def test_fp64_mlp_parity_and_streaming(self) -> None:
        torch.manual_seed(11)
        net = nn.Sequential(
            nn.Linear(12, 24),
            nn.Tanh(),
            nn.Linear(24, 16),
            nn.Tanh(),
            nn.Linear(16, 5),
        ).double()
        sd_np = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        mlp_np = rt.NumpyFP64MLP.from_state_dict_numpy(sd_np, activation="tanh")

        rng = np.random.default_rng(11)
        x = rng.normal(size=(3, 19, 12))
        with torch.no_grad():
            y_pt = net(torch.from_numpy(x)).numpy()
        self.assertLess(float(np.max(np.abs(mlp_np.forward(x) - y_pt))), 1e-12)

        ver = rt.verify_streaming_fp64_equivalence(mlp_np, x, split_points=[4, 9, 13, 17], atol=1e-12)
        self.assertTrue(ver["passed"])
        self.assertLess(ver["max_abs_diff_stream"], 1e-12)
        self.assertLess(ver["max_abs_diff_chunk"], 1e-12)

        # Exact < 1e-12 parity vs PyTorch FP64 across relu, tanh, silu, gelu
        act_map = {"relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}
        for act_name, act_cls in act_map.items():
            net_a = nn.Sequential(
                nn.Linear(12, 24),
                act_cls(),
                nn.Linear(24, 16),
                act_cls(),
                nn.Linear(16, 5),
            ).double()
            sd_a = {k: v.detach().cpu().numpy() for k, v in net_a.state_dict().items()}
            m_a = rt.NumpyFP64MLP.from_state_dict_numpy(sd_a, activation=act_name)
            with torch.no_grad():
                y_ref = net_a(torch.from_numpy(x)).numpy()
            out_a = m_a.forward(x)
            self.assertEqual(out_a.dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(out_a)))
            self.assertLess(float(np.max(np.abs(out_a - y_ref))), 1e-12, msg=f"GELU/act mismatch for {act_name}")

        # Smoke-check remaining activations
        for act in ("sigmoid", "gelu_tanh", "identity"):
            m = rt.NumpyFP64MLP.from_state_dict_numpy(sd_np, activation=act)
            out = m.forward(x)
            self.assertEqual(out.dtype, np.float64)
            self.assertTrue(np.all(np.isfinite(out)))

    def test_fp64_recurrent_trunk_3layer_d64_and_state_dict(self) -> None:
        torch.manual_seed(42)
        gru = nn.GRU(input_size=16, hidden_size=64, num_layers=3, batch_first=True).double()
        head = nn.Linear(64, 10).double()
        sd_np = {k: v.detach().cpu().numpy() for k, v in gru.state_dict().items()}
        sd_np["head.weight"] = head.weight.detach().cpu().numpy()
        sd_np["head.bias"] = head.bias.detach().cpu().numpy()

        trunk = rt.NumpyFP64RecurrentTrunk.from_state_dict_numpy(sd_np, cell="gru")
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 25, 16))
        with torch.no_grad():
            h_pt, _ = gru(torch.from_numpy(x))
            y_pt = head(h_pt).numpy()
        self.assertLess(float(np.max(np.abs(trunk.forward(x) - y_pt))), 1e-12)

        splits = [3, 7, 13, 19]
        ver = rt.verify_streaming_fp64_equivalence(trunk, x, split_points=splits, atol=1e-12)
        self.assertTrue(ver["passed_stream"])
        self.assertTrue(ver["passed_chunk"])
        self.assertTrue(ver["passed"])
        self.assertEqual(ver["split_points"], splits)
        self.assertLess(ver["max_abs_diff_stream"], 1e-12)
        self.assertLess(ver["max_abs_diff_chunk"], 1e-12)

        # Also verify Elman RNN cell equivalence
        rnn_trunk = rt.NumpyFP64RecurrentTrunk.random(10, 32, n_layers=2, d_out=6, cell="rnn", seed=9)
        x_rnn = rng.normal(size=(2, 15, 10))
        ver_rnn = rt.verify_streaming_fp64_equivalence(rnn_trunk, x_rnn, split_points=[2, 6, 10, 12])
        self.assertTrue(ver_rnn["passed"])

    def test_verify_streaming_catches_state_leak_bug(self) -> None:
        base = rt.NumpyFP64RecurrentTrunk.random(8, 32, n_layers=3, d_out=4, cell="gru", seed=5)
        rng = np.random.default_rng(5)
        x = rng.normal(size=(2, 20, 8))

        class _ChunkStateResetBug(rt.NumpyFP64RecurrentTrunk):
            def chunk_forward(self, x_in, state=None):
                # Bug: accidentally drops incoming state across chunk boundaries
                return super().chunk_forward(x_in, state=None)

        class _StepStateLeakBug(rt.NumpyFP64RecurrentTrunk):
            def step(self, x_t, state=None):
                y_t, new_state = super().step(x_t, state=state)
                # Bug: subtle 1e-6 cross-sample contamination / drift in layer 0 state
                leaked = list(new_state)
                leaked[0] = leaked[0] + 1e-6
                return y_t, tuple(leaked)

        def _wrap(cls):
            return cls(
                layers=[
                    {
                        "weight_ih": lyr["w_ih"],
                        "weight_hh": lyr["w_hh"],
                        "bias_ih": lyr["b_ih"],
                        "bias_hh": lyr["b_hh"],
                    }
                    for lyr in base.layers
                ],
                cell=base.cell,
                head_weight=base.head_weight,
                head_bias=base.head_bias,
            )

        res_chunk_bug = rt.verify_streaming_fp64_equivalence(
            _wrap(_ChunkStateResetBug), x, split_points=[4, 9, 14, 17], atol=1e-12
        )
        self.assertTrue(res_chunk_bug["passed_stream"])
        self.assertFalse(res_chunk_bug["passed_chunk"])
        self.assertFalse(res_chunk_bug["passed"])
        self.assertGreater(res_chunk_bug["max_abs_diff_chunk"], 1e-4)

        res_step_bug = rt.verify_streaming_fp64_equivalence(
            _wrap(_StepStateLeakBug), x, split_points=[4, 9, 14, 17], atol=1e-12
        )
        self.assertFalse(res_step_bug["passed_stream"])
        self.assertFalse(res_step_bug["passed"])
        self.assertGreater(res_step_bug["max_abs_diff_stream"], 1e-7)

    def test_lazy_root_exports_and_version(self) -> None:
        self.assertEqual(smr.__version__, "1.1.0")
        self.assertIn("runtime", smr.__all__)
        self.assertIn("runtime", dir(smr))
        # No shadowing of extraction.exact_signed_auroc
        self.assertIsNot(rt.exact_signed_auroc, smr.exact_signed_auroc)
        # Lazy attributes match submodule originals
        self.assertIs(smr.SmallMLP, smr.adapters.SmallMLP)
        self.assertIs(smr.diagnose_model, smr.diagnostics.diagnose_model)
        self.assertIs(smr.grassmann_proj_mean, smr.extraction.grassmann_proj_mean)
        self.assertIs(smr.select_onebit_quotient, smr.instantiation.select_onebit_quotient)
        self.assertIs(smr.ConceptProgram, smr.programming.ConceptProgram)
        with self.assertRaises(AttributeError):
            _ = smr.nonexistent_symbol_xyz


if __name__ == "__main__":
    unittest.main()
