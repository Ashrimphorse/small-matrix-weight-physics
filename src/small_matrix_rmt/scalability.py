"""O(M d^2) scalable diagnostics for medium-width networks (d = 64..1024).

Implements §4 of the v0.2.0 specification:
  - ``fast_hutchinson_kappa2``: exact Gram trace for ``min(m, n) <= exact_threshold``
    (default 64) and unbiased Hutch++ ``||A Q||_F^2 + E[||A (I - Q Q^T) g||_2^2]``
    using ``k_s = max(4, p // 3)`` sketch and ``k_g = p - k_s`` residual Rademacher
    probes for larger matrices (zero ``d x d`` Gram or SVD!).
  - ``fast_vjp_m4_bending``: batched PyTorch VJP estimation of ``F_NL``,
    ``dirichlet_wh``, scale-normalized ``E_bend``, and ``r_bend`` in
    ``O(K M L d^2)`` — using exact ``eigvalsh(J_c^T J_c)`` streamed with
    ``O(M D + D^2)`` memory for ``d_flat <= 1024`` (no rank-64 truncation!) and
    implicit Hutch++ participation ratio ``r_bend_pr`` for ``d_flat > 1024``.
  - ``benchmark_scalability``: reproducible CUDA/CPU wall-clock & accuracy sweep.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .adapters import SmallMLP
from .metrics import (
    _erank_from_weights,
    _get_antithetic_probes,
    _resolve_device,
    _resolve_dtype,
    _to_json_scalar,
    wishart_kappa2_null,
)

ArrayLike = Union[np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# Fast Gram-Free / SVD-Free kappa_2 Estimator (Exact <= 64, Hutch++ > 64)
# ---------------------------------------------------------------------------

def _as_torch_matrix(
    W: ArrayLike,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if isinstance(W, torch.Tensor):
        t = W.detach().to(device=device, dtype=dtype)
    else:
        t = torch.tensor(np.asarray(W), device=device, dtype=dtype)
    if t.ndim != 2:
        raise ValueError(f"W must be 2D, got shape {tuple(t.shape)}.")
    return t


def _draw_probes(
    n_rows: int,
    n_cols: int,
    probe_dist: str,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    dist = probe_dist.lower()
    if dist == "rademacher":
        bits = torch.randint(0, 2, (n_rows, n_cols), generator=gen, dtype=torch.int8, device="cpu")
        mat = bits.to(dtype) * 2.0 - 1.0
    elif dist == "gaussian":
        mat = torch.randn((n_rows, n_cols), generator=gen, dtype=dtype, device="cpu")
    else:
        raise ValueError(f"Unsupported probe_dist {probe_dist!r}; expected 'rademacher' or 'gaussian'.")
    return mat.to(device=device, dtype=dtype)


def fast_hutchinson_kappa2(
    W: ArrayLike,
    n_probes: int = 64,
    probe_dist: str = "rademacher",
    method: str = "auto",
    hutch_pp: bool = True,
    exact_threshold: int = 64,
    seed: int = 0,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float64",
) -> Dict[str, Any]:
    """Estimate spectral dispersion ``kappa_2(W) = d Tr((W^T W)^2) / ||W||_F^4``.

    Uses exact Gram norm ``||G||_F^2`` when ``min(m, n) <= exact_threshold`` (no SVD)
    and implicit Hutch++ (Pythagorean identity ``||A Q||_F^2 + ||A (I - Q Q^T)||_F^2``)
    with ``k_s = max(4, p // 3)`` sketch and ``k_g = p - k_s`` residual Rademacher
    probes for larger matrices.
    """
    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    wt = _as_torch_matrix(W, device=dev, dtype=dt)
    m, n = int(wt.shape[0]), int(wt.shape[1])
    d = min(m, n)
    mu_w = wishart_kappa2_null(m, n)

    if d == 0:
        return {
            "shape": (m, n),
            "d": 0,
            "method": "empty",
            "kappa2": None,
            "PR": 0.0,
            "PR_ratio": 0.0,
            "kappa2_wishart_null": mu_w,
            "s1": 0.0,
            "s2": 0.0,
            "s2_stderr": None,
            "n_probes": 0,
        }

    req_method = method.lower()
    if req_method == "auto":
        use_method = "exact" if d <= int(exact_threshold) else ("hutchpp" if hutch_pp else "hutchinson")
    elif req_method in {"exact", "hutchinson", "hutchpp"}:
        use_method = req_method
    else:
        raise ValueError(f"Unsupported method {method!r}; expected 'auto', 'exact', 'hutchinson', or 'hutchpp'.")

    with torch.no_grad():
        s1 = float((wt * wt).sum().item())
        if s1 <= 1e-30:
            return {
                "shape": (m, n),
                "d": d,
                "method": use_method,
                "kappa2": None,
                "PR": 0.0,
                "PR_ratio": 0.0,
                "kappa2_wishart_null": mu_w,
                "s1": 0.0,
                "s2": 0.0,
                "s2_stderr": None,
                "n_probes": 0,
            }

        transpose_op = n < m

        def _matvec_gram(X: torch.Tensor) -> torch.Tensor:
            if not transpose_op:
                return wt @ (wt.T @ X)
            return wt.T @ (wt @ X)

        s2_stderr: Optional[float] = None
        if use_method == "exact":
            gram = (wt @ wt.T) if not transpose_op else (wt.T @ wt)
            s2 = float((gram * gram).sum().item())
            probes_used = 0
        elif use_method == "hutchinson":
            p = max(2, int(n_probes))
            u = _draw_probes(d, p, probe_dist, seed=seed, device=dev, dtype=dt)
            au = _matvec_gram(u)
            est = (au * au).sum(dim=0)
            s2 = float(est.mean().item())
            s2_stderr = float(est.std(unbiased=True).item() / math.sqrt(float(p)))
            probes_used = p
        else:
            # Hutch++ Pythagorean identity (§4.1):
            # Tr(A^2) = ||A Q||_F^2 + E_g[||A (I - Q Q^T) g||_2^2] (EXACTLY unbiased!)
            p_tot = max(6, int(n_probes))
            k_s = max(4, min(d, p_tot // 3))
            k_g = max(2, p_tot - k_s)
            if k_s >= d:
                gram = (wt @ wt.T) if not transpose_op else (wt.T @ wt)
                s2 = float((gram * gram).sum().item())
                probes_used = d
                use_method = "exact"
            else:
                s_mat = _draw_probes(d, k_s, probe_dist, seed=seed, device=dev, dtype=dt)
                y_mat = _matvec_gram(s_mat)
                q_mat, _ = torch.linalg.qr(y_mat, mode="reduced")
                aq = _matvec_gram(q_mat)
                tr_proj = float((aq * aq).sum().item())

                g_mat = _draw_probes(d, k_g, probe_dist, seed=seed + 1009, device=dev, dtype=dt)
                g_orth = g_mat - q_mat @ (q_mat.T @ g_mat)
                ag = _matvec_gram(g_orth)
                est_res = (ag * ag).sum(dim=0)
                tr_res = float(est_res.mean().item())
                s2 = max(tr_proj + tr_res, 1e-30)
                s2_stderr = float(est_res.std(unbiased=True).item() / math.sqrt(float(k_g)))
                probes_used = k_s + k_g

    pr = (s1 * s1) / max(s2, 1e-30)
    kappa2 = (float(d) * s2) / (s1 * s1)
    return {
        "shape": (m, n),
        "d": d,
        "method": use_method,
        "kappa2": float(kappa2),
        "PR": float(pr),
        "PR_ratio": float(pr / float(d)),
        "kappa2_wishart_null": mu_w,
        "s1": float(s1),
        "s2": float(s2),
        "s2_stderr": s2_stderr,
        "n_probes": int(probes_used),
    }


# ---------------------------------------------------------------------------
# Fast O(K M L d^2) Batched VJP M4 Bending Estimator (§4.2)
# ---------------------------------------------------------------------------

def _estimate_model_scale_prod_sq(model: nn.Module) -> float:
    sq_prod = 1.0
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            fn_sq = float((mod.weight.detach().double() ** 2).sum().item())
            if fn_sq > 0.0 and math.isfinite(fn_sq):
                sq_prod *= fn_sq
    return sq_prod if (sq_prod > 0.0 and math.isfinite(sq_prod)) else 1.0


def _stiefel_output_probes(
    k: int,
    d_out: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    y_centered: Optional[torch.Tensor] = None,
    variance_reduction: str = "pca_stiefel",
) -> Tuple[torch.Tensor, int]:
    """Return variance-reduced scaled orthonormal output probes ``(U, k_exact)``.

    Rows satisfy ``E[U^T U] = I_{d_out}``.
      - When ``k >= d_out``, returns exact ``(I_{d_out}, d_out)``.
      - When ``variance_reduction == "pca_stiefel"`` and ``y_centered`` is supplied
        (for ``d_out <= 512``), splits ``k = k_exact + k_res`` using the top
        ``k_exact = max(1, k // 2)`` exact principal directions ``Q_s`` of
        ``y_centered`` (unit weight, zero sampling variance!) plus ``k_res``
        Haar-random orthonormal directions ``Q_r`` inside ``ker(Q_s^T)`` scaled by
        ``sqrt((d_out - k_exact) / k_res)``. Conditionally on ``y_centered``, this
        Hutch++-style split is strictly unbiased for ``Tr(J_bar^T J_bar)`` and
        ``Tr(Sigma_J)`` while collapsing variance on anisotropic outputs.
      - Otherwise uses Haar-random Stiefel probes ``Q^T sqrt(d_out / k)``.
    """
    if k >= d_out:
        return torch.eye(d_out, device=device, dtype=dtype), d_out

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    vr_mode = str(variance_reduction).lower()
    if vr_mode not in {"pca_stiefel", "stiefel", "none"}:
        raise ValueError(
            f"Unsupported output_variance_reduction {variance_reduction!r}; "
            "expected 'pca_stiefel', 'stiefel', or 'none'."
        )

    use_pca = (
        vr_mode == "pca_stiefel"
        and y_centered is not None
        and d_out <= 512
        and k >= 2
    )
    if use_pca and y_centered is not None:
        k_exact = max(1, min(d_out - 1, k // 2))
        k_res = k - k_exact
        # Exact top-k_exact principal directions of y_centered on float64 CPU/device
        yc = y_centered.detach().double()
        m_obs = int(yc.shape[0])
        if m_obs >= d_out:
            cov = yc.T @ yc
            cov = 0.5 * (cov + cov.T)
            evals, evecs = torch.linalg.eigh(cov)
            q_s = evecs[:, -k_exact:].flip(dims=(1,))  # (d_out, k_exact)
        else:
            # Thin SVD directly avoids d_out x d_out allocation when M < d_out
            _, _, vh = torch.linalg.svd(yc, full_matrices=False)
            q_s = vh[:k_exact].T  # (d_out, k_exact)
            if q_s.shape[1] < k_exact:
                # Pad with random orthonormal directions if y_centered is rank-deficient
                pad_need = k_exact - int(q_s.shape[1])
                gp = torch.randn((d_out, pad_need), generator=gen, dtype=torch.float64, device="cpu").to(device)
                gp = gp - q_s @ (q_s.T @ gp)
                qp, _ = torch.linalg.qr(gp, mode="reduced")
                q_s = torch.cat([q_s, qp], dim=1)

        # Draw Haar-random orthonormal complement probes strictly inside ker(Q_s^T)
        g_res = torch.randn((d_out, k_res), generator=gen, dtype=torch.float64, device="cpu").to(device)
        g_res = g_res - q_s @ (q_s.T @ g_res)
        # Re-orthogonalize once for float64 stability
        g_res = g_res - q_s @ (q_s.T @ g_res)
        q_r, r_r = torch.linalg.qr(g_res, mode="reduced")
        sgn_r = torch.sign(torch.diagonal(r_r))
        sgn_r = torch.where(sgn_r == 0.0, torch.ones_like(sgn_r), sgn_r)
        q_r = q_r * sgn_r.unsqueeze(0)

        scale_res = math.sqrt(float(d_out - k_exact) / float(k_res))
        u_exact = q_s.T
        u_res = q_r.T * scale_res
        u = torch.cat([u_exact, u_res], dim=0)
        return u.to(device=device, dtype=dtype), k_exact

    g = torch.randn((d_out, k), generator=gen, dtype=torch.float64, device="cpu")
    q, r_mat = torch.linalg.qr(g, mode="reduced")
    sgn = torch.sign(torch.diagonal(r_mat))
    sgn = torch.where(sgn == 0.0, torch.ones_like(sgn), sgn)
    q = q * sgn.unsqueeze(0)
    u = q.T * math.sqrt(float(d_out) / float(k))
    return u.to(device=device, dtype=dtype), 0


def fast_vjp_m4_bending(
    model: nn.Module,
    d_in: Union[int, Tuple[int, ...]],
    n_probes: int = 512,
    n_vjp_dirs: Optional[int] = None,
    seed: int = 0,
    scale_prod_sq: Optional[float] = None,
    device: Union[str, torch.device] = "auto",
    dtype: Union[str, torch.dtype] = "float32",
    chunk_size: int = 256,
    exact_rank_threshold: int = 1024,
    rank_probes: int = 32,
    output_variance_reduction: str = "pca_stiefel",
    independent_sketch: bool = True,
    n_sketch: int = 64,
    per_head: bool = False,
) -> Dict[str, Any]:
    """Compute ``F_NL``, ``dirichlet_wh``, ``E_bend``, and ``r_bend`` in ``O(K M L d^2)``.

    Uses exact ``eigvalsh(Sigma_J)`` streamed with ``O(M D + D^2)`` memory when
    ``d_in_flat <= exact_rank_threshold`` (default 1024 — avoiding rank-64 truncation!)
    and implicit Hutch++ participation ratio ``r_bend_pr`` when ``d_in_flat > 1024``.

    When ``n_vjp_dirs is None``, defaults to ``32`` for multi-output heads
    (``d_out > 16``) and ``16`` otherwise. For randomized outputs (``d_out > k_eff``),
    uses Hutch++-style ``pca_stiefel`` output variance reduction by default (exact
    top-``k_exact`` principal output directions + unbiased Haar-complement Stiefel
    probes, with matched projected denominator ``cov_y_denom``). When
    ``independent_sketch=True`` (Corollary U3.1), extracts ``Q_top`` from a
    statistically independent sketch ``Z_sk`` of size ``n_sketch`` (default ``64``),
    guaranteeing conditional unbiasedness for each projected quadratic trace form
    (not nonlinear ratios such as ``F_NL`` or ``D_WH``). The deterministic Poincaré
    bound ``D_WH(U_{H++} f_theta) >= 1`` holds in population (with ``O(M^{-1/2})``
    finite-probe covariance jitter unless ``Z_eval`` is whitened).
    """
    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    shape_t = (int(d_in),) if isinstance(d_in, (int, np.integer)) else tuple(int(s) for s in d_in)
    d_in_flat = int(math.prod(shape_t))

    z_all = _get_antithetic_probes(shape_t, n_probes, seed, device=dev, dtype=dt)
    m_eff = int(z_all.shape[0])
    cs = max(1, min(int(chunk_size), m_eff))

    orig_training = model.training
    mod_eval = copy.deepcopy(model).to(device=dev, dtype=dt)
    mod_eval.eval()

    if scale_prod_sq is None:
        scale_norm_sq = _estimate_model_scale_prod_sq(mod_eval)
    else:
        scale_norm_sq = float(scale_prod_sq) if float(scale_prod_sq) > 0.0 else 1.0

    # Fast no-grad probe forward pass to determine d_out and (when d_out > k)
    # exact output covariance principal directions for Hutch++ output splitting.
    y_pref_chunks: List[torch.Tensor] = []
    with torch.no_grad():
        y_probe = mod_eval(z_all[:1])
        if y_probe.ndim == 1:
            d_out = 1
        elif y_probe.ndim == 2:
            d_out = int(y_probe.shape[1])
        else:
            d_out = int(math.prod(y_probe.shape[1:]))

        if n_vjp_dirs is None:
            k_req = 32 if d_out > 16 else 16
        else:
            k_req = max(1, int(n_vjp_dirs))

        use_exact_out = d_out <= k_req
        y_c_pref: Optional[torch.Tensor] = None
        if (
            not use_exact_out
            and str(output_variance_reduction).lower() == "pca_stiefel"
            and d_out <= 512
            and k_req >= 2
        ):
            if independent_sketch:
                sk_n = max(4, int(n_sketch))
                z_sk = _get_antithetic_probes(shape_t, sk_n, seed + 51423, device=dev, dtype=dt)
                for start in range(0, int(z_sk.shape[0]), cs):
                    end = min(start + cs, int(z_sk.shape[0]))
                    yp = mod_eval(z_sk[start:end])
                    if yp.ndim == 1:
                        yp = yp.unsqueeze(-1)
                    elif yp.ndim > 2:
                        yp = yp.reshape(yp.shape[0], -1)
                    y_pref_chunks.append(yp.detach())
            else:
                for start in range(0, m_eff, cs):
                    end = min(start + cs, m_eff)
                    yp = mod_eval(z_all[start:end])
                    if yp.ndim == 1:
                        yp = yp.unsqueeze(-1)
                    elif yp.ndim > 2:
                        yp = yp.reshape(yp.shape[0], -1)
                    y_pref_chunks.append(yp.detach())
            y_pref = torch.cat(y_pref_chunks, dim=0)
            y_c_pref = y_pref - y_pref.mean(dim=0, keepdim=True)

    u_out, k_out_exact = _stiefel_output_probes(
        k_req,
        d_out,
        seed=seed + 7919,
        device=dev,
        dtype=dt,
        y_centered=y_c_pref,
        variance_reduction=output_variance_reduction,
    )
    k_eff = int(u_out.shape[0])

    inv_m = 1.0 / float(m_eff)
    use_exact_cov = d_in_flat <= int(exact_rank_threshold)

    # Accumulate output trace variance + exact Sigma_J (streamed!) when D <= 1024
    y_list: List[torch.Tensor] = []
    # When D <= 1024: stream Sigma_J = sum_k (1/M) G_{k,c}^T G_{k,c} via (M, D) buffer per k
    if use_exact_cov:
        # Compute per-k gradients across all chunks via two-pass? Single pass if M fits comfortably!
        max_store_elems = 64_000_000  # ~256 MB float32
        keep_all_g = (k_eff * m_eff * d_in_flat) <= max_store_elems
        if keep_all_g:
            g_chunks_per_k: List[List[torch.Tensor]] = [[] for _ in range(k_eff)]
        else:
            # Two-pass or streaming second-moment (accumulated in float64 to avoid cancellation)
            g_sum = torch.zeros((k_eff, d_in_flat), device=dev, dtype=torch.float64)
            sigma_raw = torch.zeros((d_in_flat, d_in_flat), device=dev, dtype=torch.float64)
    else:
        max_store_elems = 32_000_000
        keep_all_g = (k_eff * m_eff * d_in_flat) <= max_store_elems
        if keep_all_g:
            g_chunks_per_k = [[] for _ in range(k_eff)]
        else:
            g_sum = torch.zeros((k_eff, d_in_flat), device=dev, dtype=torch.float64)
            g_sq_sum = 0.0

    for start in range(0, m_eff, cs):
        end = min(start + cs, m_eff)
        zc = z_all[start:end].clone().detach().requires_grad_(True)
        yc = mod_eval(zc)
        if yc.ndim == 1:
            yc = yc.unsqueeze(-1)
        elif yc.ndim > 2:
            yc = yc.reshape(yc.shape[0], -1)
        y_list.append(yc.detach())

        for k in range(k_eff):
            uk = u_out[k]
            proj = (yc * uk.unsqueeze(0)).sum()
            gk = torch.autograd.grad(
                proj,
                zc,
                create_graph=False,
                retain_graph=(k < k_eff - 1),
            )[0].detach().reshape(end - start, d_in_flat)
            if keep_all_g:
                g_chunks_per_k[k].append(gk)
            elif use_exact_cov:
                gk_d = gk.double()
                g_sum[k] += gk_d.sum(dim=0)
                sigma_raw += gk_d.T @ gk_d
            else:
                g_sum[k] += gk.double().sum(dim=0)
                g_sq_sum += float((gk.double() * gk.double()).sum().item())

    if orig_training:
        model.train()

    with torch.no_grad():
        y_all = torch.cat(y_list, dim=0).double()
        y_c_full = y_all - y_all.mean(dim=0, keepdim=True)
        cov_y_trace = float((y_c_full * y_c_full).sum(dim=-1).mean().item())
        # Exact Stiefel-projected denominator matching the projected Jacobian numerator!
        if k_eff < d_out:
            y_proj = torch.matmul(y_all, u_out.double().T)
            y_c_proj = y_proj - y_proj.mean(dim=0, keepdim=True)
            cov_y_denom = float((y_c_proj * y_c_proj).sum(dim=-1).mean().item())
        else:
            cov_y_denom = cov_y_trace

        r_bend: Optional[float] = None
        r_bend_pr: Optional[float] = None
        rank_method = "exact_eigvalsh"

        if keep_all_g and not use_exact_cov:
            gc_blocks: List[torch.Tensor] = []
            j_bar_sq = 0.0
            for k in range(k_eff):
                gk_all = torch.cat(g_chunks_per_k[k], dim=0)
                gk_mean = gk_all.mean(dim=0, keepdim=True)
                j_bar_sq += float((gk_mean.double() * gk_mean.double()).sum().item())
                gc_blocks.append(gk_all - gk_mean)
            g_c = torch.cat(gc_blocks, dim=0)
            tr_sigma = float((g_c.double() * g_c.double()).sum().item() * inv_m)
            if tr_sigma <= 1e-30:
                r_bend = 0.0
                r_bend_pr = 0.0
                rank_method = "zero_variance"
            else:
                # Implicit Hutch++ participation ratio on Sigma_J = (1/M) G_c^T G_c (NO D x D!)
                p_r = max(12, int(rank_probes))
                k_s = max(4, min(d_in_flat, p_r // 3))
                k_g = max(4, p_r - k_s)

                def _sig_mv(x_mat: torch.Tensor) -> torch.Tensor:
                    return (g_c.T @ (g_c @ x_mat)) * inv_m

                s_m = _draw_probes(d_in_flat, k_s, "rademacher", seed=seed + 31337, device=dev, dtype=dt)
                q_m, _ = torch.linalg.qr(_sig_mv(s_m), mode="reduced")
                aq = _sig_mv(q_m)
                tr_proj = float((aq.double() * aq.double()).sum().item())
                v_m = _draw_probes(d_in_flat, k_g, "rademacher", seed=seed + 42421, device=dev, dtype=dt)
                v_orth = v_m - q_m @ (q_m.T @ v_m)
                av = _sig_mv(v_orth)
                tr_res = float((av.double() * av.double()).sum(dim=0).mean().item())
                tr_sig2_est = max(tr_proj + tr_res, 1e-30)
                r_bend_pr = float(max(1.0, min(float(d_in_flat), (tr_sigma * tr_sigma) / tr_sig2_est)))
                # Also report HMT sketch entropy rank if memory small; primary is r_bend_pr.
                r_bend = r_bend_pr
                rank_method = "hutchpp_pr_implicit"

        elif keep_all_g and use_exact_cov:
            sigma_j = torch.zeros((d_in_flat, d_in_flat), device=dev, dtype=torch.float64)
            j_bar_sq = 0.0
            for k in range(k_eff):
                gk_all = torch.cat(g_chunks_per_k[k], dim=0).double()
                gk_mean = gk_all.mean(dim=0, keepdim=True)
                j_bar_sq += float((gk_mean * gk_mean).sum().item())
                gk_c = gk_all - gk_mean
                sigma_j += (gk_c.T @ gk_c) * inv_m
            tr_sigma = float(torch.diagonal(sigma_j).sum().item())
            if tr_sigma <= 1e-30:
                r_bend = 0.0
                r_bend_pr = 0.0
                rank_method = "zero_variance"
            else:
                sigma_sym = 0.5 * (sigma_j + sigma_j.T)
                eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0).cpu().numpy()
                r_bend = _erank_from_weights(eigvals)
                s1_e = float(np.sum(eigvals))
                s2_e = float(np.sum(eigvals * eigvals))
                r_bend_pr = float((s1_e * s1_e) / s2_e) if s2_e > 1e-30 else 0.0
                rank_method = "exact_eigvalsh"

        elif use_exact_cov:
            g_bar = g_sum * inv_m
            j_bar_sq = float((g_bar * g_bar).sum().item())
            sigma_j = sigma_raw.double() * inv_m - g_bar.T @ g_bar
            sigma_sym = 0.5 * (sigma_j + sigma_j.T)
            eigvals = torch.linalg.eigvalsh(sigma_sym).clamp_min(0.0).cpu().numpy()
            tr_sigma = float(np.sum(eigvals))
            if tr_sigma <= 1e-30:
                r_bend = 0.0
                r_bend_pr = 0.0
                rank_method = "zero_variance"
            else:
                r_bend = _erank_from_weights(eigvals)
                s1_e = float(np.sum(eigvals))
                s2_e = float(np.sum(eigvals * eigvals))
                r_bend_pr = float((s1_e * s1_e) / s2_e) if s2_e > 1e-30 else 0.0
                rank_method = "exact_eigvalsh_streamed"

        else:
            g_bar = g_sum * inv_m
            j_bar_sq = float((g_bar * g_bar).sum().item())
            tr_sigma = max(0.0, g_sq_sum * inv_m - j_bar_sq)
            rank_method = "skipped_memory_cap"

        f_nl = float(max(0.0, min(1.0, 1.0 - j_bar_sq / cov_y_denom))) if cov_y_denom > 1e-30 else 0.0
        dirichlet_wh = (
            float((j_bar_sq + tr_sigma) / cov_y_denom) if cov_y_denom > 1e-30 else None
        )
        e_bend = float(tr_sigma / scale_norm_sq)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    per_head_metrics: Optional[List[Dict[str, Any]]] = None
    if per_head:
        per_head_metrics = []
        if d_out == 1:
            per_head_metrics.append(
                {
                    "head_idx": 0,
                    "F_NL": f_nl,
                    "dirichlet_wh": dirichlet_wh,
                    "E_bend": e_bend,
                    "r_bend": None if r_bend is None else float(r_bend),
                    "var_y": cov_y_trace,
                }
            )
        else:
            for h_idx in range(d_out):
                gh_parts: List[torch.Tensor] = []
                for start in range(0, m_eff, cs):
                    end = min(start + cs, m_eff)
                    zc = z_all[start:end].clone().detach().requires_grad_(True)
                    yc = mod_eval(zc)
                    if yc.ndim > 2:
                        yc = yc.reshape(yc.shape[0], -1)
                    gh = torch.autograd.grad(yc[:, h_idx].sum(), zc, create_graph=False)[0]
                    gh_parts.append(gh.detach().reshape(end - start, d_in_flat).double())
                with torch.no_grad():
                    gh_all = torch.cat(gh_parts, dim=0)
                    gh_mean = gh_all.mean(dim=0, keepdim=True)
                    gh_c = gh_all - gh_mean
                    j_bar_h = float((gh_mean * gh_mean).sum().item())
                    var_y_h = float((y_c_full[:, h_idx] ** 2).mean().item())
                    if use_exact_cov:
                        sig_h = (gh_c.T @ gh_c) * inv_m
                        sig_h = 0.5 * (sig_h + sig_h.T)
                        ev_h = torch.linalg.eigvalsh(sig_h).clamp_min(0.0).cpu().numpy()
                        tr_sig_h = float(np.sum(ev_h))
                        r_bend_h = 0.0 if tr_sig_h <= 1e-30 else float(_erank_from_weights(ev_h))
                    else:
                        tr_sig_h = float((gh_c * gh_c).sum().item() * inv_m)
                        r_bend_h = None
                    f_nl_h = float(max(0.0, min(1.0, 1.0 - j_bar_h / var_y_h))) if var_y_h > 1e-30 else 0.0
                    d_wh_h = float((j_bar_h + tr_sig_h) / var_y_h) if var_y_h > 1e-30 else None
                    per_head_metrics.append(
                        {
                            "head_idx": int(h_idx),
                            "F_NL": f_nl_h,
                            "dirichlet_wh": d_wh_h,
                            "E_bend": float(tr_sig_h / scale_norm_sq),
                            "r_bend": r_bend_h,
                            "var_y": var_y_h,
                        }
                    )
        if orig_training:
            model.train()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result: Dict[str, Any] = {
        "input_shape": shape_t,
        "d_in_flat": d_in_flat,
        "d_out": d_out,
        "n_probes": m_eff,
        "n_vjp_dirs": k_eff,
        "output_exact": bool(use_exact_out),
        "output_exact_dirs": int(k_out_exact),
        "output_variance_reduction": "exact" if use_exact_out else str(output_variance_reduction).lower(),
        "independent_sketch": bool(independent_sketch) if (not use_exact_out and str(output_variance_reduction).lower() == "pca_stiefel") else False,
        "rank_method": rank_method,
        "F_NL": f_nl,
        "dirichlet_wh": dirichlet_wh,
        "E_bend": e_bend,
        "d2_E_bend": float((d_in_flat * d_in_flat) * e_bend),
        "r_bend": None if r_bend is None else float(r_bend),
        "r_bend_pr": None if r_bend_pr is None else float(r_bend_pr),
        "r_bend_ratio": None if r_bend is None else float(r_bend / float(d_in_flat)),
        "r_bend_pr_ratio": None if r_bend_pr is None else float(r_bend_pr / float(d_in_flat)),
        "raw_tr_sigma_J": tr_sigma,
        "cov_y_trace": cov_y_trace,
        "scale_prod_sq": scale_norm_sq,
        "elapsed_ms": float(elapsed_ms),
    }
    if per_head_metrics is not None:
        result["per_head_metrics"] = per_head_metrics
    return result


# ---------------------------------------------------------------------------
# Scalability Benchmark Utility
# ---------------------------------------------------------------------------

def _sync_if_cuda(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def benchmark_scalability(
    widths: Sequence[int] = (8, 16, 32, 64, 128, 256, 512),
    device: Union[str, torch.device] = "auto",
    n_probes: int = 256,
    n_vjp_dirs: int = 16,
    hutch_probes: int = 64,
    d_out: int = 1,
    dtype: Union[str, torch.dtype] = "float32",
    include_exact_up_to: int = 512,
    seed: int = 0,
) -> Dict[str, Any]:
    """Benchmark wall-clock time, memory, and accuracy across widths.

    Set ``d_out > n_vjp_dirs`` (e.g. ``d_out=64, n_vjp_dirs=16``) to benchmark
    the randomized Stiefel-projected VJP estimator rather than scalar autograd.
    """
    dev = _resolve_device(device)
    dt = _resolve_dtype(dtype)
    d_out_i = max(1, int(d_out))
    rows: List[Dict[str, Any]] = []

    for w in widths:
        d = int(w)
        torch.manual_seed(int(seed) + d)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        mlp = SmallMLP((d, d, d, d_out_i), activation="gelu", bias=False).to(device=dev, dtype=dt)
        mat = mlp.linears[0].weight.detach()

        if dev.type == "cuda":
            _ = fast_hutchinson_kappa2(mat, n_probes=hutch_probes, method="hutchpp", seed=seed, device=dev, dtype=dt)
            _ = fast_vjp_m4_bending(mlp, d, n_probes=min(64, n_probes), n_vjp_dirs=n_vjp_dirs, seed=seed, device=dev, dtype=dt)
            _sync_if_cuda(dev)

        k_method = "exact" if d <= 64 else "hutchpp"
        t0 = time.perf_counter()
        k_fast = fast_hutchinson_kappa2(mat, n_probes=hutch_probes, method=k_method, seed=seed, device=dev, dtype=dt)
        _sync_if_cuda(dev)
        t_k_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        m4_fast = fast_vjp_m4_bending(
            mlp, d, n_probes=n_probes, n_vjp_dirs=n_vjp_dirs, seed=seed, device=dev, dtype=dt
        )
        _sync_if_cuda(dev)
        t_m4_ms = (time.perf_counter() - t1) * 1000.0

        peak_mb = (
            float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
            if dev.type == "cuda"
            else None
        )

        k2_rel_err: Optional[float] = None
        if d <= int(include_exact_up_to):
            k_hutch = fast_hutchinson_kappa2(mat, n_probes=hutch_probes, method="hutchpp", seed=seed, device=dev, dtype=dt)
            k_ex = fast_hutchinson_kappa2(mat, method="exact", seed=seed, device=dev, dtype=dt)
            if k_ex["kappa2"] and k_ex["kappa2"] > 0:
                k2_rel_err = abs(k_hutch["kappa2"] - k_ex["kappa2"]) / k_ex["kappa2"]

        row = {
            "width": d,
            "d_out": d_out_i,
            "output_exact": bool(m4_fast["output_exact"]),
            "kappa2_method": k_fast["method"],
            "kappa2": k_fast["kappa2"],
            "kappa2_ms": round(t_k_ms, 3),
            "kappa2_hutchpp_rel_err": k2_rel_err,
            "m4_F_NL": m4_fast["F_NL"],
            "m4_dirichlet_wh": m4_fast["dirichlet_wh"],
            "m4_E_bend": m4_fast["E_bend"],
            "m4_r_bend": m4_fast["r_bend"],
            "m4_r_bend_pr": m4_fast["r_bend_pr"],
            "m4_rank_method": m4_fast["rank_method"],
            "m4_ms": round(t_m4_ms, 3),
            "peak_cuda_mb": None if peak_mb is None else round(peak_mb, 2),
        }
        rows.append({k: _to_json_scalar(v) for k, v in row.items()})

    return {
        "device": str(dev),
        "dtype": str(dt),
        "d_out": d_out_i,
        "n_probes": int(n_probes),
        "n_vjp_dirs": int(n_vjp_dirs),
        "hutch_probes": int(hutch_probes),
        "results": rows,
    }


__all__ = [
    "fast_hutchinson_kappa2",
    "fast_vjp_m4_bending",
    "benchmark_scalability",
]
