"""Theorem 3f: Exact GL(r)-invariant LoRA low-rank adapter diagnostics.

For low-rank adapters ``DeltaW = scale * (B @ A)`` with ``B in R^{d_out x r}``
and ``A in R^{r x d_in}`` attached to a frozen base matrix ``W_base``, every
factorization ``(B G^{-1}, G A)`` with invertible ``G in GL(r)`` defines the
exact same linear update ``DeltaW``.

Implements:
  - ``LoRALinear``: minimal PyTorch wrapper around a frozen ``nn.Linear``.
  - ``attach_lora_to_model``: replaces matching ``nn.Linear`` submodules in place.
  - ``extract_lora_pairs``: extracts ``(B, A, W_base, rank, alpha, scale)`` from
    ``LoRALinear`` and PEFT-style ``.lora_A`` / ``.lora_B`` modules.
  - ``apply_lora_gl_gauge``: applies invertible ``G in GL(r)`` gauge actions.
  - ``canonical_balance_lora``: fast thin QR-SVD balanced canonicalization
    (``O((m + n) r^2 + r^3)``) with ``||B_bal||_F == ||A_bal||_F == sqrt(||DeltaW||_*)``.
  - ``wishart_product_kappa2_null``: exact closed-form finite-``(m, n, r)``
    Wishart-product ratio-of-means null for ``kappa_2^{(r)}(DeltaW)``.
  - ``diagnose_lora_adapter`` / ``diagnose_lora_model``: finite-``r`` spectral
    dispersion, participation ratio, exact Schur-Lemma ``Z_base_in/out/mean``,
    ``cos_base``, ``norm_ratio``, ``spectral_ratio``, and ``lora_cross_Z_comp_mean``.
  - ``compute_lora_concept_overlap``: exact ``GL(r)``-invariant direct Frobenius
    overlap ``C_LoRA`` and sign-flip-invariant Grassmann subspace overlap
    ``C_LoRA_subspace`` / ``Z_LoRA_subspace``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge import _sample_gl_np, _to_numpy_f64
from .metrics import _erank_from_weights, _to_json_scalar, compute_composition_alignment, compute_matrix_m2

ArrayLike = Union[np.ndarray, torch.Tensor]


# ---------------------------------------------------------------------------
# LoRALinear Module & Model Attachment
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Frozen ``nn.Linear`` wrapped with a low-rank adapter ``DeltaW = (alpha/r) B A``."""

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 8,
        alpha: Optional[float] = None,
        dropout: float = 0.0,
        init_std: Optional[float] = None,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"base_linear must be nn.Linear, got {type(base_linear).__name__}.")
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}.")

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank = int(rank)
        self.alpha = float(self.rank if alpha is None else alpha)
        self.scaling = float(self.alpha / self.rank)

        self.base_layer = base_linear
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        dtype = self.base_layer.weight.dtype
        device = self.base_layer.weight.device
        self.lora_dropout: nn.Module = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=dtype))

        with torch.no_grad():
            if init_std is None:
                nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
            else:
                self.lora_A.normal_(mean=0.0, std=float(init_std))
            self.lora_B.zero_()

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_layer.bias

    def delta_weight(self, include_scaling: bool = True) -> torch.Tensor:
        dw = self.lora_B @ self.lora_A
        return dw * self.scaling if include_scaling else dw

    def effective_weight(self) -> torch.Tensor:
        return self.base_layer.weight + self.delta_weight(include_scaling=True)

    def merge_into_base(self) -> nn.Linear:
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base_layer.bias is not None),
            device=self.base_layer.weight.device,
            dtype=self.base_layer.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.effective_weight())
            if merged.bias is not None and self.base_layer.bias is not None:
                merged.bias.copy_(self.base_layer.bias)
        return merged

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.lora_dropout(x), self.lora_A), self.lora_B)
        return base_out + lora_out * self.scaling


def attach_lora_to_model(
    model: nn.Module,
    rank: int = 8,
    alpha: Optional[float] = None,
    dropout: float = 0.0,
    target_names: Optional[Sequence[str]] = None,
    exclude_names: Optional[Sequence[str]] = None,
    freeze_base: bool = True,
) -> List[str]:
    """Replace matching ``nn.Linear`` submodules in ``model`` with ``LoRALinear``."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    targets = None if target_names is None else tuple(str(t) for t in target_names)
    excludes = () if exclude_names is None else tuple(str(e) for e in exclude_names)

    replaced: List[str] = []
    to_replace: List[Tuple[nn.Module, str, str, nn.Linear]] = []
    for full_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            continue
        for child_name, child in mod.named_children():
            if not isinstance(child, nn.Linear):
                continue
            dotted = f"{full_name}.{child_name}" if full_name else child_name
            if targets is not None and not any(t == child_name or t in dotted for t in targets):
                continue
            if excludes and any(e == child_name or e in dotted for e in excludes):
                continue
            to_replace.append((mod, child_name, dotted, child))

    for parent, child_name, dotted, child in to_replace:
        setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        replaced.append(dotted)

    return replaced


# ---------------------------------------------------------------------------
# Universal LoRA Pair Extractor (LoRALinear + PEFT-Style Naming)
# ---------------------------------------------------------------------------

def _extract_tensor_from_peft_attr(
    obj: Any, adapter_name: Optional[str] = None
) -> Tuple[Optional[torch.Tensor], Optional[str]]:
    if isinstance(obj, torch.Tensor):
        return obj, adapter_name
    if isinstance(obj, nn.Linear):
        return obj.weight, adapter_name
    if isinstance(obj, (nn.ModuleDict, dict)) and len(obj) > 0:
        keys = list(obj.keys())
        key = adapter_name if (adapter_name is not None and adapter_name in obj) else keys[0]
        inner = obj[key]
        if isinstance(inner, nn.Linear):
            return inner.weight, key
        if isinstance(inner, torch.Tensor):
            return inner, key
    return None, adapter_name


def _resolve_peft_scaling(mod: nn.Module, key: Optional[str]) -> float:
    sc = getattr(mod, "scaling", 1.0)
    if isinstance(sc, dict):
        if key is not None and key in sc:
            return float(sc[key])
        if sc:
            return float(next(iter(sc.values())))
        return 1.0
    if isinstance(sc, (int, float, np.floating, np.integer)):
        return float(sc)
    return 1.0


def extract_lora_pairs(
    model: nn.Module,
    adapter_name: Optional[str] = None,
    include_scaling: bool = True,
) -> List[Dict[str, Any]]:
    """Extract ``(B, A, W_base, rank, alpha, scale)`` dicts from LoRA or PEFT models."""
    pairs: List[Dict[str, Any]] = []

    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            b_np = _to_numpy_f64(mod.lora_B)
            a_np = _to_numpy_f64(mod.lora_A)
            r = int(b_np.shape[1])
            sc = float(mod.scaling) if include_scaling else 1.0
            alpha = float(mod.alpha) if include_scaling else float(r)
            w_base = _to_numpy_f64(mod.base_layer.weight)
            pairs.append(
                {
                    "name": name,
                    "B": b_np,
                    "A": a_np,
                    "rank": r,
                    "alpha": alpha,
                    "scale": sc,
                    "scaling": sc,
                    "W_base": w_base,
                    "DeltaW": sc * (b_np @ a_np),
                }
            )
            continue

        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            a_t, key_a = _extract_tensor_from_peft_attr(getattr(mod, "lora_A"), adapter_name)
            b_t, key_b = _extract_tensor_from_peft_attr(getattr(mod, "lora_B"), adapter_name or key_a)
            if a_t is None or b_t is None or a_t.ndim != 2 or b_t.ndim != 2:
                continue
            b_np = _to_numpy_f64(b_t)
            a_np = _to_numpy_f64(a_t)
            if b_np.shape[1] != a_np.shape[0]:
                continue
            r = int(b_np.shape[1])
            sc = _resolve_peft_scaling(mod, key_b or key_a) if include_scaling else 1.0
            alpha = float(sc * r)
            w_base_np: Optional[np.ndarray] = None
            base_obj = getattr(mod, "base_layer", None)
            if isinstance(base_obj, nn.Linear):
                w_base_np = _to_numpy_f64(base_obj.weight)
            elif (
                hasattr(mod, "weight")
                and isinstance(getattr(mod, "weight"), torch.Tensor)
                and getattr(mod, "weight").ndim == 2
            ):
                w_base_np = _to_numpy_f64(getattr(mod, "weight"))
            pairs.append(
                {
                    "name": name,
                    "B": b_np,
                    "A": a_np,
                    "rank": r,
                    "alpha": alpha,
                    "scale": float(sc),
                    "scaling": float(sc),
                    "W_base": w_base_np,
                    "DeltaW": float(sc) * (b_np @ a_np),
                }
            )

    if not pairs:
        params = dict(model.named_parameters())
        a_keys = sorted(k for k in params if "lora_A" in k and params[k].ndim == 2)
        for ak in a_keys:
            bk = ak.replace("lora_A", "lora_B")
            if bk not in params or params[bk].ndim != 2:
                continue
            b_np = _to_numpy_f64(params[bk])
            a_np = _to_numpy_f64(params[ak])
            if b_np.shape[1] != a_np.shape[0]:
                continue
            r = int(b_np.shape[1])
            base_name = ak.split(".lora_A")[0] if ".lora_A" in ak else ak.replace("lora_A", "")
            w_base_np = None
            for cand in (f"{base_name}.base_layer.weight", f"{base_name}.weight"):
                if cand in params and params[cand].ndim == 2:
                    w_base_np = _to_numpy_f64(params[cand])
                    break
            pairs.append(
                {
                    "name": base_name,
                    "B": b_np,
                    "A": a_np,
                    "rank": r,
                    "alpha": float(r),
                    "scale": 1.0,
                    "scaling": 1.0,
                    "W_base": w_base_np,
                    "DeltaW": b_np @ a_np,
                }
            )

    return pairs


# ---------------------------------------------------------------------------
# Theorem 3f: Exact GL(r) Thin QR-SVD Canonical Balancing & Wishart Null
# ---------------------------------------------------------------------------

def wishart_product_kappa2_null(m: int, n: int, r: int) -> float:
    """Exact closed-form finite-``(m, n, r)`` Wishart-product ratio-of-means null.

    For independent Gaussian ``B ~ N(0, 1)^{m x r}`` and ``A ~ N(0, 1)^{r x n}``,
    let ``G = (B A)^T (B A)``. Returns the exact ratio-of-means null
    ``r * E[Tr(G^2)] / E[(Tr(G))^2]``:
        kappa_2^{LoRA-null}(m, n, r) = r * (m n + (m + n)(r + 1) + r + 3)
                                       / (m n r + 2(m + n + r + 1))

    Note: ``E[kappa_2^{(r)}(B A)]`` differs slightly from this ratio-of-means
    by an ``O(1 / (m n r))`` Jensen gap at very small ``(m, n, r)``.
    """
    mf, nf, rf = float(m), float(n), float(r)
    num = rf * (mf * nf + (mf + nf) * (rf + 1.0) + rf + 3.0)
    den = mf * nf * rf + 2.0 * (mf + nf + rf + 1.0)
    return float(num / max(den, 1e-30))


def apply_lora_gl_gauge(
    B: ArrayLike,
    A: ArrayLike,
    G: Optional[ArrayLike] = None,
    seed: Optional[int] = None,
    cond_scale: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply exact ``GL(r)`` gauge action ``(B, A) -> (B G^{-1}, G A)``."""
    b_np = _to_numpy_f64(B)
    a_np = _to_numpy_f64(A)
    if b_np.ndim != 2 or a_np.ndim != 2:
        raise ValueError("B and A must be 2D matrices.")
    r = int(b_np.shape[1])
    if a_np.shape[0] != r:
        raise ValueError(f"Inner rank mismatch: B {b_np.shape} @ A {a_np.shape}.")

    if G is None:
        rng = np.random.default_rng(seed)
        g_mat = _sample_gl_np(r, rng, cond_scale=cond_scale)
    else:
        g_mat = _to_numpy_f64(G)
        if g_mat.shape != (r, r):
            raise ValueError(f"G must have shape ({r}, {r}), got {g_mat.shape}.")

    g_inv = np.linalg.inv(g_mat)
    return b_np @ g_inv, g_mat @ a_np, g_mat


def canonical_balance_lora(
    B: ArrayLike,
    A: ArrayLike,
    alpha: Optional[float] = None,
    scaling: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact ``GL(r)``-invariant thin QR-SVD balanced canonicalization.

    Complexity ``O((m + n) r^2 + r^3)`` without forming an ``m x n`` SVD.
    Satisfies ``B_bal @ A_bal == scale * (B @ A) == DeltaW`` and
    ``||B_bal||_F == ||A_bal||_F == sqrt(||DeltaW||_*)``.
    """
    b_np = _to_numpy_f64(B)
    a_np = _to_numpy_f64(A)
    if b_np.ndim != 2 or a_np.ndim != 2:
        raise ValueError("B and A must be 2D matrices.")
    d_out, r = b_np.shape
    r_a, d_in = a_np.shape
    if r != r_a:
        raise ValueError(f"Inner rank mismatch: B {b_np.shape} @ A {a_np.shape}.")

    if alpha is not None:
        scale = float(alpha) / float(r)
    elif scaling is not None:
        scale = float(scaling)
    else:
        scale = 1.0

    # Fast thin QR-SVD: B = Q_B R_B, A^T = Q_A R_A, svd(scale * R_B R_A^T) = U_r S Vt_r
    q_b, r_b = np.linalg.qr(b_np, mode="reduced")
    q_a, r_a_mat = np.linalg.qr(a_np.T, mode="reduced")
    core = scale * (r_b @ r_a_mat.T)
    u_r, s_raw, vt_r = np.linalg.svd(core, full_matrices=False)

    r_eff = min(int(r), int(s_raw.size))
    u = q_b @ u_r[:, :r_eff]
    s = np.maximum(s_raw[:r_eff], 0.0)
    vt = vt_r[:r_eff, :] @ q_a.T

    sqrt_s = np.sqrt(s)
    b_bal = u * sqrt_s[None, :]
    a_bal = sqrt_s[:, None] * vt

    if r_eff < r:
        b_pad = np.zeros((d_out, r), dtype=np.float64)
        a_pad = np.zeros((r, d_in), dtype=np.float64)
        s_pad = np.zeros(r, dtype=np.float64)
        b_pad[:, :r_eff] = b_bal
        a_pad[:r_eff, :] = a_bal
        s_pad[:r_eff] = s
        b_bal, a_bal, s_full = b_pad, a_pad, s_pad
    else:
        s_full = s

    delta_w = b_bal @ a_bal
    nuclear = float(np.sum(s))
    fro = float(math.sqrt(float(np.sum(s * s))))
    fro_b = float(np.linalg.norm(b_bal, ord="fro"))
    fro_a = float(np.linalg.norm(a_bal, ord="fro"))
    dw_hat = delta_w / fro if fro > 0.0 else np.zeros_like(delta_w)

    return {
        "d_out": int(d_out),
        "d_in": int(d_in),
        "rank": int(r),
        "scale": scale,
        "scaling": scale,
        "U": u,
        "S": s_full,
        "sv": s_full,
        "Vt": vt,
        "B_bal": b_bal,
        "A_bal": a_bal,
        "B_bar": b_bal,
        "A_bar": a_bal,
        "DeltaW": delta_w,
        "DeltaW_hat": dw_hat,
        "fro": fro,
        "fro_DeltaW": fro,
        "fro_B_bar": fro_b,
        "fro_A_bar": fro_a,
        "nuclear": nuclear,
    }


# ---------------------------------------------------------------------------
# LoRA Diagnostics & Multi-Task GL(r)-Invariant Concept Overlap
# ---------------------------------------------------------------------------

def diagnose_lora_adapter(
    B: ArrayLike,
    A: ArrayLike,
    W_base: Optional[ArrayLike] = None,
    alpha: Optional[float] = None,
    scaling: Optional[float] = None,
    next_lora: Optional[Tuple[ArrayLike, ...]] = None,
) -> Dict[str, Any]:
    """Compute exact ``GL(r)``-invariant data-free diagnostics for one LoRA adapter."""
    canon = canonical_balance_lora(B, A, alpha=alpha, scaling=scaling)
    d_out = canon["d_out"]
    d_in = canon["d_in"]
    r = canon["rank"]
    r_eff = min(d_out, d_in, r)
    s = canon["S"][:r_eff]
    lam = s * s
    s1 = float(np.sum(lam))
    s2 = float(np.sum(lam * lam))

    if s1 > 0.0 and s2 > 0.0 and r_eff >= 1:
        pr = (s1 * s1) / s2
        kappa2 = (float(r_eff) * s2) / (s1 * s1)
        pr_ratio = pr / float(r_eff)
    else:
        pr = 0.0
        kappa2 = None
        pr_ratio = 0.0

    k2_null = wishart_product_kappa2_null(d_out, d_in, r_eff) if r_eff >= 1 else None
    delta_k2_null = (float(kappa2) - float(k2_null)) if (kappa2 is not None and k2_null is not None) else None
    erank = _erank_from_weights(s)
    dw = canon["DeltaW"]
    dw_hat = canon["DeltaW_hat"]
    m2 = compute_matrix_m2(dw_hat) if canon["fro"] > 0.0 else {"K_ent": None, "K_Gram": None}

    out: Dict[str, Any] = {
        "d_out": d_out,
        "d_in": d_in,
        "rank": r,
        "r_eff": r_eff,
        "scale": canon["scale"],
        "scaling": canon["scale"],
        "fro": canon["fro"],
        "fro_DeltaW": canon["fro"],
        "fro_B_bar": canon["fro_B_bar"],
        "fro_A_bar": canon["fro_A_bar"],
        "nuclear": canon["nuclear"],
        "kappa2": kappa2,
        "kappa2_wishart_null": k2_null,
        "delta_kappa2_null": delta_k2_null,
        "PR": float(pr),
        "PR_ratio": float(pr_ratio),
        "erank": float(erank),
        "K_ent": m2["K_ent"],
        "K_Gram": m2["K_Gram"],
    }

    if W_base is not None:
        wb = _to_numpy_f64(W_base)
        if wb.shape != (d_out, d_in):
            raise ValueError(f"W_base shape {wb.shape} must match DeltaW shape {(d_out, d_in)}.")
        fro_base = float(np.linalg.norm(wb, ord="fro"))
        sv_base = np.linalg.svd(wb, compute_uv=False)
        sig1_base = float(sv_base[0]) if sv_base.size > 0 else 0.0
        nuc_base = float(np.sum(sv_base))
        sig1_dw = float(s[0]) if s.size > 0 else 0.0

        norm_ratio = float(canon["fro"] / fro_base) if fro_base > 0.0 else None
        out["fro_base"] = fro_base
        out["norm_ratio"] = norm_ratio
        out["adapter_to_base_ratio"] = norm_ratio
        out["spectral_ratio"] = float(sig1_dw / sig1_base) if sig1_base > 0.0 else None
        out["nuclear_ratio"] = float(canon["nuclear"] / nuc_base) if nuc_base > 0.0 else None
        out["cos_base"] = (
            float(np.sum(dw * wb) / (canon["fro"] * fro_base))
            if (canon["fro"] > 0.0 and fro_base > 0.0)
            else None
        )
        # Exact two-sided Schur-Lemma Haar-O(d) null (spec §2: Z_comp(W_0, DeltaW^T) & Z_comp(W_0^T, DeltaW))
        c_in = compute_composition_alignment(wb, dw.T)
        c_out = compute_composition_alignment(wb.T, dw)
        out["T_base_in"] = c_in["T_comp"]
        out["Z_base_in"] = c_in["Z_comp"]
        out["T_base_out"] = c_out["T_comp"]
        out["Z_base_out"] = c_out["Z_comp"]
        z_vals = [z for z in (c_in["Z_comp"], c_out["Z_comp"]) if z is not None]
        z_mean = float(np.mean(z_vals)) if z_vals else None
        out["Z_base_mean"] = z_mean
        out["Z_base"] = z_mean
        out["Z_base_max"] = float(max(z_vals, key=abs)) if z_vals else None
    else:
        for k in (
            "fro_base", "norm_ratio", "adapter_to_base_ratio", "spectral_ratio",
            "nuclear_ratio", "cos_base", "T_base_in", "Z_base_in",
            "T_base_out", "Z_base_out", "Z_base_mean", "Z_base", "Z_base_max",
        ):
            out[k] = None

    if next_lora is not None:
        if len(next_lora) == 2:
            bn, an = next_lora
            sc_n = 1.0
        elif len(next_lora) == 3:
            bn, an, sc_n = next_lora
        else:
            raise ValueError("next_lora must be (B_next, A_next) or (B_next, A_next, scale).")
        dw_next = canonical_balance_lora(bn, an, scaling=float(sc_n))["DeltaW"]
        c_next = compute_composition_alignment(dw_next, dw)
        out["T_comp_next"] = c_next["T_comp"]
        out["Z_comp_next"] = c_next["Z_comp"]
    else:
        out["T_comp_next"] = None
        out["Z_comp_next"] = None

    return {k: _to_json_scalar(v) for k, v in out.items()}


def _is_valid_sequential_lora_pair(name_prev: str, name_next: str) -> bool:
    """Return True only for genuine sequential forward-graph compositions.

    Rejects parallel/dead-end query-key projections (``q_proj``, ``k_proj``)
    unconditionally (they terminate inside softmax attention scores and never
    compose sequentially with later linear layers across blocks or nested PEFT
    submodules), and allows ``v_proj`` to compose only with ``o_proj``/``out_proj``
    in the same block.
    """
    parts_p = name_prev.rsplit(".", 1)
    parts_n = name_next.rsplit(".", 1)
    prefix_p = parts_p[0] if len(parts_p) == 2 else ""
    prefix_n = parts_n[0] if len(parts_n) == 2 else ""
    leaf_p = parts_p[-1]
    leaf_n = parts_n[-1]
    if leaf_p in {"q_proj", "k_proj"}:
        return False
    if leaf_p == "v_proj":
        return leaf_n in {"o_proj", "out_proj"} and (prefix_p == prefix_n)
    if prefix_p == prefix_n and leaf_p in {"o_proj", "out_proj"} and leaf_n in {"q_proj", "k_proj", "v_proj"}:
        return False
    return True


def diagnose_lora_model(
    model: nn.Module,
    adapter_name: Optional[str] = None,
    include_scaling: bool = True,
) -> Dict[str, Any]:
    """Extract and diagnose all LoRA adapters attached to ``model``.

    Sequential cross-layer composition ``Z_comp_next`` skips parallel sibling
    attention projections (e.g. ``q_proj`` vs ``k_proj`` / ``v_proj``) that do
    not multiply sequentially in the forward graph.
    """
    pairs = extract_lora_pairs(model, adapter_name=adapter_name, include_scaling=include_scaling)
    if not pairs:
        raise ValueError(f"No LoRA adapters found in {type(model).__name__}.")

    per_adapter: List[Dict[str, Any]] = []
    for idx, p in enumerate(pairs):
        nxt = None
        for j in range(idx + 1, len(pairs)):
            cand = pairs[j]
            if not _is_valid_sequential_lora_pair(p["name"], cand["name"]):
                continue
            if cand["A"].shape[1] == p["B"].shape[0]:
                nxt = (cand["B"], cand["A"], cand["scale"])
                break
        diag = diagnose_lora_adapter(
            p["B"], p["A"], W_base=p["W_base"], scaling=p["scale"], next_lora=nxt
        )
        diag["name"] = p["name"]
        per_adapter.append(diag)

    def _agg(key: str, fn: Any) -> Optional[float]:
        vals = [a[key] for a in per_adapter if a.get(key) is not None]
        return float(fn(vals)) if vals else None

    z_comp_mean = _agg("Z_comp_next", np.mean)
    return {
        "n_adapters": len(per_adapter),
        "kappa2_mean": _agg("kappa2", np.mean),
        "kappa2_max": _agg("kappa2", np.max),
        "delta_kappa2_null_mean": _agg("delta_kappa2_null", np.mean),
        "PR_ratio_mean": _agg("PR_ratio", np.mean),
        "erank_mean": _agg("erank", np.mean),
        "K_ent_max": _agg("K_ent", np.max),
        "norm_ratio_mean": _agg("norm_ratio", np.mean),
        "adapter_to_base_ratio_mean": _agg("norm_ratio", np.mean),
        "adapter_to_base_ratio_max": _agg("norm_ratio", np.max),
        "spectral_ratio_mean": _agg("spectral_ratio", np.mean),
        "cos_base_mean": _agg("cos_base", np.mean),
        "Z_base_mean": _agg("Z_base_mean", np.mean),
        "Z_base_min": _agg("Z_base_mean", lambda v: min(v, key=abs)),
        "Z_base_max": _agg("Z_base_mean", lambda v: max(v, key=abs)),
        "lora_cross_Z_comp_mean": z_comp_mean,
        "Z_comp_mean": z_comp_mean,
        "Z_comp_min": _agg("Z_comp_next", lambda v: min(v, key=abs)),
        "per_adapter": per_adapter,
    }


def _coerce_delta_w_list(obj: Union[nn.Module, Sequence[Any]]) -> List[np.ndarray]:
    if isinstance(obj, nn.Module):
        pairs = extract_lora_pairs(obj, include_scaling=True)
        if not pairs:
            raise ValueError(f"No LoRA adapters found in {type(obj).__name__}.")
        return [p["DeltaW"] for p in pairs]

    out: List[np.ndarray] = []
    for item in obj:
        if isinstance(item, dict) and "DeltaW" in item:
            out.append(_to_numpy_f64(item["DeltaW"]))
        elif isinstance(item, dict) and "B" in item and "A" in item:
            sc = float(item.get("scale", item.get("scaling", 1.0)))
            out.append(sc * (_to_numpy_f64(item["B"]) @ _to_numpy_f64(item["A"])))
        elif isinstance(item, tuple) and len(item) in (2, 3):
            b_np = _to_numpy_f64(item[0])
            a_np = _to_numpy_f64(item[1])
            sc = float(item[2]) if len(item) == 3 else 1.0
            out.append(sc * (b_np @ a_np))
        else:
            out.append(_to_numpy_f64(item))
    return out


def _gram_cos(g1: np.ndarray, g2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(g1, ord="fro"))
    n2 = float(np.linalg.norm(g2, ord="fro"))
    if n1 <= 1e-30 or n2 <= 1e-30:
        return 0.0
    return float(np.sum(g1 * g2) / (n1 * n2))


def compute_lora_concept_overlap(
    delta_w_list_a: Union[nn.Module, Sequence[Any]],
    delta_w_list_b: Union[nn.Module, Sequence[Any]],
) -> Dict[str, Any]:
    """Compute exact ``GL(r)``-invariant direct and Grassmann subspace LoRA overlap."""
    list_a = _coerce_delta_w_list(delta_w_list_a)
    list_b = _coerce_delta_w_list(delta_w_list_b)
    if len(list_a) != len(list_b):
        raise ValueError(f"Adapter list length mismatch: {len(list_a)} vs {len(list_b)}.")
    if not list_a:
        raise ValueError("Adapter lists must be non-empty.")

    per_layer: List[float] = []
    sub_per_layer: List[float] = []
    z_sub_per_layer: List[Optional[float]] = []
    dot_tot = 0.0
    na_tot_sq = 0.0
    nb_tot_sq = 0.0

    for idx, (wa, wb) in enumerate(zip(list_a, list_b)):
        if wa.shape != wb.shape:
            raise ValueError(f"DeltaW shape mismatch at index {idx}: {wa.shape} vs {wb.shape}.")
        na = float(np.linalg.norm(wa, ord="fro"))
        nb = float(np.linalg.norm(wb, ord="fro"))
        if na <= 1e-30 or nb <= 1e-30:
            per_layer.append(0.0)
            sub_per_layer.append(0.0)
            z_sub_per_layer.append(None)
            continue

        wa_hat = wa / na
        wb_hat = wb / nb
        c_dir = float(np.sum(wa_hat * wb_hat))
        per_layer.append(c_dir)
        # True Frobenius-norm-weighted global cosine (distinct from unweighted C_LoRA_mean!)
        dot_tot += float(np.sum(wa * wb))
        na_tot_sq += na * na
        nb_tot_sq += nb * nb

        # Sign-flip-invariant Grassmann subspace Gram overlap (input + output subspaces)
        g_in_a = wa_hat.T @ wa_hat
        g_in_b = wb_hat.T @ wb_hat
        g_out_a = wa_hat @ wa_hat.T
        g_out_b = wb_hat @ wb_hat.T
        c_sub = 0.5 * (_gram_cos(g_in_a, g_in_b) + _gram_cos(g_out_a, g_out_b))
        sub_per_layer.append(float(c_sub))

        z_in = compute_composition_alignment(wa, wb.T)["Z_comp"]
        z_out = compute_composition_alignment(wa.T, wb)["Z_comp"]
        z_vals = [z for z in (z_in, z_out) if z is not None]
        z_sub_per_layer.append(float(np.mean(z_vals)) if z_vals else None)

    denom = math.sqrt(na_tot_sq * nb_tot_sq)
    c_global = float(dot_tot / denom) if denom > 0.0 else 0.0
    z_valid = [z for z in z_sub_per_layer if z is not None]

    return {
        "C_LoRA_per_layer": per_layer,
        "C_LoRA_mean": float(np.mean(per_layer)),
        "C_LoRA_global": c_global,
        "C_LoRA_subspace_per_layer": sub_per_layer,
        "C_LoRA_subspace_mean": float(np.mean(sub_per_layer)),
        "Z_LoRA_subspace_per_layer": z_sub_per_layer,
        "Z_LoRA_subspace_mean": float(np.mean(z_valid)) if z_valid else None,
        "n_adapters": len(per_layer),
    }


__all__ = [
    "LoRALinear",
    "attach_lora_to_model",
    "extract_lora_pairs",
    "wishart_product_kappa2_null",
    "apply_lora_gl_gauge",
    "canonical_balance_lora",
    "diagnose_lora_adapter",
    "diagnose_lora_model",
    "compute_lora_concept_overlap",
]
