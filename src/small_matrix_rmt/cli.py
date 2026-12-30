"""Command-line interface for ``small-matrix-rmt``.

Subcommands:
  - ``diagnose``: run gauge-invariant data-free diagnostics on a saved checkpoint.
  - ``compare``:  run ``Z_core`` transferability gate (or ``C_LoRA`` overlap)
    between two checkpoints and print recommended reset depth ``k*``.
  - ``instantiate``: recommend a symmetry-matched 1-bit quotient from noise
    geometry (Theorem U1) and optionally compile a canonical geometry core.
  - ``extract``:  extract shared concept basis ``U_hat`` (GrassmannCore) across
    two or more checkpoints (optionally with PR-CondRepCore depth localization).
  - ``compose``:  compose concept subspaces into a single Layer-1 weight matrix
    (``direct_sum_2r``, ``direct_sum_r``, ``etf``, ``iso_c``, or ``rand_ortho``).
  - ``program``:  compile a full ``ConceptProgram`` (``etf``, ``proj``,
    ``direct_sum``, ``etf_comp``, or ``outline_scratchpad``).
  - ``benchmark``: benchmark ``O(M d^2)`` Hutchinson / VJP scalability across widths.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .adapters import SmallCharGPT, SmallMLP, SmallResMLP, SmallTransformer, SmallViT, extract_sequential_linear_chain
from .concept import (
    compute_component_overlap_resmlp,
    compute_component_overlap_transformer,
    compute_concept_core_overlap,
    compute_probe_cka_overlap,
    compute_self_contained_overlap_null,
    compute_transformer_pullback_overlap,
    predict_optimal_reset_layer,
)
from .extraction import (
    compose_direct_sum_2r,
    compose_direct_sum_r,
    compose_grassmann_etf,
    compose_iso_c,
    compose_rand_ortho,
    grassmann_proj_mean,
    grassmann_spec_gram,
    participation_ratio,
    pr_cond_repcore_localize,
    spectral_kappa2,
    to_json_safe,
)
from .instantiation import (
    GEOMETRY_MODES,
    build_geometry_core,
    compute_cone_metrics,
    sample_orthonormal_basis,
    select_onebit_quotient,
)
from .lora import compute_lora_concept_overlap, diagnose_lora_model
from .metrics import diagnose_model, diagnose_resmlp, diagnose_transformer
from .programming import compile_program
from .scalability import benchmark_scalability, fast_vjp_m4_bending


def _build_model(arch: str, cfg: Dict[str, Any]) -> nn.Module:
    a = arch.lower()
    if a == "mlp":
        return SmallMLP(**cfg)
    if a == "resmlp":
        return SmallResMLP(**cfg)
    if a == "transformer":
        return SmallTransformer(**cfg)
    if a == "vit":
        return SmallViT(**cfg)
    if a == "chargpt":
        return SmallCharGPT(**cfg)
    raise ValueError(f"Unsupported --arch {arch!r}; expected mlp, resmlp, transformer, vit, or chargpt.")


def _load_model(
    ckpt_path: str,
    arch: str,
    config_json: Optional[str],
    device: str,
    unsafe_pickle: bool = False,
) -> nn.Module:
    map_loc = "cpu" if device == "auto" else device
    try:
        obj = torch.load(ckpt_path, map_location=map_loc, weights_only=(not unsafe_pickle))
    except pickle.UnpicklingError as exc:
        raise ValueError(
            "checkpoint contains a pickled nn.Module; re-save state_dict or pass --unsafe-pickle if trusted."
        ) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if not unsafe_pickle and ("weights only" in msg.lower() or "weights_only" in msg.lower()):
            raise ValueError(
                "checkpoint contains a pickled nn.Module; re-save state_dict or pass --unsafe-pickle if trusted."
            ) from exc
        raise
    try:
        extra_cfg: Dict[str, Any] = json.loads(config_json) if config_json else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid --config JSON: {exc.msg}.") from exc

    if isinstance(obj, nn.Module):
        model = obj
    elif isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], nn.Module):
            model = obj["model"]
        else:
            state = obj.get("state_dict", obj)
            cfg = dict(obj.get("config", {}))
            cfg.update(extra_cfg)
            eff_arch = obj.get("arch", arch) if arch == "auto" else arch
            if eff_arch == "auto":
                raise ValueError(
                    "Checkpoint is a state_dict without 'arch' metadata; pass --arch and --config."
                )
            try:
                model = _build_model(eff_arch, cfg)
            except TypeError as exc:
                raise ValueError(
                    f"Failed to construct --arch {eff_arch!r} from config {cfg!r}: {exc}. "
                    "Pass --config '<json>' with the model constructor kwargs."
                ) from exc
            model.load_state_dict(state)
    else:
        raise ValueError(f"Unsupported checkpoint object type: {type(obj).__name__}.")

    if device != "auto":
        model = model.to(device)
    model.eval()
    return model


class _AnchoredTransformerWrapper(nn.Module):
    """Wraps SmallTransformer/SmallCharGPT with exact input-anchored projection for --fast."""

    def __init__(self, base: SmallTransformer, seq_len: int) -> None:
        super().__init__()
        self.base = base
        self.seq_len = int(seq_len)

    def forward(self, z_std: torch.Tensor) -> torch.Tensor:
        e = self.base.token_embed.weight
        v_sz = float(max(e.shape[0], 1))
        h0 = torch.matmul(z_std, e) / (v_sz ** 0.5)
        if self.base.pos_embed is not None:
            pos = torch.arange(z_std.shape[1], device=z_std.device)
            h0 = h0 + self.base.pos_embed(pos).unsqueeze(0)
        return self.base.forward_embeddings(h0, add_pos_embed=False)


def _infer_input_shape(model: nn.Module, seq_len: int) -> Any:
    if isinstance(model, SmallViT):
        return (model.in_chans, model.img_size, model.img_size)
    if isinstance(model, (SmallTransformer, SmallCharGPT)):
        return (seq_len, model.d_model)
    if isinstance(model, SmallResMLP):
        return model.d_in
    if isinstance(model, SmallMLP):
        return model.dims[0]
    for m in model.modules():
        if isinstance(m, nn.Linear):
            return m.in_features
    raise ValueError(f"Cannot infer input shape for {type(model).__name__}.")


def _print_kv_table(title: str, data: Dict[str, Any], keys: Sequence[str]) -> None:
    print(title)
    print("-" * len(title))
    for k in keys:
        if k in data:
            val = data[k]
            if isinstance(val, float):
                print(f"  {k:<30s}: {val:.6g}")
            else:
                print(f"  {k:<30s}: {val}")


def _cmd_diagnose(args: argparse.Namespace) -> int:
    model = _load_model(
        args.ckpt, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle)
    )
    if args.lora:
        res = diagnose_lora_model(model)
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            _print_kv_table(
                "LoRA Adapter Diagnostics (GL(r)-Invariant)",
                res,
                [
                    "n_adapters",
                    "kappa2_mean",
                    "kappa2_max",
                    "delta_kappa2_null_mean",
                    "PR_ratio_mean",
                    "erank_mean",
                    "K_ent_max",
                    "norm_ratio_mean",
                    "spectral_ratio_mean",
                    "cos_base_mean",
                    "Z_base_mean",
                    "Z_base_min",
                    "lora_cross_Z_comp_mean",
                ],
            )
        return 0

    if args.fast:
        if isinstance(model, SmallTransformer):
            # Exact input-anchored wrapper so token_embed & pos_embed participate in --fast!
            fast_mod: nn.Module = _AnchoredTransformerWrapper(model, args.seq_len)
            inp_shape: Any = (args.seq_len, model.vocab_size)
        else:
            fast_mod = model
            inp_shape = _infer_input_shape(model, args.seq_len)
        res = fast_vjp_m4_bending(
            fast_mod,
            d_in=inp_shape,
            n_probes=args.n_probes,
            n_vjp_dirs=args.n_vjp_dirs,
            seed=args.seed,
            device=args.device,
        )
    elif isinstance(model, SmallViT):
        res = diagnose_transformer(
            model,
            seq_len=model.n_patches,
            n_probes=min(args.n_probes, 256),
            n_rot=args.n_rot,
            seed=args.seed,
            compute_m4=(not args.no_m4),
            device=args.device,
        )
        res["architecture"] = "vit"
    elif isinstance(model, SmallTransformer):
        res = diagnose_transformer(
            model,
            seq_len=args.seq_len,
            n_probes=min(args.n_probes, 256),
            n_rot=args.n_rot,
            seed=args.seed,
            compute_m4=(not args.no_m4),
            device=args.device,
        )
        if isinstance(model, SmallCharGPT):
            res["architecture"] = "chargpt"
    elif isinstance(model, SmallResMLP):
        res = diagnose_resmlp(
            model,
            n_probes=args.n_probes,
            n_rot=args.n_rot,
            seed=args.seed,
            compute_m4=(not args.no_m4),
            device=args.device,
        )
    else:
        res = diagnose_model(
            model,
            n_probes=args.n_probes,
            n_rot=args.n_rot,
            seed=args.seed,
            compute_m4=(not args.no_m4),
            device=args.device,
        )

    if args.json:
        print(json.dumps(res, indent=2, allow_nan=False))
    else:
        summary_keys = [
            "architecture",
            "S_struct",
            "S_struct_status",
            "m1_kappa2_mean",
            "m1_PR_ratio_mean",
            "m2_K_ent_max",
            "m2_K_Gram_mean",
            "m3_Z_align_min",
            "m3_Z_align_max",
            "m3_Z_comp_min",
            "m3_Z_comp_max",
            "m4_F_NL",
            "m4_dirichlet_wh",
            "m4_E_bend",
            "m4_r_bend",
            "F_NL",
            "dirichlet_wh",
            "E_bend",
            "r_bend",
            "r_bend_pr",
            "htsr_alpha_hill_mean",
        ]
        _print_kv_table("Small-Matrix Weight Physics Diagnostics", res, summary_keys)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    model_a = _load_model(
        args.ckpt_a, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle)
    )
    model_b = _load_model(
        args.ckpt_b, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle)
    )

    if args.lora:
        res = compute_lora_concept_overlap(model_a, model_b)
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            _print_kv_table(
                "LoRA Concept Overlap (GL(r)-Invariant)",
                res,
                [
                    "n_adapters",
                    "C_LoRA_mean",
                    "C_LoRA_global",
                    "C_LoRA_subspace_mean",
                    "Z_LoRA_subspace_mean",
                    "C_LoRA_per_layer",
                ],
            )
        return 0

    if args.method == "probe-cka":
        disc_flag = (not args.continuous_tokens) if args.continuous_tokens else None
        out = compute_probe_cka_overlap(
            model_a,
            model_b,
            n_null=args.n_null,
            seed=args.seed,
            discrete_tokens=disc_flag,
            device=args.device,
        )
    elif args.method == "pullback":
        use_discrete = (not isinstance(model_a, SmallViT)) and (not args.continuous_tokens)
        out = compute_transformer_pullback_overlap(
            model_a,
            model_b,
            discrete_tokens=use_discrete,
            n_null=args.n_null,
            seed=args.seed,
        )
    else:
        if isinstance(model_a, (SmallTransformer, SmallViT)):
            ov = compute_component_overlap_transformer(model_a, model_b, seed=args.seed)
        elif isinstance(model_a, SmallResMLP):
            ov = compute_component_overlap_resmlp(model_a, model_b, seed=args.seed)
        else:
            ov = compute_concept_core_overlap(model_a, model_b, seed=args.seed)

        null = compute_self_contained_overlap_null(
            model_a, model_b, n_null=args.n_null, seed=args.seed, n_restarts=4
        )
        pred = predict_optimal_reset_layer(
            ov["C_core_per_layer"],
            null_mean_per_layer=null["null_mean_per_layer"],
            null_std_per_layer=null["null_std_per_layer"],
        )
        out = {
            "C_core_per_layer": ov["C_core_per_layer"],
            "C_core_mean": ov["C_core_mean"],
            "null_mode": null["null_mode"],
            "null_mean_per_layer": null["null_mean_per_layer"],
            "null_std_per_layer": null["null_std_per_layer"],
            "z_core_per_layer": pred["z_core_per_layer"],
            "k_star_pred": pred["k_star_pred"],
            "k_star_cliff": pred["k_star_cliff"],
            "method": pred["method"],
        }
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        _print_kv_table(
            "Concept-Core Transferability Gate (Z_core)",
            out,
            [
                "null_mode",
                "C_core_mean",
                "C_core_per_layer",
                "null_mean_per_layer",
                "z_core_per_layer",
                "k_star_pred",
                "k_star_cliff",
                "method",
            ],
        )
    return 0


def _cmd_instantiate(args: argparse.Namespace) -> int:
    q_spec = select_onebit_quotient(args.noise_geometry)
    out: Dict[str, Any] = {
        "onebit_spec": q_spec,
        "d_in": int(args.d_in),
        "r": int(args.r),
        "d_hid": int(args.d_hid),
        "mode": args.mode,
    }
    if args.build_core:
        u0 = sample_orthonormal_basis(args.r, args.d_in, seed=args.seed)
        built = build_geometry_core(
            u0, mode=args.mode, d_hid=args.d_hid, seed=args.seed, target_norm=args.target_norm
        )
        cone = compute_cone_metrics(built["W_core"], u0, n_z=args.n_z, seed=args.seed)
        out["core"] = {
            "w_core_shape": list(built["W_core"].shape),
            "n_nonzero_rows": int(built["n_nonzero_rows"]),
            "fro_norm": float(built["fro_norm"]),
            "kappa2_sub": float(cone["kappa2_sub"]),
            "mu_dead": float(cone["mu_dead"]),
            "cone_aperture": float(cone["cone_aperture"]),
            "delta_cone": float(cone["delta_cone"]),
        }
        if args.out:
            torch.save(
                {
                    "U0": torch.tensor(u0, dtype=torch.float64),
                    "W_core": torch.tensor(built["W_core"], dtype=torch.float64),
                    "metadata": to_json_safe(out),
                },
                args.out,
            )
            out["saved_to"] = str(args.out)

    safe = to_json_safe(out)
    if args.json:
        print(json.dumps(safe, indent=2, allow_nan=False))
    else:
        flat: Dict[str, Any] = {
            "noise_geometry": q_spec["noise_geometry"],
            "quotient": q_spec["quotient"],
            "symmetry_group": q_spec["symmetry_group"],
            "symmetry_center": q_spec["symmetry_center"],
            "feasible": q_spec["feasible"],
            "loss_hint": q_spec["loss_hint"],
        }
        if "core" in safe:
            flat.update(safe["core"])
        if "saved_to" in safe:
            flat["saved_to"] = safe["saved_to"]
        _print_kv_table(
            "Symmetry-Center Matching Law & Instantiation Core",
            flat,
            list(flat.keys()),
        )
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    if len(args.ckpts) < 2:
        raise ValueError("extract requires at least 2 checkpoints via --ckpts.")
    models = [
        _load_model(p, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle))
        for p in args.ckpts
    ]
    method = args.method.lower()
    if method == "auto":
        method = "proj-mean" if len(models) >= 3 else "spec-gram"
    if method == "proj-mean":
        ext = grassmann_proj_mean(
            models, r_out=args.r_out, n_null=args.n_null, seed=args.seed
        )
        method_used = "grassmann_proj_mean"
    else:
        ext = grassmann_spec_gram(
            models, r_out=args.r_out, n_null=args.n_null, seed=args.seed
        )
        method_used = "grassmann_spec_gram"

    out: Dict[str, Any] = {
        "method": method_used,
        "n_models": len(models),
        "r_hat": int(ext["r_hat"]),
        "r_used": int(ext["r_used"]),
        "spectral_cliff": float(ext["spectral_cliff"]),
        "u_hat_shape": list(ext["U0_hat"].shape),
        "top_evals": [float(v) for v in ext["evals"][: min(10, len(ext["evals"]))]],
    }
    if args.localize:
        arch_loc = "transformer" if isinstance(models[0], SmallTransformer) else (
            "resmlp" if isinstance(models[0], SmallResMLP) else "mlp"
        )
        loc = pr_cond_repcore_localize(
            models[0], models[1], arch=arch_loc, n_probes=args.n_probes, n_null=min(args.n_null, 24), seed=args.seed
        )
        out["localization"] = to_json_safe(loc)
    if args.out:
        save_payload = {
            "U_hat": torch.tensor(ext["U0_hat"], dtype=torch.float64),
            "evals": torch.tensor(ext["evals"], dtype=torch.float64),
            "metadata": out,
        }
        torch.save(save_payload, args.out)
        out["saved_to"] = str(args.out)

    safe = to_json_safe(out)
    if args.json:
        print(json.dumps(safe, indent=2, allow_nan=False))
    else:
        _print_kv_table(
            "Post-Hoc Concept Extraction (GrassmannCore)",
            safe,
            ["method", "n_models", "r_hat", "r_used", "spectral_cliff", "u_hat_shape", "saved_to"],
        )
    return 0


def _cmd_compose(args: argparse.Namespace) -> int:
    if len(args.ckpts) < 2:
        raise ValueError("compose requires at least 2 checkpoints via --ckpts.")
    models = [
        _load_model(p, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle))
        for p in args.ckpts
    ]
    w1_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []
    for m in models:
        ws, _, _, _ = extract_sequential_linear_chain(m)
        w1 = ws[0].detach().cpu().to(torch.float64).numpy()
        w1_list.append(w1)
        _, _, vt = np.linalg.svd(w1, full_matrices=False)
        r_m = args.r if args.r is not None else max(1, min(min(w1.shape), int(np.ceil(participation_ratio(w1)))))
        u_list.append(vt[:r_m].copy())

    d_out = args.d_out if args.d_out is not None else int(w1_list[0].shape[0])
    mode = args.mode.lower()
    if mode == "direct_sum_2r":
        comp = compose_direct_sum_2r(u_list, d_out=d_out, seed=args.seed, return_info=True)
    elif mode == "direct_sum_r":
        comp = compose_direct_sum_r(u_list, d_out=d_out, seed=args.seed, return_info=True)
    elif mode == "etf":
        comp = compose_grassmann_etf(u_list, d_out=d_out, n_iters=args.n_iters, seed=args.seed)
    elif mode == "iso_c":
        comp = compose_iso_c(w1_list, return_info=True)
    elif mode == "rand_ortho":
        comp = compose_rand_ortho(u_list, d_out=d_out, seed=args.seed, return_info=True)
    else:
        raise ValueError(f"Unsupported compose mode {args.mode!r}.")

    w_comp = comp["W_comp"]
    out: Dict[str, Any] = {
        "mode": mode,
        "n_models": len(models),
        "w_comp_shape": list(w_comp.shape),
        "kappa2": float(comp.get("kappa2", spectral_kappa2(w_comp))),
        "rho_lin": comp.get("rho_lin"),
        "rho_relu": comp.get("rho_relu"),
        "welch_bound": comp.get("welch_bound"),
        "max_interf": comp.get("max_interf"),
        "mean_interf": comp.get("mean_interf"),
    }
    if args.out:
        torch.save(
            {"W_comp": torch.tensor(w_comp, dtype=torch.float64), "metadata": to_json_safe(out)},
            args.out,
        )
        out["saved_to"] = str(args.out)

    safe = to_json_safe(out)
    if args.json:
        print(json.dumps(safe, indent=2, allow_nan=False))
    else:
        _print_kv_table(
            "Zero-Retraining Multi-Concept Composition",
            safe,
            ["mode", "n_models", "w_comp_shape", "kappa2", "rho_lin", "welch_bound", "max_interf", "saved_to"],
        )
    return 0


def _cmd_program(args: argparse.Namespace) -> int:
    if len(args.ckpts) < 1:
        raise ValueError("program requires at least 1 checkpoint via --ckpts.")
    models = [
        _load_model(p, args.arch, args.config, args.device, unsafe_pickle=bool(args.unsafe_pickle))
        for p in args.ckpts
    ]
    prog = compile_program(
        models=models,
        compile_mode=args.mode,
        noise_geometry=args.noise_geometry,
        r_concept=args.r_concept,
        depth_k=args.depth_k,
        residual_rank=args.residual_rank,
        aligned=(not args.unaligned),
        extraction_mode=args.extraction_mode,
        d_out=args.d_out,
        diagnose=(not args.no_diagnose),
        localize=(not args.no_localize),
        n_probes=args.n_probes,
        n_null=args.n_null,
        n_z=args.n_z,
        seed=args.seed,
    )
    summary = prog.to_dict()
    if args.out:
        payload: Dict[str, Any] = {
            "summary": summary,
            "U_hat": torch.tensor(prog.core.U_hat, dtype=torch.float64),
            "W_core": torch.tensor(prog.core.W_core, dtype=torch.float64),
        }
        if prog.model is not None:
            payload["state_dict"] = prog.model.state_dict()
        torch.save(payload, args.out)
        summary["saved_to"] = str(args.out)

    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        flat = {
            "compile_mode": summary["compile_mode"],
            "noise_geometry": summary["noise_geometry"],
            "core_geometry": summary["core"]["geometry"],
            "core_rank": summary["core"]["rank"],
            "core_kappa2": summary["core"]["kappa2"],
            "core_mu_dead": summary["core"]["mu_dead"],
            "core_depth_k": summary["core"]["depth_k"],
            "has_scratchpad": summary["scratchpad"] is not None,
            "saved_to": summary.get("saved_to"),
        }
        _print_kv_table(
            "Unified Concept Program",
            flat,
            [
                "compile_mode",
                "noise_geometry",
                "core_geometry",
                "core_rank",
                "core_kappa2",
                "core_mu_dead",
                "core_depth_k",
                "has_scratchpad",
                "saved_to",
            ],
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    res = benchmark_scalability(
        widths=args.widths,
        device=args.device,
        n_probes=args.n_probes,
        n_vjp_dirs=args.n_vjp_dirs,
        hutch_probes=args.hutch_probes,
        d_out=args.d_out,
        dtype=args.dtype,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(res, indent=2, allow_nan=False))
    else:
        print(f"Scalability Benchmark | device={res['device']} | dtype={res['dtype']}")
        print(f"{'width':>6s} | {'k2_method':>10s} | {'k2_ms':>8s} | {'k2_err':>8s} | {'m4_ms':>8s} | {'r_pr':>7s} | {'MB':>7s}")
        print("-" * 70)
        for r in res["results"]:
            err_s = "-" if r["kappa2_hutchpp_rel_err"] is None else f"{r['kappa2_hutchpp_rel_err']:.4f}"
            rpr_s = "-" if r["m4_r_bend_pr"] is None else f"{r['m4_r_bend_pr']:.2f}"
            mb_s = "-" if r["peak_cuda_mb"] is None else f"{r['peak_cuda_mb']:.1f}"
            print(
                f"{r['width']:>6d} | {r['kappa2_method']:>10s} | {r['kappa2_ms']:>8.2f} | "
                f"{err_s:>8s} | {r['m4_ms']:>8.2f} | {rpr_s:>7s} | {mb_s:>7s}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="small-matrix-rmt",
        description="Gauge-invariant, data-free weight diagnostics for small neural networks.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diag = sub.add_parser("diagnose", help="Diagnose a saved PyTorch checkpoint.")
    p_diag.add_argument("--ckpt", required=True, help="Path to saved PyTorch checkpoint (.pt/.pth).")
    p_diag.add_argument("--arch", default="auto", choices=["auto", "mlp", "resmlp", "transformer", "vit", "chargpt"])
    p_diag.add_argument("--config", default=None, help="Optional JSON string of model constructor kwargs.")
    p_diag.add_argument("--device", default="auto", help="auto, cpu, or cuda.")
    p_diag.add_argument("--seq-len", type=int, default=8, help="Probe sequence length for Transformers/CharGPT.")
    p_diag.add_argument("--n-probes", type=int, default=512, help="Number of Gaussian probe inputs.")
    p_diag.add_argument("--n-rot", type=int, default=16, help="Haar O(d_l) rotations for MLP diagnostics.")
    p_diag.add_argument("--n-vjp-dirs", type=int, default=16, help="VJP directions for --fast mode.")
    p_diag.add_argument("--no-m4", action="store_true", help="Skip M4 Jacobian bending computation.")
    p_diag.add_argument("--fast", action="store_true", help="Use O(M d^2) batched VJP bending estimator.")
    p_diag.add_argument("--lora", action="store_true", help="Diagnose attached LoRA adapters instead.")
    p_diag.add_argument(
        "--unsafe-pickle",
        action="store_true",
        help="Allow torch.load(weights_only=False) for pickled nn.Module checkpoints (TRUSTED FILES ONLY!).",
    )
    p_diag.add_argument("--seed", type=int, default=0)
    p_diag.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_diag.set_defaults(func=_cmd_diagnose)

    p_cmp = sub.add_parser("compare", help="Compare two checkpoints via Z_core gate or C_LoRA.")
    p_cmp.add_argument("--ckpt-a", required=True, help="First checkpoint path.")
    p_cmp.add_argument("--ckpt-b", required=True, help="Second checkpoint path.")
    p_cmp.add_argument("--arch", default="auto", choices=["auto", "mlp", "resmlp", "transformer", "vit", "chargpt"])
    p_cmp.add_argument("--config", default=None, help="Optional JSON string of model constructor kwargs.")
    p_cmp.add_argument("--device", default="auto")
    p_cmp.add_argument("--n-null", type=int, default=8, help="Number of Proposition-4 self-contained null draws.")
    p_cmp.add_argument("--method", default="weight", choices=["weight", "probe-cka", "pullback"], help="Overlap gate method.")
    p_cmp.add_argument("--continuous-tokens", action="store_true", help="Use continuous Haar-O(d) null instead of discrete token permutations.")
    p_cmp.add_argument("--lora", action="store_true", help="Compare attached LoRA adapters via C_LoRA.")
    p_cmp.add_argument(
        "--unsafe-pickle",
        action="store_true",
        help="Allow torch.load(weights_only=False) for pickled nn.Module checkpoints (TRUSTED FILES ONLY!).",
    )
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_inst = sub.add_parser("instantiate", help="Select symmetry-matched 1-bit quotient and optionally build a core.")
    p_inst.add_argument("--noise-geometry", required=True, help="Noise geometry name or alias (e.g. R2H_Mult, Shift_c1.5, PhaseRot_SO2).")
    p_inst.add_argument("--d-in", type=int, default=32)
    p_inst.add_argument("--r", type=int, default=4)
    p_inst.add_argument("--d-hid", type=int, default=32)
    p_inst.add_argument("--mode", default="ETF", choices=list(GEOMETRY_MODES))
    p_inst.add_argument("--target-norm", default="kaiming")
    p_inst.add_argument("--n-z", type=int, default=1024)
    p_inst.add_argument("--no-build-core", dest="build_core", action="store_false")
    p_inst.set_defaults(build_core=True)
    p_inst.add_argument("--out", default=None, help="Optional output path to save generated core tensors (.pt).")
    p_inst.add_argument("--seed", type=int, default=0)
    p_inst.add_argument("--json", action="store_true")
    p_inst.set_defaults(func=_cmd_instantiate)

    p_ext = sub.add_parser("extract", help="Extract shared concept basis U_hat across checkpoints.")
    p_ext.add_argument("--ckpts", nargs="+", required=True, help="Two or more PyTorch checkpoint paths.")
    p_ext.add_argument("--arch", default="auto", choices=["auto", "mlp", "resmlp", "transformer", "vit", "chargpt"])
    p_ext.add_argument("--config", default=None, help="Optional JSON string of model constructor kwargs.")
    p_ext.add_argument("--method", default="auto", choices=["auto", "proj-mean", "spec-gram"])
    p_ext.add_argument("--r-out", type=int, default=None, help="Optional fixed output subspace rank.")
    p_ext.add_argument("--n-null", type=int, default=32)
    p_ext.add_argument("--n-probes", type=int, default=512)
    p_ext.add_argument("--localize", action="store_true", help="Also run PR-CondRepCore depth localization.")
    p_ext.add_argument("--out", default=None, help="Optional output path to save extracted tensors (.pt).")
    p_ext.add_argument("--device", default="auto")
    p_ext.add_argument("--unsafe-pickle", action="store_true", help="Allow torch.load(weights_only=False) (TRUSTED FILES ONLY!).")
    p_ext.add_argument("--seed", type=int, default=0)
    p_ext.add_argument("--json", action="store_true")
    p_ext.set_defaults(func=_cmd_extract)

    p_comp = sub.add_parser("compose", help="Compose multiple concept checkpoints into one Layer-1 matrix.")
    p_comp.add_argument("--ckpts", nargs="+", required=True, help="Two or more PyTorch checkpoint paths.")
    p_comp.add_argument("--arch", default="auto", choices=["auto", "mlp", "resmlp", "transformer", "vit", "chargpt"])
    p_comp.add_argument("--config", default=None, help="Optional JSON string of model constructor kwargs.")
    p_comp.add_argument("--mode", default="etf", choices=["direct_sum_2r", "direct_sum_r", "etf", "iso_c", "rand_ortho"])
    p_comp.add_argument("--r", type=int, default=None, help="Per-concept subspace rank (auto PR if omitted).")
    p_comp.add_argument("--d-out", type=int, default=None, help="Target Layer-1 row width.")
    p_comp.add_argument("--n-iters", type=int, default=200, help="Iterations for ETF alternating projection.")
    p_comp.add_argument("--out", default=None, help="Optional output path to save composed matrix (.pt).")
    p_comp.add_argument("--device", default="auto")
    p_comp.add_argument("--unsafe-pickle", action="store_true", help="Allow torch.load(weights_only=False) (TRUSTED FILES ONLY!).")
    p_comp.add_argument("--seed", type=int, default=0)
    p_comp.add_argument("--json", action="store_true")
    p_comp.set_defaults(func=_cmd_compose)

    p_prog = sub.add_parser("program", help="Compile a unified ConceptProgram from checkpoint(s).")
    p_prog.add_argument("--ckpts", nargs="+", required=True, help="One or more PyTorch checkpoint paths.")
    p_prog.add_argument("--arch", default="auto", choices=["auto", "mlp", "resmlp", "transformer", "vit", "chargpt"])
    p_prog.add_argument("--config", default=None, help="Optional JSON string of model constructor kwargs.")
    p_prog.add_argument("--mode", default="outline_scratchpad", choices=["etf", "proj", "direct_sum", "etf_comp", "outline_scratchpad"])
    p_prog.add_argument("--noise-geometry", default=None, help="Noise geometry for Symmetry-Center Matching Law.")
    p_prog.add_argument("--r-concept", type=int, default=None)
    p_prog.add_argument("--depth-k", type=int, default=None)
    p_prog.add_argument("--residual-rank", type=int, default=None)
    p_prog.add_argument("--unaligned", action="store_true", help="Disable ETF coordinate alignment (ablation).")
    p_prog.add_argument("--extraction-mode", default="auto", choices=["auto", "proj_mean", "spec_gram"])
    p_prog.add_argument("--d-out", type=int, default=None)
    p_prog.add_argument("--no-diagnose", action="store_true")
    p_prog.add_argument("--no-localize", action="store_true")
    p_prog.add_argument("--n-probes", type=int, default=256)
    p_prog.add_argument("--n-null", type=int, default=12)
    p_prog.add_argument("--n-z", type=int, default=1024)
    p_prog.add_argument("--out", default=None, help="Optional output path to save program artifact (.pt).")
    p_prog.add_argument("--device", default="auto")
    p_prog.add_argument("--unsafe-pickle", action="store_true", help="Allow torch.load(weights_only=False) (TRUSTED FILES ONLY!).")
    p_prog.add_argument("--seed", type=int, default=0)
    p_prog.add_argument("--json", action="store_true")
    p_prog.set_defaults(func=_cmd_program)

    p_bench = sub.add_parser("benchmark", help="Benchmark O(M d^2) scalability across widths.")
    p_bench.add_argument("--widths", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--d-out", type=int, default=1, help="Output dimension (> n_vjp_dirs exercises Stiefel projection).")
    p_bench.add_argument("--n-probes", type=int, default=256)
    p_bench.add_argument("--n-vjp-dirs", type=int, default=16)
    p_bench.add_argument("--hutch-probes", type=int, default=64)
    p_bench.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (pickle.UnpicklingError, FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        msg = str(exc)
        if isinstance(exc, pickle.UnpicklingError):
            msg = "checkpoint contains a pickled nn.Module; re-save state_dict or pass --unsafe-pickle if trusted."
        elif isinstance(exc, json.JSONDecodeError):
            msg = f"invalid JSON argument: {exc.msg}."
        print(f"Error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
