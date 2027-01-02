"""small_matrix_rmt: Unified Concept Weight Physics (v1.1.0).

Uses PEP 562 lazy module/symbol resolution so importing ``small_matrix_rmt.runtime``
loads strictly Python stdlib + ``numpy`` (zero ``torch``, zero ``scipy``), while
preserving 100% backward compatibility for every top-level symbol in ``__all__``.

Subpackages:
  - ``small_matrix_rmt.diagnostics``:   Gauge-invariant, data-free weight diagnostics,
    LoRA GL(r) diagnostics, concept-core overlap & O(M d^2) scalability engine
    (also directly accessible at ``small_matrix_rmt.{adapters,gauge,metrics,concept,lora,scalability}``).
  - ``small_matrix_rmt.extraction``:    Post-hoc GrassmannCore / RepCore extraction,
    zero-diagonal Gram gates, PR-CondRepCore depth localization & Welch composition.
  - ``small_matrix_rmt.instantiation``: Forward concept instantiation, 1-bit quotient
    Symmetry-Center Matching Law, geometry cores & round-trip defect metrics.
  - ``small_matrix_rmt.programming``:   Concept-level weight-space programming
    (``ConceptCore``, ``ResidualScratchpad``, ``OutlineScratchpadModel``,
    ``ConceptProgram``, ``compile_program``, ``verify_round_trip``).
  - ``small_matrix_rmt.runtime``:       Zero-dependency pure-NumPy statistical tests
    and FP64 batch/streaming/chunk equivalence verification.
"""

import importlib
from typing import Any, Dict, FrozenSet, List

__version__ = "1.1.0"

_LAZY_SUBMODULES: FrozenSet[str] = frozenset(
    {
        "adapters",
        "gauge",
        "metrics",
        "concept",
        "lora",
        "scalability",
        "diagnostics",
        "extraction",
        "instantiation",
        "programming",
        "runtime",
    }
)

_LAZY_EXPORTS: Dict[str, str] = {
    # adapters
    "HOMOGENEOUS_ACTIVATIONS": "adapters",
    "SMOOTH_ACTIVATIONS": "adapters",
    "SUPPORTED_ACTIVATIONS": "adapters",
    "RMSNorm": "adapters",
    "SmallMLP": "adapters",
    "PreRMSNormResBlock": "adapters",
    "SmallResMLP": "adapters",
    "SmallRecurrentTrunk": "adapters",
    "PreRMSNormTransformerBlock": "adapters",
    "SmallTransformer": "adapters",
    "SmallViT": "adapters",
    "SmallCharGPT": "adapters",
    "extract_sequential_linear_chain": "adapters",
    "extract_resmlp_blocks": "adapters",
    "extract_transformer_blocks": "adapters",
    "extract_nn_transformer_blocks": "adapters",
    "match_all_parameter_norms": "adapters",
    # gauge
    "canonical_balance_mlp": "gauge",
    "canonical_balance_resmlp": "gauge",
    "canonical_balance_attention_head": "gauge",
    "canonical_balance_transformer": "gauge",
    "apply_full_gauge_transform": "gauge",
    "apply_one_sided_permutation": "gauge",
    "apply_paired_orthogonal_rotation": "gauge",
    "apply_residual_block_permutation": "gauge",
    "apply_attention_head_gl_gauge": "gauge",
    "apply_attention_head_permutation": "gauge",
    "apply_attention_broken_permutation": "gauge",
    "align_networks_gauge": "gauge",
    # metrics
    "get_balanced_gaussian_null": "metrics",
    "wishart_kappa2_null": "metrics",
    "k_gram_null": "metrics",
    "k_ent_raw_null": "metrics",
    "cho_saul_f_nl_null": "metrics",
    "exact_qap_moments": "metrics",
    "compute_matrix_m1": "metrics",
    "compute_m1_spectral_dispersion": "metrics",
    "compute_matrix_m2": "metrics",
    "compute_m2_frame_coherence": "metrics",
    "compute_composition_alignment": "metrics",
    "compute_m3_cross_layer_alignment": "metrics",
    "compute_m4_nonlinear_folding": "metrics",
    "compute_m4_module": "metrics",
    "compute_matrix_htsr_baselines": "metrics",
    "compute_htsr_baselines": "metrics",
    "legacy_table2_score": "metrics",
    "compute_table2_structural_score": "metrics",
    "compute_continuous_structural_score": "metrics",
    "diagnose_mlp": "metrics",
    "diagnose_resmlp": "metrics",
    "diagnose_transformer": "metrics",
    "diagnose_model": "metrics",
    "diagnose_recurrent_stability": "metrics",
    "TrainingHealthProbe": "metrics",
    # concept
    "compute_concept_core_overlap": "concept",
    "compute_component_overlap_resmlp": "concept",
    "compute_component_overlap_transformer": "concept",
    "compute_self_contained_overlap_null": "concept",
    "predict_optimal_reset_layer": "concept",
    "apply_layer_k_reset": "concept",
    "compute_active_subspace_procrustes": "concept",
    "compute_transformer_pullback_overlap": "concept",
    "compute_probe_cka_overlap": "concept",
    # lora
    "LoRALinear": "lora",
    "attach_lora_to_model": "lora",
    "extract_lora_pairs": "lora",
    "wishart_product_kappa2_null": "lora",
    "apply_lora_gl_gauge": "lora",
    "canonical_balance_lora": "lora",
    "diagnose_lora_adapter": "lora",
    "diagnose_lora_model": "lora",
    "compute_lora_concept_overlap": "lora",
    # scalability
    "fast_hutchinson_kappa2": "scalability",
    "fast_vjp_m4_bending": "scalability",
    "benchmark_scalability": "scalability",
    # extraction
    "free_prob_bulk_edge": "extraction",
    "participation_ratio": "extraction",
    "gavish_donoho_rank": "extraction",
    "grassmann_proj_mean": "extraction",
    "grassmann_spec_gram": "extraction",
    "compile_proj_core": "extraction",
    "compile_etf_core": "extraction",
    "naive_avg_baseline": "extraction",
    "svd_naive_avg_raw": "extraction",
    "svd_naive_avg_proj": "extraction",
    "align_core_baseline": "extraction",
    "subspace_overlap": "extraction",
    "zero_diag_off_gram_overlap": "extraction",
    "zero_diag_trace_gram_overlap": "extraction",
    "compute_transformer_pullbacks": "extraction",
    "ProjectedTrunkMLP": "extraction",
    "adaptive_probe_sigma": "extraction",
    "repcore_maxvar_cca": "extraction",
    "repcore_proj": "extraction",
    "repcore_distill": "extraction",
    "pr_cond_repcore_localize": "extraction",
    "allocate_family_quotas": "extraction",
    "compose_direct_sum_2r": "extraction",
    "compose_direct_sum_r": "extraction",
    "compose_rotated_ortho_q": "extraction",
    "compose_task_arith": "extraction",
    "chordal_welch_bound": "extraction",
    "theoretical_snr_etf": "extraction",
    "compose_grassmann_etf": "extraction",
    "compose_iso_c": "extraction",
    "compose_rand_ortho": "extraction",
    "compose_naive_ta": "extraction",
    "spectral_kappa2": "extraction",
    "full_tensor_norm_match": "extraction",
    "exact_signed_auroc": "extraction",
    "loso_interior_peak_test": "extraction",
    "stratified_permutation_spearman": "extraction",
    "empirical_joint_bayes": "extraction",
    "to_json_safe": "extraction",
    # instantiation
    "PRIMITIVE1_REGIMES": "instantiation",
    "ZP_AUX_MODES": "instantiation",
    "GEOMETRY_MODES": "instantiation",
    "NOISE_GEOMETRIES": "instantiation",
    "ONEBIT_QUOTIENTS": "instantiation",
    "make_disjoint_splits": "instantiation",
    "helmert_simplex_embedding": "instantiation",
    "sample_orthonormal_basis": "instantiation",
    "generate_primitive1_dataset": "instantiation",
    "rank_norm_transform": "instantiation",
    "adaptive_mad_delta": "instantiation",
    "log_sign_transform": "instantiation",
    "trimmed_mse_loss": "instantiation",
    "huber_loss": "instantiation",
    "generate_zp_split": "instantiation",
    "build_zp_aux_targets": "instantiation",
    "generate_ou_sequence_dataset": "instantiation",
    "exact_kalman_filter_ou": "instantiation",
    "pairwise_rank_1bit_targets": "instantiation",
    "pairwise_rank_1bit_loss": "instantiation",
    "median_sign_1bit_target": "instantiation",
    "angular_sector_1bit_target": "instantiation",
    "cyclic_parity_1bit_target": "instantiation",
    "select_onebit_quotient": "instantiation",
    "CenteredETFBlock": "instantiation",
    "extract_orthogonal_sensitivity": "instantiation",
    "build_geometry_core": "instantiation",
    "compute_cone_metrics": "instantiation",
    "compute_round_trip_defect": "instantiation",
    "subspace_overlap_u0": "instantiation",
    "paired_wilcoxon_two_sided": "instantiation",
    "mann_whitney_two_sided": "instantiation",
    "seed_stratified_perm_spearman": "instantiation",
    "sha256_file": "instantiation",
    "assert_finite_json": "instantiation",
    # programming
    "COMPILE_MODES": "programming",
    "ConceptCore": "programming",
    "LayerResidualBypass": "programming",
    "ResidualScratchpad": "programming",
    "OutlineScratchpadModel": "programming",
    "MultiModelOutlineScratchpad": "programming",
    "ConceptProgram": "programming",
    "compile_outline_scratchpad": "programming",
    "compile_multimodel_outline_scratchpad": "programming",
    "compose_lora_tsv_polar": "programming",
    "compile_program": "programming",
    "procrustes_align_frame": "programming",
    "verify_round_trip": "programming",
    "triple_gate_admit": "programming",
    "distill_to_single_trunk": "programming",
}

__all__ = [
    "__version__",
    "adapters",
    "gauge",
    "metrics",
    "concept",
    "lora",
    "scalability",
    "diagnostics",
    "extraction",
    "instantiation",
    "programming",
    "runtime",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    mod_name = _LAZY_EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(f".{mod_name}", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))
