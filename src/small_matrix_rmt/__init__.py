"""small_matrix_rmt: Gauge-invariant, data-free small-matrix weight physics.

Public API for:
  - Architecture-matched gauge canonicalization & surgical perturbations (``gauge``)
  - Data-free M1-M4 diagnostics, HTSR baselines & continuous fusion score (``metrics``)
  - Concept-core overlap, data-free k* prediction & Layer-k reset (``concept``)
  - Clean PyTorch model adapters & extractors (``adapters``)
"""

from .adapters import (
    HOMOGENEOUS_ACTIVATIONS,
    SMOOTH_ACTIVATIONS,
    SUPPORTED_ACTIVATIONS,
    PreRMSNormResBlock,
    PreRMSNormTransformerBlock,
    RMSNorm,
    SmallMLP,
    SmallResMLP,
    SmallTransformer,
    extract_resmlp_blocks,
    extract_sequential_linear_chain,
    extract_transformer_blocks,
)
from .concept import (
    apply_layer_k_reset,
    compute_component_overlap_resmlp,
    compute_component_overlap_transformer,
    compute_concept_core_overlap,
    compute_self_contained_overlap_null,
    predict_optimal_reset_layer,
)
from .gauge import (
    align_networks_gauge,
    apply_attention_broken_permutation,
    apply_attention_head_gl_gauge,
    apply_attention_head_permutation,
    apply_full_gauge_transform,
    apply_one_sided_permutation,
    apply_paired_orthogonal_rotation,
    apply_residual_block_permutation,
    canonical_balance_attention_head,
    canonical_balance_mlp,
    canonical_balance_resmlp,
    canonical_balance_transformer,
)
from .metrics import (
    cho_saul_f_nl_null,
    compute_continuous_structural_score,
    compute_htsr_baselines,
    compute_m1_spectral_dispersion,
    compute_m2_frame_coherence,
    compute_composition_alignment,
    compute_m3_cross_layer_alignment,
    compute_m4_module,
    compute_m4_nonlinear_folding,
    compute_matrix_htsr_baselines,
    compute_matrix_m1,
    compute_matrix_m2,
    compute_table2_structural_score,
    diagnose_mlp,
    diagnose_model,
    diagnose_resmlp,
    diagnose_transformer,
    exact_qap_moments,
    get_balanced_gaussian_null,
    k_ent_raw_null,
    k_gram_null,
    legacy_table2_score,
    wishart_kappa2_null,
)

__version__ = "0.1.1"

__all__ = [
    "__version__",
    # adapters
    "HOMOGENEOUS_ACTIVATIONS",
    "SMOOTH_ACTIVATIONS",
    "SUPPORTED_ACTIVATIONS",
    "RMSNorm",
    "SmallMLP",
    "PreRMSNormResBlock",
    "SmallResMLP",
    "PreRMSNormTransformerBlock",
    "SmallTransformer",
    "extract_sequential_linear_chain",
    "extract_resmlp_blocks",
    "extract_transformer_blocks",
    # gauge
    "canonical_balance_mlp",
    "canonical_balance_resmlp",
    "canonical_balance_attention_head",
    "canonical_balance_transformer",
    "apply_full_gauge_transform",
    "apply_one_sided_permutation",
    "apply_paired_orthogonal_rotation",
    "apply_residual_block_permutation",
    "apply_attention_head_gl_gauge",
    "apply_attention_head_permutation",
    "apply_attention_broken_permutation",
    "align_networks_gauge",
    # metrics
    "get_balanced_gaussian_null",
    "wishart_kappa2_null",
    "k_gram_null",
    "k_ent_raw_null",
    "cho_saul_f_nl_null",
    "exact_qap_moments",
    "compute_matrix_m1",
    "compute_m1_spectral_dispersion",
    "compute_matrix_m2",
    "compute_m2_frame_coherence",
    "compute_composition_alignment",
    "compute_m3_cross_layer_alignment",
    "compute_m4_nonlinear_folding",
    "compute_m4_module",
    "compute_matrix_htsr_baselines",
    "compute_htsr_baselines",
    "legacy_table2_score",
    "compute_table2_structural_score",
    "compute_continuous_structural_score",
    "diagnose_mlp",
    "diagnose_resmlp",
    "diagnose_transformer",
    "diagnose_model",
    # concept
    "compute_concept_core_overlap",
    "compute_component_overlap_resmlp",
    "compute_component_overlap_transformer",
    "compute_self_contained_overlap_null",
    "predict_optimal_reset_layer",
    "apply_layer_k_reset",
]
