"""small_matrix_rmt.instantiation: Forward concept instantiation & 1-bit quotient laws.

Built directly on ``small_matrix_rmt.extraction`` and ``small_matrix_rmt.diagnostics``
with zero compatibility-layer duplication. Includes Bugfix #1 (``n_few=0``), Bugfix #2
(exact ``(sqrt(2), 2 - 1/r)`` zero-row boundary), and Direction A Symmetry-Center
Matching Law operators.
"""

from .operators import (
    GEOMETRY_MODES,
    NOISE_GEOMETRIES,
    ONEBIT_QUOTIENTS,
    PRIMITIVE1_REGIMES,
    ZP_AUX_MODES,
    CenteredETFBlock,
    adaptive_mad_delta,
    angular_sector_1bit_target,
    assert_finite_json,
    build_geometry_core,
    build_zp_aux_targets,
    compute_cone_metrics,
    compute_round_trip_defect,
    cyclic_parity_1bit_target,
    exact_kalman_filter_ou,
    extract_orthogonal_sensitivity,
    generate_ou_sequence_dataset,
    generate_primitive1_dataset,
    generate_zp_split,
    helmert_simplex_embedding,
    huber_loss,
    log_sign_transform,
    make_disjoint_splits,
    mann_whitney_two_sided,
    median_sign_1bit_target,
    paired_wilcoxon_two_sided,
    pairwise_rank_1bit_loss,
    pairwise_rank_1bit_targets,
    rank_norm_transform,
    sample_orthonormal_basis,
    seed_stratified_perm_spearman,
    select_onebit_quotient,
    sha256_file,
    subspace_overlap_u0,
    to_json_safe,
    trimmed_mse_loss,
)

__all__ = [
    # Constants
    "PRIMITIVE1_REGIMES",
    "ZP_AUX_MODES",
    "GEOMETRY_MODES",
    "NOISE_GEOMETRIES",
    "ONEBIT_QUOTIENTS",
    # Primitives I-III & zero-leakage transforms
    "make_disjoint_splits",
    "helmert_simplex_embedding",
    "sample_orthonormal_basis",
    "generate_primitive1_dataset",
    "rank_norm_transform",
    "adaptive_mad_delta",
    "log_sign_transform",
    "trimmed_mse_loss",
    "huber_loss",
    "generate_zp_split",
    "build_zp_aux_targets",
    "generate_ou_sequence_dataset",
    "exact_kalman_filter_ou",
    # Direction A: Symmetry-Center Matching Law
    "pairwise_rank_1bit_targets",
    "pairwise_rank_1bit_loss",
    "median_sign_1bit_target",
    "angular_sector_1bit_target",
    "cyclic_parity_1bit_target",
    "select_onebit_quotient",
    # Geometry cores & reversibility defect metrics
    "build_geometry_core",
    "compute_cone_metrics",
    "compute_round_trip_defect",
    "subspace_overlap_u0",
    # Two-sided non-parametric stats & provenance
    "paired_wilcoxon_two_sided",
    "mann_whitney_two_sided",
    "seed_stratified_perm_spearman",
    "sha256_file",
    "assert_finite_json",
    "to_json_safe",
    # v1.1.0: Theorems U5 & U8(c)
    "CenteredETFBlock",
    "extract_orthogonal_sensitivity",
]
