"""small_matrix_rmt.programming: Concept-level weight-space programming."""

from .operators import (
    COMPILE_MODES,
    ConceptCore,
    ConceptProgram,
    LayerResidualBypass,
    MultiModelOutlineScratchpad,
    OutlineScratchpadModel,
    ResidualScratchpad,
    compile_multimodel_outline_scratchpad,
    compile_outline_scratchpad,
    compile_program,
    compose_lora_tsv_polar,
    distill_to_single_trunk,
    procrustes_align_frame,
    triple_gate_admit,
    verify_round_trip,
)

__all__ = [
    "COMPILE_MODES",
    "ConceptCore",
    "LayerResidualBypass",
    "ResidualScratchpad",
    "OutlineScratchpadModel",
    "MultiModelOutlineScratchpad",
    "ConceptProgram",
    "compile_outline_scratchpad",
    "compile_multimodel_outline_scratchpad",
    "compose_lora_tsv_polar",
    "compile_program",
    "procrustes_align_frame",
    "verify_round_trip",
    # v1.1.0: Theorems U7(c) & U8(c)
    "triple_gate_admit",
    "distill_to_single_trunk",
]
