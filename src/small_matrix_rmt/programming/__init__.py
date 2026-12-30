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
    procrustes_align_frame,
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
]
