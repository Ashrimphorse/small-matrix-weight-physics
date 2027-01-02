"""Zero-dependency pure-NumPy statistical inference and FP64 runtime verification.

Strictly depends on Python stdlib + ``numpy`` only (zero ``torch``, zero ``scipy``).
"""

from .fp64_verify import (
    NumpyFP64MLP,
    NumpyFP64RecurrentTrunk,
    verify_streaming_fp64_equivalence,
)
from .pure_stats import (
    exact_signed_auroc,
    mann_whitney_u,
    reg_incomplete_beta,
    student_t_test,
)

__all__ = [
    "reg_incomplete_beta",
    "student_t_test",
    "mann_whitney_u",
    "exact_signed_auroc",
    "NumpyFP64MLP",
    "NumpyFP64RecurrentTrunk",
    "verify_streaming_fp64_equivalence",
]
