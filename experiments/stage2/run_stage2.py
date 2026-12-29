"""Sequential runner for the Stage 2 baseline experiment suite (P1-P6d).

Runs the four self-contained baseline experiments strictly sequentially on CUDA:
  1. run_exp21_bottleneck.py         (P2: 1-bit narrow-bottleneck bifurcation)
  2. run_exp22_superposition.py      (P1: superposition load/HTSR; P3: distillation)
  3. run_exp23_blind_audit.py        (P4: surgical gauge/arrangement; P5a/P5b: blind pool)
  4. run_exp24_concept_extraction.py (P6a-P6d: concept extraction & dynamic path reuse)

Raw per-experiment outputs are written to ``results/stage2/``.
Pass ``--check`` to verify syntax and imports without starting GPU training.
"""

from __future__ import annotations

import importlib.util
import os
import py_compile
import subprocess
import sys
import time
from typing import Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE2_SCRIPTS = (
    "run_exp21_bottleneck.py",
    "run_exp22_superposition.py",
    "run_exp23_blind_audit.py",
    "run_exp24_concept_extraction.py",
)


def check_only() -> None:
    """Verify py_compile and importability of all Stage 2 scripts (no GPU run)."""
    for name in STAGE2_SCRIPTS:
        path = os.path.join(SCRIPT_DIR, name)
        py_compile.compile(path, doraise=True)
        spec = importlib.util.spec_from_file_location(os.path.splitext(name)[0], path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not create module spec for {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        print(f"OK (compile + import): {name} -> OUT_PATH={getattr(mod, 'OUT_PATH', None)}")


def run_all() -> Dict[str, float]:
    elapsed: Dict[str, float] = {}
    for name in STAGE2_SCRIPTS:
        path = os.path.join(SCRIPT_DIR, name)
        t0 = time.time()
        print(f"\n==================== Running stage2/{name} ====================", flush=True)
        proc = subprocess.run([sys.executable, "-u", path], check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"stage2/{name} exited with code {proc.returncode}")
        dt = time.time() - t0
        elapsed[name] = dt
        print(f"==================== Finished stage2/{name} in {dt:.1f}s ====================", flush=True)
    return elapsed


def main() -> None:
    if "--check" in sys.argv:
        check_only()
        return
    elapsed = run_all()
    print("Stage 2 suite completed:", {k: f"{v:.1f}s" for k, v in elapsed.items()})


if __name__ == "__main__":
    main()
