"""ACE-Step Custom Pipeline — Hardware-tuned Flow-Matching Music Synthesis & ODE Solver Suite."""

from __future__ import annotations

import os
import sys

# Enforce AMD Ryzen 7 7435HS (8 physical cores) and RTX 4060 8GB CUDA allocator settings
# before PyTorch / MKL / OpenMP initialize thread pools or CUDA arenas.
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
if sys.platform != "win32":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "1.0.0"
__license__ = "MIT"
