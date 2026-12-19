"""Stage 3: 6-Stem Separation (`htdemucs_6s`) & Dual-Profile Studio Mastering."""

from src.postprocess.stem_mastering import (
    MASTER_PROFILES,
    STEM_NAMES,
    StemMasteringResult,
    separate_and_master_stage3,
)

__all__ = [
    "MASTER_PROFILES",
    "STEM_NAMES",
    "StemMasteringResult",
    "separate_and_master_stage3",
]
