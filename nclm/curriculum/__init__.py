"""Structured learning curricula for the NCLM unified model."""

from nclm.curriculum.english import (
    ENGLISH_STAGES,
    build_english_curriculum,
    curriculum_summary,
)

__all__ = ["ENGLISH_STAGES", "build_english_curriculum", "curriculum_summary"]
