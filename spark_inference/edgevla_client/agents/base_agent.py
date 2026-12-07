"""High-level skill selection from a goal and named RGB camera views."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class SkillDecision:
    raw_output: str
    skill_id: Optional[str]
    prompt: Optional[str] = None


class BaseAgent(ABC):
    @abstractmethod
    def load(self) -> None:
        """Load the processor and model once."""

    @abstractmethod
    def decide(self, goal: str, images: Mapping[str, np.ndarray],
               candidates: Sequence[str]) -> SkillDecision:
        """Choose one candidate for this observation. Preserve invalid raw replies."""

    @abstractmethod
    def get_metadata(self) -> dict:
        """Describe the loaded checkpoint and inference settings."""
