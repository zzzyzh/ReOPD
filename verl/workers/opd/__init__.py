"""Workers owned by on-policy distillation."""

from .actor import RobDataParallelOPDActor
from .rollout import RobOPDRollout

__all__ = ["RobDataParallelOPDActor", "RobOPDRollout"]
