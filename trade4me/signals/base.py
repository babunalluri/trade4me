"""Base classes shared by all signal modules."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd

ACTION_BUY  = 0
ACTION_SELL = 1
ACTION_HOLD = 2

ACTION_LABELS = {ACTION_BUY: "BUY", ACTION_SELL: "SELL", ACTION_HOLD: "HOLD"}


@dataclass
class SignalResult:
    """Output from a single signal."""
    name:    str
    action:  int          # ACTION_BUY | ACTION_SELL | ACTION_HOLD
    weight:  float = 1.0  # voting weight
    reason:  str   = ""   # human-readable explanation
    value:   Optional[float] = None  # indicator value for display

    @property
    def label(self) -> str:
        return ACTION_LABELS[self.action]

    @property
    def vote(self) -> float:
        """Weighted vote: +weight for BUY, -weight for SELL, 0 for HOLD."""
        if self.action == ACTION_BUY:
            return self.weight
        if self.action == ACTION_SELL:
            return -self.weight
        return 0.0


class BaseSignal:
    """Abstract base — subclass and implement evaluate()."""
    name:   str = "BaseSignal"
    weight: float = 1.0

    def evaluate(self, df: pd.DataFrame) -> SignalResult:
        raise NotImplementedError

    def reset(self) -> None:
        """Called at the start of each trading day."""
