"""
DDQN Signal — wraps the existing trained DDQN model as a consensus signal.
If no weights file exists, it abstains (HOLD with weight 0).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from trade4me.signals.base import (
    BaseSignal, SignalResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
)

ACTIONS = ["Buy", "Sell", "Hold"]


class DDQNSignal(BaseSignal):
    """Wraps a trained DDQNTrader as a consensus signal.

    Parameters
    ----------
    weights_path:
        Path to the .pt weights file. If missing, signal always returns HOLD.
    weight:
        Voting weight (default 1.0). Set to 0 to disable without removing.
    state_dim:
        Must match the trained model (default 10).
    """

    name = "DDQN"

    def __init__(
        self,
        weights_path: str,
        weight: float = 1.0,
        state_dim: int = 10,
    ) -> None:
        self.weights_path = weights_path
        self.weight       = weight
        self.state_dim    = state_dim
        self._agent       = None
        self._available   = False
        self._load()

    def _load(self) -> None:
        if not Path(self.weights_path).exists():
            return
        try:
            from trade4me.ddqn_trader import DDQNTrader
            self._agent = DDQNTrader(
                state_dim=self.state_dim,
                weights_path=self.weights_path,
            )
            self._agent.load_weights()
            self._agent.epsilon = 0.0   # pure exploitation — no randomness
            self._available = True
        except Exception as e:
            self._available = False

    def evaluate(self, df: pd.DataFrame) -> SignalResult:
        if not self._available or self._agent is None:
            return SignalResult(
                self.name, ACTION_HOLD, 0.0,
                "no weights — abstaining",
            )

        try:
            from trade4me.ddqn_trader import build_state_vector
            import torch
            state  = build_state_vector(df, row_idx=-1, normalise=True)
            t      = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                q_vals = self._agent.online_net(t).squeeze().numpy()
            action     = int(np.argmax(q_vals))
            confidence = float(np.exp(q_vals[action]) /
                               np.sum(np.exp(q_vals)))   # softmax

            close = float(df["Close"].iloc[-1])
            return SignalResult(
                self.name, action, self.weight,
                f"Q=[{q_vals[0]:+.3f},{q_vals[1]:+.3f},{q_vals[2]:+.3f}] "
                f"conf={confidence:.0%}",
                value=confidence,
            )
        except Exception as e:
            return SignalResult(self.name, ACTION_HOLD, 0.0, f"error: {e}")
