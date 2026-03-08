"""
TradingEnv — a gym-compatible backtesting environment for DDQN training.

Observation space  : Box(6,)  — [Open, High, Low, Close, Volume, RSI] normalised
Action space       : Discrete(3) — 0=Buy  1=Sell  2=Hold

Episode lifecycle
-----------------
reset()  → returns first valid state (RSI needs 14 warm-up bars)
step(a)  → executes action, advances the bar pointer, returns
           (next_state, reward, done, info)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from trade4me.ddqn_trader import (
    build_state_vector,
    calculate_reward,
    compute_rsi,
)

# ──────────────────────────────────────────────────────────────────────────────
# Position constants
# ──────────────────────────────────────────────────────────────────────────────
FLAT  = 0
LONG  = 1
SHORT = -1


class TradingEnv:
    """Vectorised single-asset trading environment.

    Parameters
    ----------
    df_or_path:
        Either a ``pd.DataFrame`` with OHLCV columns, or a path to a CSV file.
    transaction_cost:
        Round-trip leg cost as a fraction (e.g. 0.001 = 0.1 %).
    initial_capital:
        Starting cash in account currency units.
    max_position:
        Maximum number of units to hold in one direction (default 1).
    episode_len:
        If set, each episode will run for exactly this many steps (sampled
        randomly from the full time-series).  ``None`` → full series.
    """

    OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

    def __init__(
        self,
        df_or_path: pd.DataFrame | str | Path,
        *,
        transaction_cost: float = 0.001,
        initial_capital: float = 10_000.0,
        max_position: int = 1,
        episode_len: Optional[int] = None,
    ) -> None:
        if isinstance(df_or_path, (str, Path)):
            df_or_path = pd.read_csv(df_or_path)
        self._raw_df = df_or_path.copy().reset_index(drop=True)
        for col in self.OHLCV_COLS:
            if col not in self._raw_df.columns:
                raise ValueError(f"Missing required column: '{col}'")
        if "RSI" not in self._raw_df.columns:
            self._raw_df["RSI"] = compute_rsi(self._raw_df["Close"])

        self.transaction_cost = transaction_cost
        self.initial_capital = initial_capital
        self.max_position = max_position
        self.episode_len = episode_len

        # warm-up: RSI needs 14 bars
        self._warm_up = 14
        self._max_idx = len(self._raw_df) - 1

        # runtime state (set by reset)
        self._idx: int = self._warm_up
        self._start_idx: int = self._warm_up
        self._end_idx: int = self._max_idx
        self._position: int = FLAT
        self._entry_price: float = 0.0
        self._cash: float = initial_capital
        self._equity: float = initial_capital
        self._done: bool = False

    # ── gym-style interface ────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Reset the environment to the start of a new episode."""
        if self.episode_len is not None:
            max_start = self._max_idx - self.episode_len
            self._start_idx = int(
                np.random.randint(self._warm_up, max(self._warm_up + 1, max_start + 1))
            )
            self._end_idx = min(self._start_idx + self.episode_len, self._max_idx)
        else:
            self._start_idx = self._warm_up
            self._end_idx = self._max_idx

        self._idx = self._start_idx
        self._position = FLAT
        self._entry_price = 0.0
        self._cash = self.initial_capital
        self._equity = self.initial_capital
        self._done = False

        return self._get_state(self._idx)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Advance one bar.

        Parameters
        ----------
        action : int
            0 = Buy, 1 = Sell, 2 = Hold

        Returns
        -------
        next_state : np.ndarray
        reward     : float
        done       : bool
        info       : dict  (position, equity, pnl_pct, close)
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")

        current_close = float(self._raw_df["Close"].iloc[self._idx])
        next_idx = self._idx + 1
        next_close = float(self._raw_df["Close"].iloc[min(next_idx, self._max_idx)])

        # ── execute action ────────────────────────────────────────────────
        if action == 0 and self._position != LONG:      # open / flip to long
            self._entry_price = current_close
            self._position = LONG
        elif action == 1 and self._position != SHORT:   # open / flip to short
            self._entry_price = current_close
            self._position = SHORT

        # ── compute reward ────────────────────────────────────────────────
        reward = calculate_reward(
            action,
            entry_price=self._entry_price if self._entry_price > 0 else current_close,
            exit_price=next_close,
            position=self._position,
            transaction_cost=self.transaction_cost,
        )

        # ── update equity ─────────────────────────────────────────────────
        if self._position == LONG:
            self._equity = self._cash * (next_close / self._entry_price) if self._entry_price > 0 else self._cash
        elif self._position == SHORT:
            self._equity = self._cash * (2 - next_close / self._entry_price) if self._entry_price > 0 else self._cash

        # ── advance ───────────────────────────────────────────────────────
        self._idx = next_idx
        self._done = self._idx >= self._end_idx

        next_state = self._get_state(min(self._idx, self._max_idx))

        info = {
            "position": self._position,
            "equity": self._equity,
            "close": next_close,
            "bar_idx": self._idx,
        }
        return next_state, reward, self._done, info

    # ── helpers ────────────────────────────────────────────────────────────

    def _get_state(self, idx: int) -> np.ndarray:
        """Return the normalised state vector at bar ``idx``."""
        return build_state_vector(self._raw_df, row_idx=idx, normalise=True)

    @property
    def n_steps(self) -> int:
        """Number of remaining steps in the current episode."""
        return max(0, self._end_idx - self._idx)

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def action_dim(self) -> int:
        return 3

    def __repr__(self) -> str:
        return (
            f"TradingEnv(bars={len(self._raw_df)}, "
            f"position={'LONG' if self._position==1 else 'SHORT' if self._position==-1 else 'FLAT'}, "
            f"equity={self._equity:.2f})"
        )
