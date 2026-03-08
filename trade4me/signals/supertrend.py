"""
Supertrend Signal
=================
The most widely used trend-following indicator in India.
Built into Zerodha Kite, Tradingview, and every Indian charting platform.

Logic
-----
  Supertrend = ATR-based trailing stop-and-reverse.
  When price is ABOVE the Supertrend line → trend is UP  → BUY
  When price is BELOW the Supertrend line → trend is DOWN → SELL

Parameters
----------
  period     = 10  (ATR lookback)
  multiplier = 3   (industry standard for NSE intraday)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trade4me.signals.base import (
    BaseSignal, SignalResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
)


def compute_supertrend(
    df: pd.DataFrame,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.Series:
    """
    Compute Supertrend and return a Series of 1 (bullish) or -1 (bearish).
    """
    high  = df["High"].astype(float)
    low   = df["Low"].astype(float)
    close = df["Close"].astype(float)

    # True Range
    hl  = high - low
    hpc = (high - close.shift(1)).abs()
    lpc = (low  - close.shift(1)).abs()
    tr  = pd.concat([hl, hpc, lpc], axis=1).max(axis=1)
    atr = tr.ewm(span=period, adjust=False).mean()

    mid   = (high + low) / 2
    upper = mid + multiplier * atr
    lower = mid - multiplier * atr

    supertrend = pd.Series(index=df.index, dtype=float)
    direction  = pd.Series(index=df.index, dtype=int)

    for i in range(len(df)):
        if i < period:
            supertrend.iloc[i] = upper.iloc[i]
            direction.iloc[i]  = -1
            continue

        prev_st  = supertrend.iloc[i - 1]
        prev_dir = direction.iloc[i - 1]

        # upper band
        if upper.iloc[i] < prev_st or close.iloc[i - 1] > prev_st:
            final_upper = upper.iloc[i]
        else:
            final_upper = prev_st

        # lower band
        if lower.iloc[i] > prev_st or close.iloc[i - 1] < prev_st:
            final_lower = lower.iloc[i]
        else:
            final_lower = prev_st

        if prev_dir == -1 and close.iloc[i] <= final_upper:
            supertrend.iloc[i] = final_upper
            direction.iloc[i]  = -1
        elif prev_dir == -1 and close.iloc[i] > final_upper:
            supertrend.iloc[i] = final_lower
            direction.iloc[i]  = 1
        elif prev_dir == 1 and close.iloc[i] >= final_lower:
            supertrend.iloc[i] = final_lower
            direction.iloc[i]  = 1
        elif prev_dir == 1 and close.iloc[i] < final_lower:
            supertrend.iloc[i] = final_upper
            direction.iloc[i]  = -1
        else:
            supertrend.iloc[i] = prev_st
            direction.iloc[i]  = prev_dir

    return direction   # 1 = bullish, -1 = bearish


class SupertrendSignal(BaseSignal):
    """Supertrend(10, 3) — trend direction filter.

    Parameters
    ----------
    period:     ATR period (default 10)
    multiplier: ATR multiplier (default 3.0)
    weight:     Voting weight (default 1.5)
    """

    name = "Supertrend"

    def __init__(
        self,
        period: int = 10,
        multiplier: float = 3.0,
        weight: float = 1.5,
    ) -> None:
        self.period     = period
        self.multiplier = multiplier
        self.weight     = weight

    def evaluate(self, df: pd.DataFrame) -> SignalResult:
        if len(df) < self.period + 2:
            return SignalResult(self.name, ACTION_HOLD, self.weight,
                                f"insufficient data (need {self.period + 2} bars)")

        direction = compute_supertrend(df, self.period, self.multiplier)
        current   = int(direction.iloc[-1])
        prev      = int(direction.iloc[-2])
        close     = float(df["Close"].iloc[-1])

        if current == 1:
            tag = " (just turned bullish ↑)" if prev == -1 else " (bullish)"
            return SignalResult(
                self.name, ACTION_BUY, self.weight,
                f"ST bullish{tag}  close={close:.2f}",
                value=current,
            )
        else:
            tag = " (just turned bearish ↓)" if prev == 1 else " (bearish)"
            return SignalResult(
                self.name, ACTION_SELL, self.weight,
                f"ST bearish{tag}  close={close:.2f}",
                value=current,
            )
