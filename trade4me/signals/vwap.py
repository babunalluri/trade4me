"""
VWAP Signal — Volume Weighted Average Price
============================================
Used by every institutional trader (FIIs, mutual funds) as a benchmark.
Retail traders piggyback on institutional order flow.

Logic
-----
  VWAP = Σ(Typical Price × Volume) / Σ(Volume)  — resets each trading day

  Price significantly BELOW VWAP + RSI oversold → BUY   (institutions accumulating)
  Price significantly ABOVE VWAP + RSI overbought → SELL  (institutions distributing)
  Near VWAP → HOLD

Why it works
------------
Large players (FIIs, MFs) are judged against VWAP. They buy below and
sell above VWAP. Price tends to revert toward VWAP, creating predictable moves.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

from trade4me.signals.base import (
    BaseSignal, SignalResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
)

IST = ZoneInfo("Asia/Kolkata")


def compute_vwap_series(df: pd.DataFrame) -> pd.Series:
    """Compute cumulative VWAP for the entire DataFrame (no daily reset)."""
    tp  = (df["High"] + df["Low"] + df["Close"]) / 3
    cum_tpv = (tp * df["Volume"]).cumsum()
    cum_vol = df["Volume"].cumsum()
    return cum_tpv / cum_vol.replace(0, np.nan)


class VWAPSignal(BaseSignal):
    """VWAP reversion signal with RSI confirmation.

    Parameters
    ----------
    band_pct:
        Price must deviate from VWAP by at least this % to trigger.
        Default 0.3% — avoids noise in the VWAP neutral zone.
    rsi_buy_threshold:
        RSI must be below this to confirm a BUY (default 50).
    rsi_sell_threshold:
        RSI must be above this to confirm a SELL (default 50).
    weight:
        Voting weight (default 1.0).
    """

    name = "VWAP"

    def __init__(
        self,
        band_pct: float = 0.003,
        rsi_buy_threshold:  float = 50.0,
        rsi_sell_threshold: float = 50.0,
        weight: float = 1.0,
    ) -> None:
        self.band_pct             = band_pct
        self.rsi_buy_threshold    = rsi_buy_threshold
        self.rsi_sell_threshold   = rsi_sell_threshold
        self.weight               = weight

        self._daily_start_idx: int | None = None
        self._last_date: str | None = None

    def reset(self) -> None:
        self._daily_start_idx = None

    def _get_date_str(self, ts) -> str:
        try:
            if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
                return ts.astimezone(IST).strftime("%Y-%m-%d")
            return pd.Timestamp(ts).strftime("%Y-%m-%d")
        except Exception:
            return str(ts)[:10]

    def evaluate(self, df: pd.DataFrame) -> SignalResult:
        if len(df) < 5:
            return SignalResult(self.name, ACTION_HOLD, self.weight, "insufficient data")

        # ── detect new trading day, reset VWAP accumulation ──────────────────
        try:
            latest_ts  = df.iloc[-1].get("Date", df.index[-1])
            date_str   = self._get_date_str(pd.Timestamp(latest_ts))
        except Exception:
            date_str = "unknown"

        if date_str != self._last_date:
            self._last_date       = date_str
            self._daily_start_idx = len(df) - 1   # start fresh

        # Use only today's bars for VWAP
        start = self._daily_start_idx or 0
        today_df = df.iloc[start:].copy().reset_index(drop=True)
        if today_df.empty:
            today_df = df.copy()

        vwap_series = compute_vwap_series(today_df)
        vwap = float(vwap_series.iloc[-1]) if not vwap_series.empty else float("nan")

        if np.isnan(vwap) or vwap <= 0:
            return SignalResult(self.name, ACTION_HOLD, self.weight, "VWAP unavailable")

        close = float(df["Close"].iloc[-1])
        rsi   = float(df["RSI"].iloc[-1]) if "RSI" in df.columns else 50.0
        if np.isnan(rsi):
            rsi = 50.0

        deviation = (close - vwap) / vwap   # positive = above VWAP

        if deviation < -self.band_pct and rsi < self.rsi_buy_threshold:
            return SignalResult(
                self.name, ACTION_BUY, self.weight,
                f"below VWAP  close={close:.2f} VWAP={vwap:.2f} "
                f"dev={deviation*100:.2f}%  RSI={rsi:.1f}",
                value=vwap,
            )
        if deviation > self.band_pct and rsi > self.rsi_sell_threshold:
            return SignalResult(
                self.name, ACTION_SELL, self.weight,
                f"above VWAP  close={close:.2f} VWAP={vwap:.2f} "
                f"dev={deviation*100:.2f}%  RSI={rsi:.1f}",
                value=vwap,
            )

        return SignalResult(
            self.name, ACTION_HOLD, self.weight,
            f"near VWAP  dev={deviation*100:.2f}%  VWAP={vwap:.2f}",
            value=vwap,
        )
