"""
ORB — Opening Range Breakout Signal
=====================================
The most widely used intraday strategy in India.

Logic
-----
  1. Record the High and Low of the first N minutes after market open (9:15–9:30 IST).
  2. If price breaks ABOVE the range high → BUY  (breakout upward)
  3. If price breaks BELOW the range low  → SELL (breakout downward)
  4. Inside the range or before range is set → HOLD

Why it works
------------
The first 15 minutes set the "battleground" between bulls and bears.
A sustained breakout shows one side has won and momentum follows.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo
import pandas as pd

from trade4me.signals.base import (
    BaseSignal, SignalResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
)

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN_HOUR   = 9
MARKET_OPEN_MINUTE = 15


class ORBSignal(BaseSignal):
    """Opening Range Breakout signal.

    Parameters
    ----------
    range_minutes:
        How many minutes after open to build the range (default 15 = 9:15–9:30).
    weight:
        Voting weight in the consensus engine (default 2.0 — most reliable signal).
    breakout_buffer:
        Price must exceed the range by this fraction to count as a true breakout.
        0.001 = 0.1% buffer to avoid false breakouts.
    """

    name = "ORB"

    def __init__(
        self,
        range_minutes: int = 15,
        weight: float = 2.0,
        breakout_buffer: float = 0.001,
    ) -> None:
        self.range_minutes    = range_minutes
        self.weight           = weight
        self.breakout_buffer  = breakout_buffer

        self._orb_high:  float | None = None
        self._orb_low:   float | None = None
        self._range_set: bool         = False
        self._last_date: str | None   = None
        self._range_bars: list        = []

    def reset(self) -> None:
        self._orb_high  = None
        self._orb_low   = None
        self._range_set = False
        self._range_bars = []

    def _get_ist_time(self, ts) -> tuple[int, int, str]:
        """Return (hour, minute, date_str) in IST from a timestamp."""
        try:
            if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
                ts_ist = ts.astimezone(IST)
            else:
                import pytz
                ts_ist = pytz.utc.localize(ts).astimezone(IST)
            return ts_ist.hour, ts_ist.minute, ts_ist.strftime("%Y-%m-%d")
        except Exception:
            # fallback: assume already IST
            return ts.hour, ts.minute, ts.strftime("%Y-%m-%d")

    def evaluate(self, df: pd.DataFrame) -> SignalResult:
        if df.empty or len(df) < 2:
            return SignalResult(self.name, ACTION_HOLD, self.weight, "insufficient data")

        latest = df.iloc[-1]
        close  = float(latest["Close"])

        # ── get timestamp ─────────────────────────────────────────────────────
        date_col = "Date" if "Date" in df.columns else df.index.name or "index"
        try:
            ts = pd.Timestamp(latest.get("Date", df.index[-1]))
        except Exception:
            ts = pd.Timestamp(df.index[-1])

        hour, minute, date_str = self._get_ist_time(ts)

        # ── reset ORB on new trading day ──────────────────────────────────────
        if date_str != self._last_date:
            self.reset()
            self._last_date = date_str

        # ── build the opening range ───────────────────────────────────────────
        mins_since_open = (hour - MARKET_OPEN_HOUR) * 60 + (minute - MARKET_OPEN_MINUTE)

        if not self._range_set:
            if 0 <= mins_since_open <= self.range_minutes:
                # still inside the range-building window
                self._range_bars.append({
                    "high": float(latest["High"]),
                    "low":  float(latest["Low"]),
                })
                if self._range_bars:
                    self._orb_high = max(b["high"] for b in self._range_bars)
                    self._orb_low  = min(b["low"]  for b in self._range_bars)
                return SignalResult(
                    self.name, ACTION_HOLD, self.weight,
                    f"building range [{self._orb_low:.2f}–{self._orb_high:.2f}]",
                )
            elif mins_since_open > self.range_minutes and self._range_bars:
                self._range_set = True
            else:
                return SignalResult(self.name, ACTION_HOLD, self.weight, "pre-market")

        if self._orb_high is None or self._orb_low is None:
            return SignalResult(self.name, ACTION_HOLD, self.weight, "range not set")

        buf_h = self._orb_high * (1 + self.breakout_buffer)
        buf_l = self._orb_low  * (1 - self.breakout_buffer)

        if close > buf_h:
            return SignalResult(
                self.name, ACTION_BUY, self.weight,
                f"breakout ↑  close={close:.2f} > ORB_high={self._orb_high:.2f}",
                value=self._orb_high,
            )
        if close < buf_l:
            return SignalResult(
                self.name, ACTION_SELL, self.weight,
                f"breakdown ↓  close={close:.2f} < ORB_low={self._orb_low:.2f}",
                value=self._orb_low,
            )

        return SignalResult(
            self.name, ACTION_HOLD, self.weight,
            f"inside range [{self._orb_low:.2f}–{self._orb_high:.2f}]",
            value=(self._orb_high + self._orb_low) / 2,
        )
