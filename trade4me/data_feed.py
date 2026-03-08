"""
NSE / BSE Live Data Feed
========================

Provides real-time and historical OHLCV bars for Indian equities.

Primary source  : yfinance  (free, no auth required)
                  NSE tickers append ".NS"  e.g. RELIANCE.NS
                  BSE tickers append ".BO"  e.g. RELIANCE.BO

Premium source  : Zerodha Kite Connect  (requires API key + access token)
                  Plug in your credentials via environment variables:
                      KITE_API_KEY, KITE_ACCESS_TOKEN

Usage
-----
    from trade4me.data_feed import NSEDataFeed

    feed = NSEDataFeed("RELIANCE.NS")
    hist = feed.fetch_historical(period="6mo", interval="1d")   # DataFrame
    bar  = feed.fetch_latest_bar()                               # single-row df
    feed.stream_bars(interval_minutes=5, callback=my_fn, max_bars=100)
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Callable, List, Optional
from zoneinfo import ZoneInfo           # stdlib in 3.9+

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── timezone ──────────────────────────────────────────────────────────────────
IST = ZoneInfo("Asia/Kolkata")

# ── NSE market calendar ───────────────────────────────────────────────────────
NSE_OPEN  = (9,  15)   # HH, MM  IST
NSE_CLOSE = (15, 30)   # HH, MM  IST

# Popular NSE large-caps for quick reference
NSE_NIFTY50 = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "ULTRACEMCO.NS",
    "TITAN.NS", "BAJFINANCE.NS", "WIPRO.NS", "HCLTECH.NS", "SUNPHARMA.NS",
]


# ─────────────────────────────────────────────────────────────────────────────
# Market calendar helpers
# ─────────────────────────────────────────────────────────────────────────────

def now_ist() -> datetime:
    return datetime.now(IST)


def is_market_open(dt: Optional[datetime] = None) -> bool:
    """Return True if NSE is currently open (Mon–Fri, 09:15–15:30 IST).
    Does not account for public holidays — use ``NSEHolidayCalendar`` for that.
    """
    dt = dt or now_ist()
    if dt.weekday() >= 5:          # Saturday / Sunday
        return False
    open_dt  = dt.replace(hour=NSE_OPEN[0],  minute=NSE_OPEN[1],  second=0, microsecond=0)
    close_dt = dt.replace(hour=NSE_CLOSE[0], minute=NSE_CLOSE[1], second=0, microsecond=0)
    return open_dt <= dt <= close_dt


def seconds_to_market_open(dt: Optional[datetime] = None) -> float:
    """Seconds until next NSE open.  Returns 0 if market is open right now."""
    dt = dt or now_ist()
    if is_market_open(dt):
        return 0.0
    # Find next weekday open
    candidate = dt.replace(hour=NSE_OPEN[0], minute=NSE_OPEN[1], second=0, microsecond=0)
    if dt >= candidate:
        candidate += timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return max(0.0, (candidate - dt).total_seconds())


# ─────────────────────────────────────────────────────────────────────────────
# yfinance wrapper
# ─────────────────────────────────────────────────────────────────────────────

def _import_yfinance():
    try:
        import yfinance as yf
        return yf
    except ImportError as e:
        raise ImportError(
            "yfinance is required for the live data feed.\n"
            "Install it with:  pip install yfinance"
        ) from e


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename yfinance multi-level columns and ensure OHLCV column names."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
        "Adj Close": "Close",                  # prefer adjusted close
    })
    # Drop duplicates that can appear with adjusted close renaming
    if "Close" in df.columns:
        df = df.loc[:, ~df.columns.duplicated()]
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Kite Connect stub  (Zerodha)
# ─────────────────────────────────────────────────────────────────────────────

class KiteFeed:
    """Thin wrapper around Zerodha Kite Connect for live candle data.

    Credentials are read from environment variables:
        KITE_API_KEY      — your app's API key
        KITE_ACCESS_TOKEN — daily access token (refresh via KiteConnect login)

    Install the SDK:  pip install kiteconnect
    """

    def __init__(self) -> None:
        self._kite = None
        self._api_key       = os.environ.get("KITE_API_KEY", "")
        self._access_token  = os.environ.get("KITE_ACCESS_TOKEN", "")

    def _connect(self):
        if self._kite is not None:
            return self._kite
        try:
            from kiteconnect import KiteConnect
        except ImportError as exc:
            raise ImportError("pip install kiteconnect") from exc
        if not self._api_key or not self._access_token:
            raise EnvironmentError(
                "Set KITE_API_KEY and KITE_ACCESS_TOKEN env vars."
            )
        kite = KiteConnect(api_key=self._api_key)
        kite.set_access_token(self._access_token)
        self._kite = kite
        return kite

    def fetch_candles(
        self,
        instrument_token: int,
        interval: str = "5minute",
        from_dt: Optional[datetime] = None,
        to_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch historical candles.  ``interval`` follows Kite format:
        ``minute``, ``5minute``, ``15minute``, ``60minute``, ``day``."""
        kite = self._connect()
        to_dt   = to_dt   or now_ist()
        from_dt = from_dt or (to_dt - timedelta(days=30))
        raw = kite.historical_data(instrument_token, from_dt, to_dt, interval)
        df = pd.DataFrame(raw)
        df = df.rename(columns={
            "date": "Date", "open": "Open", "high": "High",
            "low": "Low", "close": "Close", "volume": "Volume",
        })
        df["Date"] = pd.to_datetime(df["Date"])
        return df.set_index("Date").sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# Main data feed class
# ─────────────────────────────────────────────────────────────────────────────

class NSEDataFeed:
    """Live and historical OHLCV data feed for Indian equities (NSE / BSE).

    Parameters
    ----------
    ticker:
        Yahoo Finance ticker symbol.
        NSE stocks: append ``.NS``  e.g. ``"RELIANCE.NS"``
        BSE stocks: append ``.BO``  e.g. ``"RELIANCE.BO"``
    kite_token:
        Zerodha instrument token (integer).  When provided and Kite credentials
        are set via env vars, historical data is fetched from Kite instead of
        yfinance.
    cache_dir:
        Optional directory to cache downloaded bars as Parquet files.
    """

    VALID_YF_INTERVALS = {
        "1m", "2m", "5m", "15m", "30m", "60m", "90m",
        "1h", "1d", "5d", "1wk", "1mo", "3mo",
    }

    def __init__(
        self,
        ticker: str,
        *,
        kite_token: Optional[int] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        if not ticker.endswith((".NS", ".BO")):
            logger.warning(
                "Ticker '%s' does not end with .NS or .BO — "
                "assuming NSE, appending .NS", ticker
            )
            ticker = ticker + ".NS"
        self.ticker = ticker
        self.kite_token = kite_token
        self.cache_dir = cache_dir
        self._kite_feed: Optional[KiteFeed] = None

    # ── historical data ───────────────────────────────────────────────────────

    def fetch_historical(
        self,
        period: str = "1y",
        interval: str = "1d",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Download OHLCV bars.

        Parameters
        ----------
        period:
            yfinance period string: ``1d``, ``5d``, ``1mo``, ``3mo``,
            ``6mo``, ``1y``, ``2y``, ``5y``, ``max``.
            Ignored when ``start`` is provided.
        interval:
            Bar frequency.  Intraday intervals (``1m``–``90m``) are limited
            to the last 60 days by Yahoo Finance.
        start / end:
            ISO date strings (``"2024-01-01"``).  ``end`` defaults to today.

        Returns
        -------
        pd.DataFrame
            Index: DatetimeIndex (UTC, tz-aware for intraday)
            Columns: Open, High, Low, Close, Volume
        """
        yf = _import_yfinance()
        ticker_obj = yf.Ticker(self.ticker)
        kwargs = dict(interval=interval, auto_adjust=True)
        if start:
            kwargs["start"] = start
            if end:
                kwargs["end"] = end
        else:
            kwargs["period"] = period

        df = ticker_obj.history(**kwargs)
        df = _normalise_columns(df)

        keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
        df = df[keep].dropna()

        if df.empty:
            raise ValueError(
                f"No data returned for '{self.ticker}' "
                f"(period={period}, interval={interval}). "
                "Check the ticker symbol and your internet connection."
            )

        if self.cache_dir:
            self._cache_write(df, interval)

        logger.info("Fetched %d bars for %s (%s)", len(df), self.ticker, interval)
        return df

    def fetch_latest_bar(self, interval: str = "1d") -> pd.DataFrame:
        """Return a single-row DataFrame with the most recent completed bar."""
        df = self.fetch_historical(period="5d", interval=interval)
        return df.iloc[[-1]]

    def fetch_latest_n_bars(self, n: int = 50, interval: str = "1d") -> pd.DataFrame:
        """Return the last ``n`` completed bars (minimum ``n`` = 15 for RSI)."""
        period_map = {
            "1m":  "7d",  "2m":  "7d",  "5m":  "60d",
            "15m": "60d", "30m": "60d", "60m": "60d",
            "1h":  "60d", "1d":  "1y",  "1wk": "5y",
        }
        period = period_map.get(interval, "1y")
        df = self.fetch_historical(period=period, interval=interval)
        return df.iloc[-n:].reset_index(drop=False)

    # ── live streaming ────────────────────────────────────────────────────────

    def stream_bars(
        self,
        callback: Callable[[pd.DataFrame], None],
        interval_minutes: int = 5,
        *,
        max_bars: Optional[int] = None,
        warmup_bars: int = 30,
        wait_for_market: bool = True,
        dry_run: bool = False,
    ) -> None:
        """Stream live OHLCV bars at a fixed interval and call ``callback``.

        Each call to ``callback`` receives a DataFrame with the last
        ``warmup_bars`` rows (so RSI and other indicators can be computed).

        Parameters
        ----------
        callback:
            Function called with ``df: pd.DataFrame`` after each new bar.
        interval_minutes:
            How often to poll yfinance for a new bar (e.g. 5 for 5-minute bars).
        max_bars:
            Stop after this many callbacks.  ``None`` → run until market close.
        warmup_bars:
            How many bars to pass into each callback (sliding window).
        wait_for_market:
            If True, sleep until NSE opens before starting.
        dry_run:
            If True, replay the last 30 days of bars at full speed
            (useful for testing without waiting).
        """
        if dry_run:
            self._dry_run_stream(callback, interval_minutes, max_bars, warmup_bars)
            return

        if wait_for_market:
            wait_secs = seconds_to_market_open()
            if wait_secs > 0:
                open_time = now_ist() + timedelta(seconds=wait_secs)
                logger.info(
                    "Market is closed.  Sleeping %.0f min until %s IST",
                    wait_secs / 60,
                    open_time.strftime("%H:%M"),
                )
                print(
                    f"[NSEDataFeed] Market opens at "
                    f"{open_time.strftime('%H:%M IST')} "
                    f"({wait_secs/60:.0f} min). Sleeping…"
                )
                time.sleep(wait_secs)

        bar_count = 0
        yf_interval = f"{interval_minutes}m"
        sleep_secs  = interval_minutes * 60

        print(f"[NSEDataFeed] Streaming {self.ticker} @ {yf_interval} bars…")
        logger.info("Stream started: %s @ %s", self.ticker, yf_interval)

        while True:
            if not is_market_open() and wait_for_market:
                print("[NSEDataFeed] Market closed. Stream ended.")
                break

            try:
                df = self.fetch_latest_n_bars(n=max(warmup_bars, 30), interval=yf_interval)
                callback(df)
                bar_count += 1
                logger.debug("Bar %d delivered to callback", bar_count)
            except Exception as exc:
                logger.warning("Error fetching bar: %s", exc)
                print(f"[NSEDataFeed] Fetch error (will retry): {exc}")

            if max_bars and bar_count >= max_bars:
                print(f"[NSEDataFeed] Reached max_bars={max_bars}. Stopping.")
                break

            time.sleep(sleep_secs)

    def _dry_run_stream(
        self,
        callback: Callable[[pd.DataFrame], None],
        interval_minutes: int,
        max_bars: Optional[int],
        warmup_bars: int,
    ) -> None:
        """Replay historical data bar-by-bar at full speed for testing."""
        yf_interval = f"{interval_minutes}m" if interval_minutes < 1440 else "1d"
        # yfinance caps intraday history: 1m→7d, 5m/15m/30m→60d, 1h→730d
        _max_period = {
            1: "7d", 2: "7d", 5: "60d", 15: "60d",
            30: "60d", 60: "730d", 90: "60d",
        }
        period = _max_period.get(interval_minutes, "1y")
        df = self.fetch_historical(period=period, interval=yf_interval)
        # Preserve the tz-aware DatetimeIndex as a "Date" column so signals
        # (especially ORB) can parse market hours correctly.
        df.index.name = "Date"
        df = df.reset_index(drop=False)   # "Date" column keeps its timezone info
        n = len(df)
        print(f"[NSEDataFeed] DRY RUN — replaying {n} historical bars at full speed")
        for i in range(warmup_bars, n):
            slice_ = df.iloc[max(0, i - warmup_bars + 1): i + 1].copy()
            callback(slice_)
            if max_bars and (i - warmup_bars + 1) >= max_bars:
                break
        print("[NSEDataFeed] Dry run complete.")

    # ── multi-ticker ──────────────────────────────────────────────────────────

    @staticmethod
    def fetch_multiple(
        tickers: List[str],
        period: str = "1y",
        interval: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        """Fetch historical OHLCV for a list of tickers.  Returns a dict
        mapping ticker symbol → DataFrame."""
        result: dict[str, pd.DataFrame] = {}
        for t in tickers:
            try:
                feed = NSEDataFeed(t)
                result[t] = feed.fetch_historical(period=period, interval=interval)
            except Exception as exc:
                logger.warning("Could not fetch %s: %s", t, exc)
        return result

    # ── cache helpers ─────────────────────────────────────────────────────────

    def _cache_write(self, df: pd.DataFrame, interval: str) -> None:
        import os
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(
            self.cache_dir,
            f"{self.ticker.replace('.', '_')}_{interval}.parquet",
        )
        df.to_parquet(path)
        logger.debug("Cached %d bars → %s", len(df), path)

    def _cache_read(self, interval: str) -> Optional[pd.DataFrame]:
        import os
        path = os.path.join(
            self.cache_dir or "",
            f"{self.ticker.replace('.', '_')}_{interval}.parquet",
        )
        if os.path.exists(path):
            return pd.read_parquet(path)
        return None

    def __repr__(self) -> str:
        return f"NSEDataFeed(ticker='{self.ticker}')"
