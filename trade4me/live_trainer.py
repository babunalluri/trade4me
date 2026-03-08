"""
Live Trainer — Online DDQN Training on Real-Time NSE/BSE Data
==============================================================

Connects to the NSEDataFeed, receives a new OHLCV bar every N minutes,
and immediately:

  1. Builds the state vector  (OHLC, Volume, RSI)
  2. Selects an action        (Buy / Sell / Hold)
  3. Waits for the *next* bar to arrive (that becomes the reward signal)
  4. Stores the transition in the replay buffer
  5. Runs one DDQN gradient update
  6. Auto-saves weights periodically

The loop is market-hours-aware — it sleeps when NSE is closed and
resumes at the next open automatically.

Usage
-----
    from trade4me.live_trainer import LiveTrainer

    trainer = LiveTrainer(ticker="RELIANCE.NS", interval_minutes=5)
    trainer.run()                         # blocks until market close

    # Or in dry-run / back-test mode (full speed, no waiting):
    trainer.run(dry_run=True, max_bars=200)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, List, Optional
from collections import deque
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trade4me.config import Config
from trade4me.console import print_training_bar, print_training_summary, rule, cyan, bold, dim
from trade4me.data_feed import NSEDataFeed, is_market_open, now_ist
from trade4me.ddqn_trader import (
    ACTIONS,
    DDQNTrader,
    build_state_vector,
    calculate_reward,
    compute_rsi,
)

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


# ─────────────────────────────────────────────────────────────────────────────
# Per-bar trade record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BarRecord:
    timestamp: str
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    rsi: float
    action: int
    action_label: str
    reward: float
    position: int
    equity: float
    loss: Optional[float]
    epsilon: float


# ─────────────────────────────────────────────────────────────────────────────
# Live Trainer
# ─────────────────────────────────────────────────────────────────────────────

class LiveTrainer:
    """Online DDQN trainer that learns bar-by-bar from live NSE market data.

    Parameters
    ----------
    ticker:
        NSE/BSE ticker.  e.g. ``"RELIANCE.NS"``, ``"TCS.NS"``, ``"NIFTY50.NS"``
    interval_minutes:
        Bar granularity in minutes.  ``5`` = 5-minute candles.
        Use ``1440`` or ``"1d"`` for daily bars.
    cfg:
        ``Config`` dataclass.  Defaults are sensible for live trading.
    weights_path:
        Where to load / save the DDQN checkpoint.
    log_dir:
        Directory for per-session trade logs (CSV) and metrics (JSON).
    auto_resume:
        If True and ``weights_path`` exists, load weights before starting.
    """

    def __init__(
        self,
        ticker: str = "RELIANCE.NS",
        interval_minutes: int = 5,
        cfg: Optional[Config] = None,
        weights_path: str = "runs/weights/ddqn_weights.pt",
        log_dir: str = "runs/training",
        auto_resume: bool = True,
    ) -> None:
        self.ticker = ticker if ticker.endswith((".NS", ".BO")) else ticker + ".NS"
        self.interval_minutes = interval_minutes
        self.cfg = cfg or Config()
        self.weights_path = Path(weights_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.auto_resume = auto_resume

        # ── DDQN agent ────────────────────────────────────────────────────────
        self.agent = DDQNTrader(
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
            lr=self.cfg.lr,
            gamma=self.cfg.gamma,
            epsilon_start=self.cfg.epsilon_start,
            epsilon_end=self.cfg.epsilon_end,
            epsilon_decay=self.cfg.epsilon_decay,
            batch_size=self.cfg.batch_size,
            target_update_freq=self.cfg.target_update_freq,
            replay_capacity=self.cfg.replay_capacity,
            weights_path=weights_path,
        )
        if auto_resume and self.weights_path.exists():
            self.agent.load_weights()
            print(f"[LiveTrainer] Resumed from {self.weights_path}")
        else:
            print(f"[LiveTrainer] Starting fresh — weights will be saved to {self.weights_path}")

        # ── data feed ─────────────────────────────────────────────────────────
        self.feed = NSEDataFeed(self.ticker)

        # ── runtime state ─────────────────────────────────────────────────────
        self._position: int = 0          # +1 long, -1 short, 0 flat
        self._entry_price: float = 0.0
        self._equity: float = self.cfg.initial_capital
        self._prev_state: Optional[np.ndarray] = None
        self._prev_action: Optional[int] = None
        self._prev_close: Optional[float] = None

        self._bar_count: int = 0
        self._total_reward: float = 0.0
        self._session_records: List[BarRecord] = []
        self._equity_curve: List[float] = [self.cfg.initial_capital]

        # ── thread-safe stop flag ─────────────────────────────────────────────
        self._stop_event = threading.Event()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        *,
        dry_run: bool = False,
        max_bars: Optional[int] = None,
        wait_for_market: bool = True,
        save_every: int = 20,
    ) -> List[BarRecord]:
        """Start the live training loop.

        Parameters
        ----------
        dry_run:
            Replay 30 days of historical data at full speed (no waiting).
        max_bars:
            Stop after this many bars.
        wait_for_market:
            Sleep until NSE opens if called outside market hours.
        save_every:
            Save weights every N bars.

        Returns
        -------
        List[BarRecord]
            All trade records from this session.
        """
        self._save_every = save_every
        self._stop_event.clear()

        mode_tag = "DRY RUN  (historical replay)" if dry_run else "LIVE  (real-time NSE)"
        print()
        print(bold(f"{'─'*58}"))
        print(bold(f"  trade4me  │  Live DDQN Trainer"))
        print(f"{'─'*58}")
        print(f"  {dim('Ticker'):<20}{cyan(bold(self.ticker))}")
        print(f"  {dim('Interval'):<20}{self.interval_minutes}m bars")
        print(f"  {dim('Capital'):<20}₹{self.cfg.initial_capital:,.0f}")
        print(f"  {dim('Mode'):<20}{mode_tag}")
        print(bold(f"{'─'*58}"))
        print()
        print(dim(f"  {'TIMESTAMP':<28}  {'TICKER':<14}  {'PRICE':>10}  "
                  f"{'RSI':>5}  ACTION  {'POS':^9}  "
                  f"{'REWARD':>10}  {'LOSS':>10}  EQUITY"))
        print(dim("─" * 58))

        self.feed.stream_bars(
            callback=self._on_bar,
            interval_minutes=self.interval_minutes,
            max_bars=max_bars,
            warmup_bars=30,
            wait_for_market=wait_for_market and not dry_run,
            dry_run=dry_run,
        )

        self._end_session()
        return self._session_records

    def stop(self) -> None:
        """Gracefully stop the training loop from another thread."""
        self._stop_event.set()

    # ─────────────────────────────────────────────────────────────────────────
    # Core callback — called once per bar
    # ─────────────────────────────────────────────────────────────────────────

    def _on_bar(self, df: pd.DataFrame) -> None:
        """Process a new bar: build state → act → reward → train."""
        if self._stop_event.is_set():
            return

        # ── ensure RSI column ─────────────────────────────────────────────────
        df = df.copy().reset_index(drop=True)
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col not in df.columns:
                logger.warning("Missing column '%s' in bar data — skipping", col)
                return
        if "RSI" not in df.columns:
            df["RSI"] = compute_rsi(df["Close"])

        latest = df.iloc[-1]
        current_close = float(latest["Close"])
        current_rsi   = float(latest["RSI"]) if not pd.isna(latest["RSI"]) else 50.0
        ts = str(latest.get("Date", now_ist().isoformat()))

        # ── build state ───────────────────────────────────────────────────────
        state = build_state_vector(df, row_idx=-1, normalise=True)

        # ── step 1: record reward for PREVIOUS transition ─────────────────────
        if self._prev_state is not None and self._prev_action is not None:
            reward = calculate_reward(
                action=self._prev_action,
                entry_price=self._entry_price if self._entry_price > 0 else (self._prev_close or current_close),
                exit_price=current_close,
                position=self._position,
                transaction_cost=self.cfg.transaction_cost,
            )
            done = False
            self.agent.store_transition(
                self._prev_state, self._prev_action, reward, state, done
            )
            loss = self.agent._update()
            self._total_reward += reward

            # update equity (simplified mark-to-market)
            if self._position == 1 and self._entry_price > 0:
                self._equity = self.cfg.initial_capital * (current_close / self._entry_price)
            elif self._position == -1 and self._entry_price > 0:
                self._equity = self.cfg.initial_capital * (2 - current_close / self._entry_price)
            self._equity_curve.append(self._equity)

            rec = BarRecord(
                timestamp=ts,
                ticker=self.ticker,
                open=float(latest["Open"]),
                high=float(latest["High"]),
                low=float(latest["Low"]),
                close=current_close,
                volume=float(latest["Volume"]),
                rsi=current_rsi,
                action=self._prev_action,
                action_label=ACTIONS[self._prev_action],
                reward=reward,
                position=self._position,
                equity=self._equity,
                loss=loss,
                epsilon=self.agent.epsilon,
            )
            self._session_records.append(rec)
            self._bar_count += 1

            self._print_bar(rec)

            if self._bar_count % self._save_every == 0:
                self.agent.save_weights()
                self._save_session_log()

        # ── step 2: select action for THIS bar ────────────────────────────────
        action = self.agent.select_action(state)

        # update position tracking
        if action == 0:              # Buy
            self._position = 1
            self._entry_price = current_close
        elif action == 1:            # Sell
            self._position = -1
            self._entry_price = current_close
        # Hold → no change

        # ── step 3: epsilon decay once per bar ────────────────────────────────
        self.agent.decay_epsilon()

        # stash for next bar
        self._prev_state  = state.copy()
        self._prev_action = action
        self._prev_close  = current_close

    # ─────────────────────────────────────────────────────────────────────────
    # Session end
    # ─────────────────────────────────────────────────────────────────────────

    def _end_session(self) -> None:
        self.agent.save_weights()
        self._save_session_log()
        self._print_summary()

    def _save_session_log(self) -> None:
        if not self._session_records:
            return
        ts = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
        csv_path  = self.log_dir / f"{self.ticker.replace('.','_')}_{ts}.csv"
        json_path = self.log_dir / f"{self.ticker.replace('.','_')}_{ts}_metrics.json"

        pd.DataFrame([vars(r) for r in self._session_records]).to_csv(csv_path, index=False)

        from trade4me.utils import sharpe_ratio, max_drawdown, win_rate
        rewards = [r.reward for r in self._session_records]
        metrics = {
            "ticker":          self.ticker,
            "session_start":   self._session_records[0].timestamp if self._session_records else "",
            "session_end":     self._session_records[-1].timestamp if self._session_records else "",
            "total_bars":      self._bar_count,
            "total_reward":    round(self._total_reward, 6),
            "mean_reward":     round(float(np.mean(rewards)), 6) if rewards else 0,
            "final_equity":    round(self._equity, 2),
            "pnl_pct":         round((self._equity / self.cfg.initial_capital - 1) * 100, 4),
            "sharpe":          round(sharpe_ratio(rewards), 4) if len(rewards) > 1 else 0,
            "max_drawdown":    round(max_drawdown(self._equity_curve), 4),
            "win_rate":        round(win_rate(rewards), 4) if rewards else 0,
            "final_epsilon":   round(self.agent.epsilon, 4),
            "replay_size":     len(self.agent.replay_buffer),
        }
        with open(json_path, "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"[LiveTrainer] Session log  → {csv_path}")
        print(f"[LiveTrainer] Metrics      → {json_path}")

    def _print_bar(self, r: BarRecord) -> None:
        print_training_bar(
            timestamp=r.timestamp,
            ticker=r.ticker,
            close=r.close,
            rsi=r.rsi,
            action_label=r.action_label,
            position=r.position,
            reward=r.reward,
            loss=r.loss,
            equity=r.equity,
            initial_capital=self.cfg.initial_capital,
            epsilon=r.epsilon,
        )

    def _print_summary(self) -> None:
        from trade4me.utils import sharpe_ratio, max_drawdown, win_rate
        rewards = [r.reward for r in self._session_records]
        pnl = (self._equity / self.cfg.initial_capital - 1) * 100
        print_training_summary(
            ticker=self.ticker,
            bars=self._bar_count,
            total_reward=self._total_reward,
            pnl_pct=pnl,
            equity=self._equity,
            sharpe=sharpe_ratio(rewards),
            max_dd=max_drawdown(self._equity_curve),
            win_rate=win_rate(rewards),
            replay_size=len(self.agent.replay_buffer),
            epsilon=self.agent.epsilon,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: multi-ticker parallel training
# ─────────────────────────────────────────────────────────────────────────────

class MultiTickerLiveTrainer:
    """Run a separate LiveTrainer for each ticker in parallel threads.

    Each ticker gets its own DDQN agent and weight file.

    Parameters
    ----------
    tickers:
        List of NSE tickers.  e.g. ``["RELIANCE.NS", "TCS.NS", "INFY.NS"]``
    interval_minutes:
        Shared bar interval for all tickers.
    weights_dir:
        Directory to store per-ticker weight files.
    """

    def __init__(
        self,
        tickers: List[str],
        interval_minutes: int = 5,
        weights_dir: str = "runs/weights",
        cfg: Optional[Config] = None,
    ) -> None:
        self.tickers = tickers
        Path(weights_dir).mkdir(parents=True, exist_ok=True)
        self.trainers: Dict[str, LiveTrainer] = {}
        for t in tickers:
            safe = t.replace(".", "_")
            self.trainers[t] = LiveTrainer(
                ticker=t,
                interval_minutes=interval_minutes,
                cfg=cfg or Config(),
                weights_path=f"{weights_dir}/{safe}.pt",
                log_dir=f"runs/training/{safe}",
            )

    def run(self, *, dry_run: bool = False, max_bars: Optional[int] = None) -> None:
        """Launch all trainers in separate daemon threads."""
        threads = []
        for ticker, trainer in self.trainers.items():
            t = threading.Thread(
                target=trainer.run,
                kwargs={"dry_run": dry_run, "max_bars": max_bars},
                name=f"trainer-{ticker}",
                daemon=True,
            )
            threads.append(t)
            t.start()
            print(f"[MultiTickerLiveTrainer] Started thread for {ticker}")

        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            print("\n[MultiTickerLiveTrainer] Stopping all trainers…")
            for trainer in self.trainers.values():
                trainer.stop()
