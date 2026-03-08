"""
Autonomous Trading Engine
=========================

The DDQN neural network IS the AI here — no LLM involved.
It reads live NSE/BSE bars, infers Buy/Sell/Hold entirely from
price patterns it learned during training, and either:

  • Paper-trades  (simulates orders, tracks P&L locally)
  • Live-trades   (places real orders via Zerodha Kite Connect)

Architecture
------------

  NSEDataFeed ──► bar every N min
        │
        ▼
  build_state_vector()          ← OHLC + Volume + RSI
        │
        ▼
  DDQNTrader.select_action()    ← THE AI CALL (pure neural net, no LLM)
        │
        ▼
  RiskManager.allow_new_trade() ← stop-loss / drawdown guard
        │
        ▼
  OrderExecutor.execute()       ← paper OR real Kite order
        │
        ▼
  SignalLog  ──► CSV + console


Usage
-----
    # Paper trading — AI makes all calls, no real money
    from trade4me.auto_trader import AutoTrader
    trader = AutoTrader("RELIANCE.NS", weights_path="runs/weights/RELIANCE_NS.pt")
    trader.run()

    # Live trading via Zerodha Kite (real orders!)
    trader = AutoTrader("RELIANCE.NS", mode="live",
                        weights_path="runs/weights/RELIANCE_NS.pt")
    trader.run()
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from trade4me.config import Config
from trade4me.console import (
    print_session_header,
    print_signal_card,
    print_order_open,
    print_order_close,
    print_auto_summary,
    rule,
    green, red, cyan, bold, dim,
)
from trade4me.data_feed import NSEDataFeed, is_market_open, now_ist
from trade4me.ddqn_trader import (
    ACTIONS,
    DDQNTrader,
    build_state_vector,
    compute_rsi,
)
from trade4me.risk_manager import RiskConfig, RiskManager

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")


# ─────────────────────────────────────────────────────────────────────────────
# Signal record
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Signal:
    timestamp: str
    ticker: str
    action: int
    action_label: str       # "Buy" | "Sell" | "Hold"
    close: float
    rsi: float
    q_buy: float
    q_sell: float
    q_hold: float
    confidence: float       # softmax probability of chosen action
    position: int           # +1 long / -1 short / 0 flat
    quantity: int
    equity: float
    risk_override: str      # "" | "stop_loss" | "take_profit"
    risk_blocked: bool      # True if risk manager blocked the trade
    risk_reason: str


# ─────────────────────────────────────────────────────────────────────────────
# Order executor  (paper + Kite live)
# ─────────────────────────────────────────────────────────────────────────────

class OrderExecutor:
    """Executes orders either as paper trades or via Kite Connect.

    Parameters
    ----------
    mode:
        ``"paper"`` — simulate; ``"live"`` — place real Kite orders.
    instrument_token:
        Zerodha instrument token (required only for live mode).
    """

    def __init__(
        self,
        mode: str = "paper",
        instrument_token: Optional[int] = None,
    ) -> None:
        if mode not in ("paper", "live"):
            raise ValueError(f"mode must be 'paper' or 'live', got '{mode}'")
        self.mode = mode
        self.instrument_token = instrument_token
        self._kite = None
        self._order_log: List[dict] = []

    def _get_kite(self):
        if self._kite is not None:
            return self._kite
        import os
        try:
            from kiteconnect import KiteConnect
        except ImportError as e:
            raise ImportError("pip install kiteconnect") from e
        api_key      = os.environ.get("KITE_API_KEY", "")
        access_token = os.environ.get("KITE_ACCESS_TOKEN", "")
        if not api_key or not access_token:
            raise EnvironmentError(
                "Set KITE_API_KEY and KITE_ACCESS_TOKEN env vars for live trading."
            )
        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)
        self._kite = kite
        return kite

    def place_order(
        self,
        ticker: str,
        action: int,           # 0=Buy, 1=Sell
        quantity: int,
        price: float,
    ) -> dict:
        """Place a Buy or Sell order.  Returns an order receipt dict."""
        side = "BUY" if action == 0 else "SELL"
        receipt: dict = {
            "timestamp": now_ist().isoformat(),
            "ticker": ticker,
            "side": side,
            "quantity": quantity,
            "price": price,
            "mode": self.mode,
            "order_id": None,
            "status": "SIMULATED",
        }

        if self.mode == "live":
            kite = self._get_kite()
            try:
                order_id = kite.place_order(
                    tradingsymbol=ticker.replace(".NS", "").replace(".BO", ""),
                    exchange="NSE",
                    transaction_type=side,
                    quantity=quantity,
                    order_type="MARKET",
                    product="MIS",         # intraday
                    variety="regular",
                )
                receipt["order_id"] = order_id
                receipt["status"] = "PLACED"
                logger.info("LIVE ORDER placed: %s %s x%d @ ₹%.2f  id=%s",
                            side, ticker, quantity, price, order_id)
            except Exception as e:
                receipt["status"] = f"ERROR: {e}"
                logger.error("Order placement failed: %s", e)
        else:
            receipt["order_id"] = f"PAPER-{int(time.time()*1000)}"
            logger.info("PAPER ORDER: %s %s x%d @ ₹%.2f",
                        side, ticker, quantity, price)

        self._order_log.append(receipt)
        return receipt

    @property
    def order_history(self) -> List[dict]:
        return self._order_log


# ─────────────────────────────────────────────────────────────────────────────
# Autonomous Trader
# ─────────────────────────────────────────────────────────────────────────────

class AutoTrader:
    """Fully autonomous trading agent.

    The DDQN neural network makes every Buy/Sell/Hold decision.
    No human input, no LLM — pure learned market pattern recognition.

    Parameters
    ----------
    ticker:
        NSE ticker.  e.g. ``"RELIANCE.NS"``
    weights_path:
        Path to the trained DDQN ``.pt`` checkpoint.
    mode:
        ``"paper"`` (default) or ``"live"`` (real Kite orders).
    interval_minutes:
        Bar polling interval.
    cfg:
        ``Config`` dataclass for agent hyperparameters.
    risk_cfg:
        ``RiskConfig`` for stop-loss / drawdown limits.
    instrument_token:
        Zerodha instrument token (needed for live mode).
    log_dir:
        Where to write signal logs and order receipts.
    """

    def __init__(
        self,
        ticker: str = "RELIANCE.NS",
        weights_path: str = "runs/weights/ddqn_weights.pt",
        mode: str = "paper",
        interval_minutes: int = 5,
        cfg: Optional[Config] = None,
        risk_cfg: Optional[RiskConfig] = None,
        instrument_token: Optional[int] = None,
        log_dir: str = "runs/auto",
    ) -> None:
        self.ticker = ticker if ticker.endswith((".NS", ".BO")) else ticker + ".NS"
        self.mode = mode
        self.interval_minutes = interval_minutes
        self.cfg = cfg or Config()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # ── load trained DDQN ─────────────────────────────────────────────────
        self.agent = DDQNTrader(
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
            weights_path=weights_path,
        )
        self.agent.load_weights()
        # Force greedy inference — no exploration during live trading
        self.agent.epsilon = 0.0
        print(f"[AutoTrader] DDQN loaded from '{weights_path}' — running GREEDY (ε=0)")

        # ── data feed ─────────────────────────────────────────────────────────
        self.feed = NSEDataFeed(self.ticker)

        # ── risk manager ──────────────────────────────────────────────────────
        self.risk = RiskManager(
            risk_cfg or RiskConfig(),
            initial_equity=self.cfg.initial_capital,
        )

        # ── order executor ────────────────────────────────────────────────────
        self.executor = OrderExecutor(
            mode=mode,
            instrument_token=instrument_token,
        )

        # ── state ─────────────────────────────────────────────────────────────
        self._position: int = 0
        self._entry_price: float = 0.0
        self._quantity: int = 0
        self._equity: float = self.cfg.initial_capital
        self._signals: List[Signal] = []
        self._stop_event = threading.Event()

        _rcfg = risk_cfg or RiskConfig()
        print_session_header(
            ticker=self.ticker,
            mode=mode,
            interval=interval_minutes,
            capital=self.cfg.initial_capital,
            stop_loss=_rcfg.stop_loss_pct,
            take_profit=_rcfg.take_profit_pct,
            max_dd=_rcfg.max_drawdown_pct,
            is_live=(mode == "live"),
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public run
    # ─────────────────────────────────────────────────────────────────────────

    def run(
        self,
        *,
        dry_run: bool = False,
        max_bars: Optional[int] = None,
        wait_for_market: bool = True,
    ) -> List[Signal]:
        """Start the autonomous trading loop."""
        self._stop_event.clear()
        self.feed.stream_bars(
            callback=self._on_bar,
            interval_minutes=self.interval_minutes,
            max_bars=max_bars,
            warmup_bars=30,
            wait_for_market=wait_for_market and not dry_run,
            dry_run=dry_run,
        )
        self._end_session()
        return self._signals

    def stop(self) -> None:
        self._stop_event.set()

    # ─────────────────────────────────────────────────────────────────────────
    # Core callback — one per bar
    # ─────────────────────────────────────────────────────────────────────────

    def _on_bar(self, df: pd.DataFrame) -> None:
        if self._stop_event.is_set():
            return

        df = df.copy().reset_index(drop=True)
        if "RSI" not in df.columns:
            df["RSI"] = compute_rsi(df["Close"])

        latest = df.iloc[-1]
        close  = float(latest["Close"])
        rsi    = float(latest["RSI"]) if not pd.isna(latest["RSI"]) else 50.0
        ts     = str(latest.get("Date", now_ist().isoformat()))

        # ── update risk manager equity ────────────────────────────────────────
        self.risk.update_equity(self._equity)

        # ── Step 1: forced exit check (stop-loss / take-profit) ───────────────
        # Always runs regardless of what the AI says next.
        risk_override = ""
        if self._position != 0 and self._entry_price > 0:
            risk_override = self.risk.check_open_position(
                self._entry_price, close, self._position
            )
            if risk_override:
                self._close_position(close, ts, reason=risk_override)

        # ── Step 2: AI makes its call ─────────────────────────────────────────
        state      = build_state_vector(df, row_idx=-1, normalise=True)
        q_vals     = self.agent.q_values(state)   # raw Q-values from neural net
        ai_action  = int(q_vals.argmax())          # greedy — pure neural network

        exp_q      = np.exp(q_vals - q_vals.max())
        confidence = float(exp_q[ai_action] / exp_q.sum())

        # ── Step 3: close existing position if AI wants to flip ───────────────
        # Closing is never blocked by the risk manager — it reduces exposure.
        if ai_action == 0 and self._position == -1:   # AI says Buy, we're short
            self._close_position(close, ts, reason="signal")
        elif ai_action == 1 and self._position == 1:  # AI says Sell, we're long
            self._close_position(close, ts, reason="signal")

        # ── Step 4: risk gate for opening a NEW position ──────────────────────
        # Only applied when going from FLAT → new position.
        risk_blocked, risk_reason = False, ""
        action = ai_action  # may be overridden to Hold if risk blocks

        wants_new_position = (
            (ai_action == 0 and self._position == 0) or   # Buy from flat
            (ai_action == 1 and self._position == 0)       # Sell from flat
        )
        if wants_new_position:
            allowed, risk_reason = self.risk.allow_new_trade()
            if not allowed:
                risk_blocked = True
                action = 2    # downgrade to Hold

        # ── Step 5: open new position if allowed ─────────────────────────────
        if not risk_blocked:
            if action == 0 and self._position == 0:   # Buy from flat
                self._open_position(0, close, ts)
            elif action == 1 and self._position == 0: # Sell/short from flat
                self._open_position(1, close, ts)

        # ── record signal ─────────────────────────────────────────────────────
        sig = Signal(
            timestamp=ts,
            ticker=self.ticker,
            action=action,
            action_label=ACTIONS[action],
            close=close,
            rsi=rsi,
            q_buy=round(float(q_vals[0]), 5),
            q_sell=round(float(q_vals[1]), 5),
            q_hold=round(float(q_vals[2]), 5),
            confidence=round(confidence, 4),
            position=self._position,
            quantity=self._quantity,
            equity=round(self._equity, 2),
            risk_override=risk_override,
            risk_blocked=risk_blocked,
            risk_reason=risk_reason,
        )
        self._signals.append(sig)
        self._print_signal(sig)

    # ─────────────────────────────────────────────────────────────────────────
    # Order helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _open_position(self, action: int, price: float, ts: str) -> None:
        qty = self.risk.position_size(self._equity, price)
        self.executor.place_order(self.ticker, action, qty, price)
        self.risk.open_position()
        self._position    = 1 if action == 0 else -1
        self._entry_price = price
        self._quantity    = qty
        print_order_open(self.ticker, "BUY" if action == 0 else "SELL", qty, price, ts)

    def _close_position(self, price: float, ts: str, reason: str) -> None:
        if self._position == 0:
            return
        close_action = 1 if self._position == 1 else 0
        self.executor.place_order(self.ticker, close_action, self._quantity, price)

        pnl_pct = self._position * (price - self._entry_price) / max(self._entry_price, 1e-9)
        self._equity *= (1 + pnl_pct - self.cfg.transaction_cost)
        self.risk.record_trade(pnl_pct, exit_reason=reason)

        print_order_close(self.ticker, price, pnl_pct, reason, self._equity)
        self._position    = 0
        self._entry_price = 0.0
        self._quantity    = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Session close
    # ─────────────────────────────────────────────────────────────────────────

    def _end_session(self) -> None:
        self._save_logs()
        self._print_summary()

    def _save_logs(self) -> None:
        if not self._signals:
            return
        ts  = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
        safe = self.ticker.replace(".", "_")

        sig_path   = self.log_dir / f"{safe}_{ts}_signals.csv"
        order_path = self.log_dir / f"{safe}_{ts}_orders.json"
        risk_path  = self.log_dir / f"{safe}_{ts}_risk.json"

        pd.DataFrame([asdict(s) for s in self._signals]).to_csv(sig_path, index=False)
        with open(order_path, "w") as f:
            json.dump(self.executor.order_history, f, indent=2)
        with open(risk_path, "w") as f:
            json.dump(self.risk.summary(), f, indent=2)

        print(f"\n[AutoTrader] Signals   → {sig_path}")
        print(f"[AutoTrader] Orders    → {order_path}")
        print(f"[AutoTrader] Risk      → {risk_path}")

    def _print_signal(self, s: Signal) -> None:
        print_signal_card(
            timestamp=s.timestamp,
            ticker=s.ticker,
            close=s.close,
            rsi=s.rsi,
            action_label=s.action_label,
            confidence=s.confidence,
            q_buy=s.q_buy,
            q_sell=s.q_sell,
            q_hold=s.q_hold,
            position=s.position,
            equity=s.equity,
            initial_capital=self.cfg.initial_capital,
            risk_blocked=s.risk_blocked,
            risk_reason=s.risk_reason,
            risk_override=s.risk_override,
        )

    def _print_summary(self) -> None:
        risk_s = self.risk.summary()
        pnl    = (self._equity / self.cfg.initial_capital - 1) * 100
        buys   = sum(1 for s in self._signals if s.action == 0 and not s.risk_blocked)
        sells  = sum(1 for s in self._signals if s.action == 1 and not s.risk_blocked)
        holds  = sum(1 for s in self._signals if s.action == 2)
        print_auto_summary(
            ticker=self.ticker,
            mode=self.mode,
            bars=len(self._signals),
            n_buy=buys,
            n_sell=sells,
            n_hold=holds,
            trades=risk_s["total_trades"],
            win_rate=risk_s["win_rate"],
            equity=self._equity,
            initial=self.cfg.initial_capital,
            max_dd=risk_s["current_drawdown"],
            risk_blocks=sum(1 for s in self._signals if s.risk_blocked),
        )
