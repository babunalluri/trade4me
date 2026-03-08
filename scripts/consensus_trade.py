#!/usr/bin/env python3
"""
Consensus Auto-Trader
=====================
Combines 4 independent signals and trades only when they agree.

  Signal 1 — ORB (Opening Range Breakout)   weight=2.0  most popular in India
  Signal 2 — Supertrend(10,3)               weight=1.5  trend filter
  Signal 3 — VWAP Reversion                 weight=1.0  institutional filter
  Signal 4 — DDQN AI model                  weight=1.0  ML layer

  Trade only when weighted score ≥ 50% → fewer trades, higher win rate.

Usage
-----
  # Paper trade MAHABANK (dry-run, uses last 60 days)
  python scripts/consensus_trade.py --ticker MAHABANK.NS --dry-run

  # Multiple stocks
  python scripts/consensus_trade.py --ticker MAHABANK.NS NMDC.NS --dry-run

  # Disable DDQN (pure TA — no ML needed)
  python scripts/consensus_trade.py --ticker MAHABANK.NS --no-ddqn --dry-run

  # Lower threshold (more trades, lower confidence)
  python scripts/consensus_trade.py --ticker MAHABANK.NS --threshold 0.35 --dry-run

  # Live market (real Kite orders)
  python scripts/consensus_trade.py --ticker MAHABANK.NS --mode live
"""

import argparse
import sys
import threading
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trade4me.config import Config
from trade4me.console import (
    bold, dim, cyan, green, red, yellow, white,
    action_badge, print_auto_summary,
)
from trade4me.data_feed import NSEDataFeed, is_market_open, now_ist
from trade4me.risk_manager import RiskConfig, RiskManager
from trade4me.auto_trader import OrderExecutor
from trade4me.signals import (
    ConsensusEngine, ConsensusResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
)
from trade4me.ddqn_trader import compute_rsi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Consensus auto-trader: ORB + Supertrend + VWAP + DDQN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ticker",    nargs="+", default=["MAHABANK.NS"])
    p.add_argument("--mode",      choices=["paper", "live"], default="paper")
    p.add_argument("--interval",  type=int, default=5,
                   help="Bar interval in minutes (default: 5)")
    p.add_argument("--dry-run",   action="store_true",
                   help="Replay historical data at full speed")
    p.add_argument("--max-bars",  type=int, default=None)
    p.add_argument("--no-wait",   action="store_true")
    p.add_argument("--threshold", type=float, default=0.50,
                   help="Consensus threshold 0-1 (default: 0.50 = 50%% agreement)")
    p.add_argument("--weights-dir", default="runs/weights")
    p.add_argument("--log-dir",     default="runs/consensus")

    # toggle signals
    p.add_argument("--no-orb",        action="store_true")
    p.add_argument("--no-supertrend", action="store_true")
    p.add_argument("--no-vwap",       action="store_true")
    p.add_argument("--no-ddqn",       action="store_true")

    # risk
    p.add_argument("--stop-loss",    type=float, default=0.03)
    p.add_argument("--take-profit",  type=float, default=0.06)
    p.add_argument("--max-drawdown", type=float, default=0.10)
    p.add_argument("--daily-loss",   type=float, default=0.03)
    p.add_argument("--position-size",type=float, default=0.10)
    p.add_argument("--capital",      type=float, default=10_000.0)
    p.add_argument("--kite-token",   type=int,   default=None)
    return p.parse_args()


# ── signal label colours ──────────────────────────────────────────────────────
def _sig_color(action: int, text: str) -> str:
    if action == ACTION_BUY:  return green(text)
    if action == ACTION_SELL: return red(text)
    return dim(text)


def _conf_bar(c: float, width: int = 8) -> str:
    filled = int(c * width)
    return "█" * filled + "░" * (width - filled)


# ── per-ticker runner ─────────────────────────────────────────────────────────
class ConsensusTrader:
    def __init__(self, ticker: str, args: argparse.Namespace) -> None:
        self.ticker   = ticker
        self.args     = args
        self.cfg      = Config(initial_capital=args.capital)

        risk_cfg = RiskConfig(
            stop_loss_pct       = args.stop_loss,
            take_profit_pct     = args.take_profit,
            max_drawdown_pct    = args.max_drawdown,
            daily_loss_limit_pct= args.daily_loss,
            position_size_pct   = args.position_size,
        )
        self.risk     = RiskManager(risk_cfg, initial_equity=args.capital)
        self.executor = OrderExecutor(mode=args.mode)
        self.feed     = NSEDataFeed(ticker)
        self.engine   = ConsensusEngine(
            ticker          = ticker,
            weights_dir     = args.weights_dir,
            buy_threshold   = args.threshold,
            sell_threshold  = args.threshold,
            use_orb         = not args.no_orb,
            use_supertrend  = not args.no_supertrend,
            use_vwap        = not args.no_vwap,
            use_ddqn        = not args.no_ddqn,
        )

        self._position:    int   = 0
        self._entry_price: float = 0.0
        self._quantity:    int   = 0
        self._equity:      float = args.capital
        self._bar_count:   int   = 0
        self._trades:      list  = []
        self._last_date:   str   = ""

    # ── main loop ─────────────────────────────────────────────────────────────
    def run(self) -> None:
        print()
        print(bold(f"{'═'*64}"))
        print(f"  Consensus Trader  │  {cyan(bold(self.ticker))}")
        print(f"{'─'*64}")
        signals_on = []
        if not self.args.no_orb:        signals_on.append("ORB(w=2.0)")
        if not self.args.no_supertrend: signals_on.append("Supertrend(w=1.5)")
        if not self.args.no_vwap:       signals_on.append("VWAP(w=1.0)")
        if not self.args.no_ddqn:       signals_on.append("DDQN(w=1.0)")
        print(f"  Signals  : {' + '.join(signals_on)}")
        print(f"  Threshold: {self.args.threshold:.0%} agreement required")
        print(f"  Capital  : ₹{self.args.capital:,.0f}  "
              f"SL={self.args.stop_loss:.0%}  TP={self.args.take_profit:.0%}")
        print(bold(f"{'═'*64}"))
        print()

        self.feed.stream_bars(
            callback         = self._on_bar,
            interval_minutes = self.args.interval,
            max_bars         = self.args.max_bars,
            warmup_bars      = 30,
            wait_for_market  = not (self.args.dry_run or self.args.no_wait),
            dry_run          = self.args.dry_run,
        )
        self._print_summary()

    def _on_bar(self, df) -> None:
        import pandas as pd
        df = df.copy().reset_index(drop=True)
        if "RSI" not in df.columns:
            df["RSI"] = compute_rsi(df["Close"])

        ts    = str(df.iloc[-1].get("Date", now_ist().isoformat()))
        close = float(df.iloc[-1]["Close"])
        rsi   = float(df.iloc[-1]["RSI"]) if "RSI" in df.columns else 50.0

        # ── detect new day → reset stateful signals ────────────────────────
        date_str = ts[:10]
        if date_str != self._last_date:
            self._last_date = date_str
            self.engine.reset_daily()

        # ── forced exit check (SL/TP) ──────────────────────────────────────
        risk_override = ""
        if self._position != 0 and self._entry_price > 0:
            risk_override = self.risk.check_open_position(
                self._entry_price, close, self._position
            )
            if risk_override:
                self._close_position(close, ts, reason=risk_override)

        # ── consensus evaluation ───────────────────────────────────────────
        result: ConsensusResult = self.engine.evaluate(df, timestamp=ts)
        ai     = result.final_action

        # ── close position on flip ─────────────────────────────────────────
        if ai == ACTION_BUY  and self._position == -1:
            self._close_position(close, ts, reason="signal")
        elif ai == ACTION_SELL and self._position == 1:
            self._close_position(close, ts, reason="signal")

        # ── open new position ──────────────────────────────────────────────
        risk_blocked, risk_reason = False, ""
        if (ai in (ACTION_BUY, ACTION_SELL)) and self._position == 0:
            allowed, risk_reason = self.risk.allow_new_trade()
            if not allowed:
                risk_blocked = True
            else:
                self._open_position(ai, close, ts)

        self._bar_count += 1
        self._print_bar(ts, close, rsi, result, risk_blocked, risk_reason)

    # ── order helpers ──────────────────────────────────────────────────────────
    def _open_position(self, action: int, price: float, ts: str) -> None:
        qty = self.risk.position_size(self._equity, price)
        self.executor.place_order(self.ticker, action, qty, price)
        self.risk.open_position()
        self._position    = 1 if action == ACTION_BUY else -1
        self._entry_price = price
        self._quantity    = qty
        side = green("BUY ▲") if action == ACTION_BUY else red("SELL ▼")
        print(f"  ┌─ ORDER OPEN   {side}  {qty} × ₹{price:.2f}  "
              f"= ₹{qty*price:,.2f}  [{ts}]")

    def _close_position(self, price: float, ts: str, reason: str) -> None:
        if self._position == 0:
            return
        close_action = ACTION_SELL if self._position == 1 else ACTION_BUY
        self.executor.place_order(self.ticker, close_action, self._quantity, price)

        pnl = self._position * (price - self._entry_price) / max(self._entry_price, 1e-9)
        self._equity *= (1 + pnl - self.cfg.transaction_cost)
        self.risk.record_trade(pnl, exit_reason=reason)

        pnl_str = green(f"+{pnl*100:.2f}%") if pnl >= 0 else red(f"{pnl*100:.2f}%")
        self._trades.append({"pnl": pnl, "reason": reason})
        print(f"  └─ ORDER CLOSE  {pnl_str}  equity=₹{self._equity:,.2f}  "
              f"reason={reason}  [{ts}]")

        self._position    = 0
        self._entry_price = 0.0
        self._quantity    = 0

    # ── console output ─────────────────────────────────────────────────────────
    def _print_bar(
        self, ts: str, close: float, rsi: float,
        r: ConsensusResult, risk_blocked: bool, risk_reason: str,
    ) -> None:
        # signal summary on one line
        sig_parts = []
        icons = {ACTION_BUY: "▲", ACTION_SELL: "▼", ACTION_HOLD: "─"}
        for s in r.signals:
            col = (green if s.action == ACTION_BUY else
                   red   if s.action == ACTION_SELL else dim)
            sig_parts.append(col(f"{s.name[0]}:{icons[s.action]}"))

        sigs_str = " ".join(sig_parts)
        conf_str = f"{_conf_bar(r.confidence)} {r.confidence:.0%}"

        if risk_blocked:
            consensus_str = dim(f"BLOCKED ({risk_reason})")
        else:
            col = (green if r.final_action == ACTION_BUY else
                   red   if r.final_action == ACTION_SELL else dim)
            consensus_str = col(bold(f"► {r.label}"))

        pos_str = (green("LONG ") if self._position == 1 else
                   red("SHORT") if self._position == -1 else dim("FLAT "))
        pnl = (self._equity / self.args.capital - 1) * 100
        pnl_str = green(f"{pnl:+.2f}%") if pnl >= 0 else red(f"{pnl:+.2f}%")

        print(
            f"{dim(f'[{ts[11:19]}]')}  {cyan(f'{self.ticker:<14}')}  "
            f"₹{close:>8,.2f}  RSI {rsi:>5.1f}  "
            f"[{sigs_str}]  {conf_str}  │{pos_str}│  "
            f"{consensus_str}  eq=₹{self._equity:>10,.2f} {pnl_str}"
        )

        # detail lines only when action taken
        if r.final_action != ACTION_HOLD and not risk_blocked:
            for s in r.signals:
                icon = "✓" if s.action == r.final_action else ("✗" if s.action != ACTION_HOLD else "~")
                col  = green if icon == "✓" else (red if icon == "✗" else dim)
                print(f"  {col(icon)} {s.name:<12} {s.label:<5}  {dim(s.reason[:55])}")
            print()

    def _print_summary(self) -> None:
        trades    = self._trades
        wins      = [t for t in trades if t["pnl"] > 0]
        win_rate  = len(wins) / len(trades) * 100 if trades else 0.0
        pnl_total = (self._equity / self.args.capital - 1) * 100

        print()
        print(bold(f"╔{'═'*50}╗"))
        print(bold(f"║  Consensus Session Summary  │  {self.ticker:<14}  ║"))
        print(bold(f"╠{'═'*50}╣"))
        print(f"  Bars processed          {self._bar_count}")
        print(f"  Trades executed         {len(trades)}")
        print(f"  Win rate                {win_rate:.1f}%")
        print(f"  Final equity            ₹{self._equity:,.2f}")
        print(f"  P&L                     {pnl_total:+.2f}%")
        print(bold(f"╚{'═'*50}╝"))


def run_ticker(ticker: str, args: argparse.Namespace) -> None:
    trader = ConsensusTrader(ticker, args)
    try:
        trader.run()
    except KeyboardInterrupt:
        print(f"\n[consensus_trade] {ticker} interrupted.")


def main() -> None:
    args    = parse_args()
    tickers = [t if "." in t else t + ".NS" for t in args.ticker]

    if len(tickers) == 1:
        run_ticker(tickers[0], args)
    else:
        threads = [
            threading.Thread(target=run_ticker, args=(t, args), daemon=True)
            for t in tickers
        ]
        for th in threads:
            th.start()
        try:
            for th in threads:
                th.join()
        except KeyboardInterrupt:
            print("\n[consensus_trade] Shutting down all traders…")


if __name__ == "__main__":
    main()
