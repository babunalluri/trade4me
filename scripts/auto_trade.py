#!/usr/bin/env python3
"""
Autonomous AI Trading — CLI Entry Point
=======================================

The DDQN neural network makes every Buy/Sell/Hold call.
No LLM. No human input. Pure learned market intelligence.

Modes
-----
  paper   Simulate orders, track P&L locally (default, safe to test)
  live    Place real orders via Zerodha Kite Connect

Usage
-----
  # Paper trade — AI runs autonomously on Reliance, 5-min bars (dry-run)
  python scripts/auto_trade.py --ticker RELIANCE.NS --dry-run

  # Paper trade — LIVE market session (waits for 9:15 IST)
  python scripts/auto_trade.py --ticker TCS.NS --interval 5

  # Multiple stocks simultaneously
  python scripts/auto_trade.py --ticker RELIANCE.NS TCS.NS INFY.NS --dry-run

  # Real Kite orders (requires KITE_API_KEY + KITE_ACCESS_TOKEN env vars)
  python scripts/auto_trade.py --ticker RELIANCE.NS --mode live

  # Custom risk controls
  python scripts/auto_trade.py --ticker HDFCBANK.NS \\
      --stop-loss 0.015 --take-profit 0.03 --max-drawdown 0.08 --dry-run
"""

import argparse
import logging
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trade4me.auto_trader import AutoTrader
from trade4me.config import Config
from trade4me.risk_manager import RiskConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Autonomous DDQN AI trader for NSE / BSE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── core ──────────────────────────────────────────────────────────────────
    p.add_argument(
        "--ticker", nargs="+", default=["RELIANCE.NS"],
        help="One or more NSE tickers (e.g. RELIANCE.NS TCS.NS)",
    )
    p.add_argument(
        "--mode", choices=["paper", "live"], default="paper",
        help="'paper' = simulate orders (default)  |  'live' = real Kite orders",
    )
    p.add_argument(
        "--interval", type=int, default=5,
        help="Bar interval in minutes (default: 5)",
    )
    p.add_argument(
        "--weights-dir", default="runs/weights",
        help="Directory containing per-ticker .pt weight files (default: runs/weights/)",
    )
    p.add_argument(
        "--weights", default=None,
        help="Single weights file (overrides --weights-dir for single-ticker runs)",
    )

    # ── run control ───────────────────────────────────────────────────────────
    p.add_argument("--dry-run", action="store_true",
                   help="Replay last 30 days at full speed (no real-time wait)")
    p.add_argument("--max-bars", type=int, default=None,
                   help="Stop after N bars")
    p.add_argument("--no-wait", action="store_true",
                   help="Skip market-hours check")
    p.add_argument("--log-dir", default="runs/auto",
                   help="Output directory for signal logs (default: runs/auto/)")

    # ── risk parameters ───────────────────────────────────────────────────────
    p.add_argument("--stop-loss", type=float, default=0.02,
                   help="Stop-loss fraction (default: 0.02 = 2%%)")
    p.add_argument("--take-profit", type=float, default=0.04,
                   help="Take-profit fraction (default: 0.04 = 4%%)")
    p.add_argument("--max-drawdown", type=float, default=0.10,
                   help="Max portfolio drawdown before halting (default: 0.10 = 10%%)")
    p.add_argument("--daily-loss", type=float, default=0.03,
                   help="Daily loss limit fraction (default: 0.03 = 3%%)")
    p.add_argument("--position-size", type=float, default=0.10,
                   help="Fraction of capital per trade (default: 0.10 = 10%%)")
    p.add_argument("--capital", type=float, default=10_000.0,
                   help="Starting capital in INR (default: 10000)")

    # ── Kite ──────────────────────────────────────────────────────────────────
    p.add_argument("--kite-token", type=int, default=None,
                   help="Zerodha instrument token (for live mode)")

    # ── misc ──────────────────────────────────────────────────────────────────
    p.add_argument("--verbose", action="store_true")

    return p.parse_args()


def build_risk(args: argparse.Namespace) -> RiskConfig:
    return RiskConfig(
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        max_drawdown_pct=args.max_drawdown,
        daily_loss_limit_pct=args.daily_loss,
        position_size_pct=args.position_size,
    )


def run_single(ticker: str, args: argparse.Namespace) -> None:
    weights = args.weights or (
        Path(args.weights_dir) / f"{ticker.replace('.','_')}.pt"
    )
    cfg = Config(initial_capital=args.capital)
    risk_cfg = build_risk(args)

    trader = AutoTrader(
        ticker=ticker,
        weights_path=str(weights),
        mode=args.mode,
        interval_minutes=args.interval,
        cfg=cfg,
        risk_cfg=risk_cfg,
        instrument_token=args.kite_token,
        log_dir=args.log_dir,
    )
    try:
        trader.run(
            dry_run=args.dry_run,
            max_bars=args.max_bars,
            wait_for_market=not args.no_wait,
        )
    except KeyboardInterrupt:
        print(f"\n[auto_trade] {ticker} interrupted.")
        trader.stop()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    tickers = [t if t.endswith((".NS", ".BO")) else t + ".NS" for t in args.ticker]

    if args.mode == "live":
        print("\n" + "!"*60)
        print("  ⚠️  LIVE MODE — REAL MONEY ORDERS WILL BE PLACED")
        print("  Make sure KITE_API_KEY and KITE_ACCESS_TOKEN are set.")
        print("  Press Ctrl+C within 5 seconds to abort.")
        print("!"*60 + "\n")
        try:
            import time; time.sleep(5)
        except KeyboardInterrupt:
            print("Aborted.")
            return

    if len(tickers) == 1:
        run_single(tickers[0], args)
    else:
        threads = []
        for ticker in tickers:
            t = threading.Thread(
                target=run_single,
                args=(ticker, args),
                name=f"auto-{ticker}",
                daemon=True,
            )
            threads.append(t)
            t.start()
            print(f"[auto_trade] Started autonomous trader for {ticker}")

        try:
            for t in threads:
                t.join()
        except KeyboardInterrupt:
            print("\n[auto_trade] Shutting down all traders…")


if __name__ == "__main__":
    main()
