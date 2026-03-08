#!/usr/bin/env python3
"""
Live Training Entry-Point for Indian Stock Market (NSE / BSE)
=============================================================

Connects to live NSE data via yfinance and trains the DDQN agent
bar-by-bar, every N minutes, during market hours (9:15 – 15:30 IST).

Usage
-----
# Single stock — live mode (runs during market hours)
python scripts/live_train.py --ticker RELIANCE.NS --interval 5

# Dry run (replays last 30 days at full speed — no waiting)
python scripts/live_train.py --ticker TCS.NS --interval 5 --dry-run --max-bars 200

# Multiple stocks in parallel threads
python scripts/live_train.py --ticker RELIANCE.NS TCS.NS INFY.NS --interval 15 --dry-run

# Daily bars (useful for EOD training)
python scripts/live_train.py --ticker NIFTY50.NS --interval 1440 --dry-run

# Override hyperparameters
python scripts/live_train.py --ticker HDFCBANK.NS --interval 5 \\
    --lr 5e-4 --epsilon-start 0.8 --capital 50000 --dry-run
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trade4me.config import Config
from trade4me.live_trainer import LiveTrainer, MultiTickerLiveTrainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Live DDQN training on NSE / BSE stocks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── ticker / feed ─────────────────────────────────────────────────────────
    p.add_argument(
        "--ticker", nargs="+", default=["RELIANCE.NS"],
        metavar="TICKER",
        help="One or more NSE tickers (e.g. RELIANCE.NS TCS.NS). "
             "Append .NS for NSE, .BO for BSE.",
    )
    p.add_argument(
        "--interval", type=int, default=5,
        metavar="MINUTES",
        help="Bar interval in minutes (1, 5, 15, 60, 1440). Default: 5",
    )

    # ── run control ───────────────────────────────────────────────────────────
    p.add_argument("--dry-run", action="store_true",
                   help="Replay historical data at full speed (no real-time waiting)")
    p.add_argument("--max-bars", type=int, default=None,
                   help="Stop after N bars per ticker")
    p.add_argument("--no-wait", action="store_true",
                   help="Skip market-hours check (start immediately)")
    p.add_argument("--save-every", type=int, default=20,
                   help="Save weights every N bars (default: 20)")

    # ── weights / logging ─────────────────────────────────────────────────────
    p.add_argument("--weights", default=None,
                   help="Weights file path (default: runs/weights/<TICKER>.pt)")
    p.add_argument("--log-dir", default="runs/training",
                   help="Directory for trade logs and metrics (default: runs/training/)")
    p.add_argument("--no-resume", action="store_true",
                   help="Start training from scratch (ignore existing weights)")

    # ── hyperparameter overrides ──────────────────────────────────────────────
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--epsilon-start", type=float, default=None)
    p.add_argument("--epsilon-end", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--capital", type=float, default=None,
                   help="Starting capital in INR (default: 10000)")
    p.add_argument("--cost", type=float, default=None,
                   help="Transaction cost fraction (default: 0.001 = 0.1%%)")

    # ── misc ──────────────────────────────────────────────────────────────────
    p.add_argument("--config", default=None,
                   help="Path to a JSON config file")
    p.add_argument("--verbose", action="store_true",
                   help="Enable DEBUG logging")

    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_json(args.config) if args.config else Config()
    if args.lr:            cfg.lr = args.lr
    if args.gamma:         cfg.gamma = args.gamma
    if args.epsilon_start: cfg.epsilon_start = args.epsilon_start
    if args.epsilon_end:   cfg.epsilon_end = args.epsilon_end
    if args.batch_size:    cfg.batch_size = args.batch_size
    if args.capital:       cfg.initial_capital = args.capital
    if args.cost:          cfg.transaction_cost = args.cost
    return cfg


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
    )

    cfg = build_config(args)
    tickers = [t if t.endswith((".NS", ".BO")) else t + ".NS" for t in args.ticker]

    # ── single ticker ─────────────────────────────────────────────────────────
    if len(tickers) == 1:
        ticker = tickers[0]
        weights_dir = Path(args.weights).parent if args.weights else Path("runs/weights")
        weights = args.weights or str(weights_dir / f"{ticker.replace('.','_')}.pt")
        Path(weights).parent.mkdir(parents=True, exist_ok=True)

        trainer = LiveTrainer(
            ticker=ticker,
            interval_minutes=args.interval,
            cfg=cfg,
            weights_path=weights,
            log_dir=args.log_dir,
            auto_resume=not args.no_resume,
        )
        try:
            trainer.run(
                dry_run=args.dry_run,
                max_bars=args.max_bars,
                wait_for_market=not args.no_wait,
                save_every=args.save_every,
            )
        except KeyboardInterrupt:
            print("\n[live_train] Interrupted by user. Saving weights…")
            trainer.agent.save_weights()

    # ── multi-ticker parallel ─────────────────────────────────────────────────
    else:
        multi = MultiTickerLiveTrainer(
            tickers=tickers,
            interval_minutes=args.interval,
            weights_dir=args.weights or "runs/weights",
            cfg=cfg,
        )
        try:
            multi.run(dry_run=args.dry_run, max_bars=args.max_bars)
        except KeyboardInterrupt:
            print("\n[live_train] Interrupted. Saving all weights…")
            for trainer in multi.trainers.values():
                trainer.agent.save_weights()


if __name__ == "__main__":
    main()
