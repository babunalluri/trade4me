#!/usr/bin/env python3
"""
Batch (Offline) DDQN Trainer for NSE Stocks
============================================

Downloads historical OHLCV data from yfinance, saves it to a temporary CSV,
then runs PROPER multi-episode training using the TradingEnv + DDQNTrader.train()
loop — which does many gradient updates per episode and random episode starts.

This is much more effective than live_train.py for bootstrapping a new stock
because the same data is replayed across many episodes.

Usage
-----
  # Train Yes Bank — 200 episodes on 60 days of 5-min bars
  python scripts/batch_train.py --ticker YESBANK.NS --interval 5m --episodes 200

  # Train with daily bars for 2 years (much more data, good for swing trading)
  python scripts/batch_train.py --ticker YESBANK.NS --interval 1d --episodes 300

  # Resume training (loads existing weights, continues from where it left off)
  python scripts/batch_train.py --ticker YESBANK.NS --interval 5m --episodes 100 --resume

  # Custom hyperparameters
  python scripts/batch_train.py --ticker YESBANK.NS --interval 1d \\
      --episodes 500 --lr 3e-4 --batch-size 128
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import yfinance as yf

from trade4me.config import Config
from trade4me.ddqn_trader import DDQNTrader, compute_all_features
from trade4me.environment import TradingEnv
from trade4me.utils import episode_summary, set_seed


# yfinance max look-back per interval
_MAX_PERIOD = {
    "1m":  "7d",
    "2m":  "60d",
    "5m":  "60d",
    "15m": "60d",
    "30m": "60d",
    "60m": "730d",
    "1h":  "730d",
    "1d":  "5y",
    "1wk": "10y",
    "1mo": "max",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline episodic DDQN trainer — downloads data then trains",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ticker",   default="YESBANK.NS", help="NSE ticker (default: YESBANK.NS)")
    p.add_argument("--interval", default="1d",         help="Bar interval: 1m 5m 15m 1d etc (default: 1d)")
    p.add_argument("--period",   default=None,         help="Override fetch period (e.g. 60d, 2y). Auto-set if omitted.")
    p.add_argument("--episodes", type=int, default=200, help="Training episodes (default: 200)")
    p.add_argument("--lr",       type=float, default=None)
    p.add_argument("--gamma",    type=float, default=None)
    p.add_argument("--epsilon-start", type=float, default=None)
    p.add_argument("--batch-size",    type=int,   default=None)
    p.add_argument("--capital",  type=float, default=10_000.0)
    p.add_argument("--weights",      default=None, help="Custom output weights path")
    p.add_argument("--init-weights", default=None,
                   help="Load initial weights from this path (transfer learning). "
                        "Saves to --weights (or default ticker path), NOT to init-weights.")
    p.add_argument("--resume",       action="store_true", help="Load existing weights before training")
    p.add_argument("--transaction-cost", type=float, default=0.0,
                   help="Transaction cost fraction for training env (default: 0.0). "
                        "Set 0 to remove Hold bias during training; real costs apply in live trading.")
    p.add_argument("--seed",         type=int, default=42)
    p.add_argument("--quiet",    action="store_true")
    p.add_argument("--data-dir", default="data/downloaded", help="Where to save downloaded CSVs")
    p.add_argument("--early-stop", type=int, default=3,
                   help="Stop if avg10 reward doesn't improve for N×10 episodes (default: 3). 0=off")
    return p.parse_args()


def download_data(ticker: str, interval: str, period: str) -> pd.DataFrame:
    print(f"\n[batch_train] Downloading {ticker}  interval={interval}  period={period} ...")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker} (period={period}, interval={interval})")
    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    df = df.reset_index()
    # Normalise date column name
    date_col = "Datetime" if "Datetime" in df.columns else "Date"
    df = df.rename(columns={date_col: "Date"})
    df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()
    # Add technical indicators so TradingEnv gets pre-computed features
    df = compute_all_features(df)
    print(f"[batch_train] Downloaded {len(df)} bars  ({df['Date'].iloc[0]} → {df['Date'].iloc[-1]})")
    return df


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[batch_train] Saved → {path}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    ticker_safe = args.ticker.replace(".", "_")
    period      = args.period or _MAX_PERIOD.get(args.interval, "1y")

    # ── download ──────────────────────────────────────────────────────────────
    df = download_data(args.ticker, args.interval, period)
    csv_path = Path(args.data_dir) / f"{ticker_safe}_{args.interval}.csv"
    save_csv(df, csv_path)

    # ── build config ──────────────────────────────────────────────────────────
    weights_path = args.weights or f"runs/weights/{ticker_safe}.pt"
    cfg = Config(
        data_path       = str(csv_path),
        weights_path    = weights_path,
        initial_capital = args.capital,
        episodes        = args.episodes,
    )
    if args.lr:           cfg.lr            = args.lr
    if args.gamma:        cfg.gamma         = args.gamma
    if args.epsilon_start:cfg.epsilon_start = args.epsilon_start
    if args.batch_size:   cfg.batch_size    = args.batch_size

    # ── build environment ─────────────────────────────────────────────────────
    # Use 0 transaction cost during training to prevent Hold bias.
    # The model needs to learn direction; real broker costs apply only in live trading.
    train_txcost = args.transaction_cost  # default 0.0
    env = TradingEnv(
        str(csv_path),
        transaction_cost=train_txcost,
        initial_capital=cfg.initial_capital,
        episode_len=cfg.episode_len,
    )

    # ── build agent ───────────────────────────────────────────────────────────
    # Determine starting epsilon: higher for fresh/transfer, lower for resume
    is_transfer = bool(args.init_weights)
    is_resuming = args.resume and not is_transfer
    if args.epsilon_start:
        eps_start = args.epsilon_start
    elif is_resuming:
        eps_start = 0.3   # partial exploration when resuming same stock
    elif is_transfer:
        eps_start = 0.7   # more exploration when starting from a different model
    else:
        eps_start = cfg.epsilon_start  # 1.0 fresh start

    agent = DDQNTrader(
        state_dim       = cfg.state_dim,
        action_dim      = cfg.action_dim,
        lr              = cfg.lr,
        gamma           = cfg.gamma,
        epsilon_start   = eps_start,
        epsilon_end     = cfg.epsilon_end,
        epsilon_decay   = cfg.epsilon_decay,
        batch_size      = cfg.batch_size,
        target_update_freq = cfg.target_update_freq,
        replay_capacity = cfg.replay_capacity,
        weights_path    = weights_path,
    )

    # ── load initial weights ──────────────────────────────────────────────────
    if args.init_weights:
        # Transfer learning: load from a different model, save to ticker-specific path.
        # Checkpoints are saved as {"online_net": state_dict, "target_net": ..., ...}
        import torch as _torch
        init_path = Path(args.init_weights)
        if init_path.exists():
            ckpt = _torch.load(init_path, map_location="cpu")
            # Support both full checkpoint dict and bare state_dict
            net_sd = ckpt.get("online_net", ckpt)
            agent.online_net.load_state_dict(net_sd)
            agent.target_net.load_state_dict(net_sd)
            print(f"[batch_train] Transfer from {init_path}  → save to {weights_path}  ε={agent.epsilon:.3f}")
        else:
            print(f"[batch_train] WARNING: --init-weights '{init_path}' not found. Starting fresh.")
    elif is_resuming and Path(weights_path).exists():
        agent.load_weights()
        print(f"[batch_train] Resumed from {weights_path}  ε={agent.epsilon:.3f}")

    # ── train ─────────────────────────────────────────────────────────────────
    print(f"\n[batch_train] Starting {args.episodes} episodes on {len(df)} bars ...\n")
    rewards = agent.train(
        env,
        episodes            = cfg.episodes,
        max_steps           = cfg.max_steps_per_episode,
        save_every          = cfg.save_every,
        verbose             = not args.quiet,
        early_stop_patience = args.early_stop,
    )

    # ── save + summary ────────────────────────────────────────────────────────
    agent.save_weights()
    summary = episode_summary(rewards)

    print("\n══════════════════════════════════════════════════")
    print(f"  Batch Training Summary  │  {args.ticker}")
    print("══════════════════════════════════════════════════")
    for k, v in summary.items():
        print(f"  {k:<24} {v:.4f}" if isinstance(v, float) else f"  {k:<24} {v}")
    print(f"  {'Weights saved':<24} {weights_path}")
    print("══════════════════════════════════════════════════\n")

    summary_path = Path(weights_path).with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
