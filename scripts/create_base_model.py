#!/usr/bin/env python3
"""
Create a Universal NSE Base Model
==================================
Trains one DDQN model across multiple NSE stocks simultaneously.
The base model learns market-wide patterns (RSI, MACD, Bollinger) that
apply to any NSE stock — so new stocks only need 50 episodes of fine-tuning
instead of a full 200-episode run from scratch.

How it works
------------
Each episode randomly picks one of the training stocks and runs the DDQN
on that stock's data. Over many episodes the model sees diverse market
conditions (IT bull runs, banking corrections, commodity cycles) and learns
patterns that generalise across NSE.

Usage
-----
  # Build base model from the 5 pre-trained stocks (fast — reuses existing data)
  python scripts/create_base_model.py

  # Add more stocks to the base model
  python scripts/create_base_model.py --tickers RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS ICICIBANK.NS MAHABANK.NS NMDC.NS

  # Force retrain from scratch
  python scripts/create_base_model.py --no-resume
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path
from typing import List, Optional

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import yfinance as yf

from trade4me.config import Config
from trade4me.ddqn_trader import DDQNTrader, compute_all_features
from trade4me.environment import TradingEnv
from trade4me.utils import set_seed

BASE_WEIGHTS = "runs/weights/base_model.pt"

_MAX_PERIOD = {
    "1d": "5y", "5m": "60d", "1h": "730d",
}


def fetch_or_load(ticker: str, interval: str, data_dir: Path) -> Optional[pd.DataFrame]:
    ticker_safe = ticker.replace(".", "_")
    csv_path    = data_dir / f"{ticker_safe}_{interval}.csv"

    if csv_path.exists():
        print(f"  [cache] {ticker} ← {csv_path.name}")
        return pd.read_csv(csv_path)

    period = _MAX_PERIOD.get(interval, "5y")
    print(f"  [download] {ticker}  interval={interval}  period={period}")
    try:
        df = yf.download(ticker, period=period, interval=interval,
                         auto_adjust=True, progress=False)
        if df.empty:
            print(f"  [warn] No data for {ticker} — skipping")
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]
        df = df.reset_index()
        date_col = "Datetime" if "Datetime" in df.columns else "Date"
        df = df.rename(columns={date_col: "Date"})
        df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna()
        df = compute_all_features(df)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        return df
    except Exception as e:
        print(f"  [error] {ticker}: {e}")
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build universal NSE base model")
    p.add_argument("--tickers", nargs="+", default=[
        "MAHABANK.NS", "NMDC.NS",
    ], help="Stocks to train on")
    p.add_argument("--interval",  default="1d",  help="Bar interval (default: 1d)")
    p.add_argument("--episodes",  type=int, default=300, help="Total episodes across all stocks")
    p.add_argument("--no-resume", action="store_true", help="Train from scratch (ignore existing base model)")
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--data-dir",  default="data/downloaded")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cfg  = Config()
    data_dir = Path(args.data_dir)

    print(f"\n{'═'*60}")
    print(f"  Building NSE Base Model")
    print(f"{'═'*60}")
    print(f"  Stocks   : {', '.join(args.tickers)}")
    print(f"  Interval : {args.interval}")
    print(f"  Episodes : {args.episodes}")
    print(f"  Output   : {BASE_WEIGHTS}\n")

    # ── load / download all data ───────────────────────────────────────────────
    print("Fetching data...")
    envs: List[TradingEnv] = []
    labels: List[str]      = []
    for ticker in args.tickers:
        df = fetch_or_load(ticker, args.interval, data_dir)
        if df is None or len(df) < 60:
            continue
        tmp_csv = data_dir / f"{ticker.replace('.','_')}_{args.interval}.csv"
        env = TradingEnv(str(tmp_csv),
                         transaction_cost=cfg.transaction_cost,
                         initial_capital=cfg.initial_capital,
                         episode_len=cfg.episode_len)
        envs.append(env)
        labels.append(ticker)

    if not envs:
        print("No usable data found. Aborting.")
        sys.exit(1)

    print(f"\nTraining on {len(envs)} stocks: {', '.join(labels)}")

    # ── build agent ───────────────────────────────────────────────────────────
    agent = DDQNTrader(
        state_dim          = cfg.state_dim,
        action_dim         = cfg.action_dim,
        lr                 = cfg.lr,
        gamma              = cfg.gamma,
        epsilon_start      = 1.0,
        epsilon_end        = cfg.epsilon_end,
        epsilon_decay      = cfg.epsilon_decay,
        batch_size         = cfg.batch_size,
        target_update_freq = cfg.target_update_freq,
        replay_capacity    = cfg.replay_capacity,
        weights_path       = BASE_WEIGHTS,
    )

    if not args.no_resume and Path(BASE_WEIGHTS).exists():
        agent.load_weights()
        agent.epsilon = max(agent.epsilon, 0.3)   # always keep some exploration
        print(f"\n[base_model] Resumed from {BASE_WEIGHTS}  ε={agent.epsilon:.3f}")

    # ── multi-stock training loop ─────────────────────────────────────────────
    print(f"\n{'─'*60}")
    all_rewards: List[float] = []
    for ep in range(1, args.episodes + 1):
        env   = random.choice(envs)
        label = labels[envs.index(env)]
        state = env.reset()
        ep_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            agent._update()
            state      = next_state
            ep_reward += reward

        agent.decay_epsilon()
        all_rewards.append(ep_reward)

        if ep % 10 == 0:
            avg10 = np.mean(all_rewards[-10:])
            wins  = sum(1 for r in all_rewards[-10:] if r > 0)
            print(f"Episode {ep:>4}/{args.episodes}  "
                  f"reward={ep_reward:+.4f}  avg10={avg10:+.4f}  "
                  f"win={wins}/10  ε={agent.epsilon:.4f}  stock={label}")

        if ep % 50 == 0:
            agent.save_weights()

    # ── final save ────────────────────────────────────────────────────────────
    agent.save_weights()
    win_rate = sum(1 for r in all_rewards if r > 0) / len(all_rewards)
    mean_r   = float(np.mean(all_rewards))

    print(f"\n{'═'*60}")
    print(f"  Base Model Ready")
    print(f"{'═'*60}")
    print(f"  Episodes    : {args.episodes}")
    print(f"  Win rate    : {win_rate*100:.1f}%")
    print(f"  Mean reward : {mean_r:+.4f}")
    print(f"  Saved to    : {BASE_WEIGHTS}")
    print(f"{'═'*60}\n")
    print(f"  Now fine-tune any stock in ~50 episodes:")
    print(f"  python scripts/batch_train.py --ticker NEWSTOCK.NS \\")
    print(f"      --interval 5m --episodes 50 \\")
    print(f"      --weights {BASE_WEIGHTS} --resume\n")

    summary = {"episodes": args.episodes, "win_rate": win_rate,
               "mean_reward": mean_r, "stocks": labels}
    Path(BASE_WEIGHTS).with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
