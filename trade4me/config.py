"""
Centralised hyperparameter configuration for trade4me.

All training and inference settings live here so that experiments are
reproducible and easy to override without touching model code.

Usage
-----
    from trade4me.config import Config
    cfg = Config()                       # defaults
    cfg = Config(lr=5e-4, episodes=300)  # override

    from trade4me.config import load_config
    cfg = load_config("configs/run_v2.json")

Indian market presets
---------------------
    from trade4me.config import IndianMarketConfig
    cfg = IndianMarketConfig.nifty50_intraday()   # 5-min bars, high capital
    cfg = IndianMarketConfig.swing_trade()         # daily bars, medium capital
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    # ── Model ──────────────────────────────────────────────────────────────
    state_dim: int = 10         # [Open, High, Low, Close, Volume, RSI, MACD, MACDhist, BB%B, BBW]
    action_dim: int = 3         # Buy, Sell, Hold
    hidden_dim: int = 128       # neurons in shared FC layers

    # ── Training ───────────────────────────────────────────────────────────
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    batch_size: int = 64
    target_update_freq: int = 100
    replay_capacity: int = 50_000
    episodes: int = 500
    max_steps_per_episode: int = 1_000
    save_every: int = 50

    # ── Environment ────────────────────────────────────────────────────────
    transaction_cost: float = 0.001   # 0.1% per leg (STT + brokerage approx)
    initial_capital: float = 10_000.0 # INR
    episode_len: Optional[int] = None # None → full time-series per episode

    # ── Live training (NSE) ────────────────────────────────────────────────
    ticker: str = "RELIANCE.NS"       # default NSE ticker
    interval_minutes: int = 5         # bar interval for live training
    warmup_bars: int = 30             # bars needed before first signal
    live_save_every: int = 20         # save weights every N live bars

    # ── I/O ────────────────────────────────────────────────────────────────
    weights_path: str = "runs/weights/ddqn_weights.pt"
    data_path: str = "data/downloaded"   # base dir for auto-downloaded CSVs
    log_dir: str = "runs/training"

    # ── Reproducibility ────────────────────────────────────────────────────
    seed: int = 42

    def to_json(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        print(f"[Config] Saved → {path}")

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with open(path) as f:
            data = json.load(f)
        return cls(**data)

    def __repr__(self) -> str:
        lines = ["Config("]
        for k, v in asdict(self).items():
            lines.append(f"  {k}={v!r},")
        lines.append(")")
        return "\n".join(lines)


def load_config(path: str | Path) -> Config:
    """Load a Config from a JSON file; falls back to defaults if file missing."""
    p = Path(path)
    if not p.exists():
        print(f"[Config] '{p}' not found — using defaults.")
        return Config()
    return Config.from_json(p)


class IndianMarketConfig:
    """Factory methods for common Indian market trading setups."""

    @staticmethod
    def nifty50_intraday() -> Config:
        """5-minute intraday bars on large-cap NSE stocks.
        High capital, tight epsilon for near-optimal exploration.
        """
        return Config(
            ticker="RELIANCE.NS",
            interval_minutes=5,
            initial_capital=100_000.0,    # ₹1 lakh
            transaction_cost=0.0005,      # discount broker (e.g. Zerodha)
            lr=5e-4,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay=0.998,
            batch_size=64,
            replay_capacity=20_000,
            live_save_every=12,           # save every ~1 hour (12 × 5 min)
            weights_path="runs/weights/intraday.pt",
            log_dir="runs/training/intraday",
        )

    @staticmethod
    def swing_trade() -> Config:
        """Daily bars — suitable for multi-day swing trading signals."""
        return Config(
            ticker="TCS.NS",
            interval_minutes=1440,        # 1440 min = 1 day
            initial_capital=50_000.0,     # ₹50k
            transaction_cost=0.001,
            lr=1e-3,
            gamma=0.995,
            epsilon_start=1.0,
            epsilon_end=0.08,
            epsilon_decay=0.99,
            batch_size=32,
            replay_capacity=5_000,
            live_save_every=5,
            weights_path="runs/weights/swing.pt",
            log_dir="runs/training/swing",
        )

    @staticmethod
    def scalping() -> Config:
        """1-minute scalping — aggressive exploration, small capital per trade."""
        return Config(
            ticker="NIFTY50.NS",
            interval_minutes=1,
            initial_capital=25_000.0,
            transaction_cost=0.0003,
            lr=1e-3,
            gamma=0.95,
            epsilon_start=1.0,
            epsilon_end=0.1,
            epsilon_decay=0.999,
            batch_size=128,
            replay_capacity=100_000,
            live_save_every=30,
            weights_path="runs/weights/scalping.pt",
            log_dir="runs/training/scalping",
        )
