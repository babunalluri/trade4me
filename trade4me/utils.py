"""
Miscellaneous utilities: logging, seeding, metrics, CSV helpers.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Performance metrics
# ──────────────────────────────────────────────────────────────────────────────

def sharpe_ratio(returns: List[float] | np.ndarray, risk_free: float = 0.0) -> float:
    """Annualised Sharpe ratio (assumes daily returns, 252 trading days)."""
    r = np.asarray(returns, dtype=float)
    excess = r - risk_free
    std = excess.std()
    if std == 0:
        return 0.0
    return float(np.sqrt(252) * excess.mean() / std)


def max_drawdown(equity_curve: List[float] | np.ndarray) -> float:
    """Maximum peak-to-trough drawdown as a fraction (e.g. −0.15 = −15 %)."""
    eq = np.asarray(equity_curve, dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.where(peak > 0, peak, 1)
    return float(dd.min())


def win_rate(rewards: List[float] | np.ndarray) -> float:
    """Fraction of steps where reward > 0."""
    r = np.asarray(rewards, dtype=float)
    if len(r) == 0:
        return 0.0
    return float((r > 0).mean())


def episode_summary(episode_rewards: List[float]) -> dict:
    """Return a dict of aggregate statistics over all episode rewards."""
    r = np.asarray(episode_rewards, dtype=float)
    return {
        "episodes": len(r),
        "total_reward": float(r.sum()),
        "mean_reward": float(r.mean()),
        "std_reward": float(r.std()),
        "best_episode": float(r.max()),
        "worst_episode": float(r.min()),
        "sharpe": sharpe_ratio(r),
        "win_rate": win_rate(r),
    }


# ──────────────────────────────────────────────────────────────────────────────
# CSV helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_ohlcv(path: str | Path, date_col: Optional[str] = "Date") -> pd.DataFrame:
    """Load an OHLCV CSV, parse dates, and sort ascending."""
    df = pd.read_csv(path)
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    return df


def save_trade_log(records: List[dict], path: str | Path) -> None:
    """Persist a list of trade-log dicts to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    print(f"[utils] Trade log saved → {path}")
