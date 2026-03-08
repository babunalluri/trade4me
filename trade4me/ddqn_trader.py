"""
DDQN Trader — Double Deep Q-Network for Buy / Sell / Hold signal generation.

Actions
-------
  0 → Buy
  1 → Sell
  2 → Hold

State vector (10 features)
---------------------------
  Idx  Feature              Normalisation
  ───  ───────────────────  ─────────────────────────────────────
   0   Open                 ÷ Close  (≈1.0)
   1   High                 ÷ Close  (≥1.0)
   2   Low                  ÷ Close  (≤1.0)
   3   Close                = 1.0 (anchor)
   4   Volume               ÷ rolling 20-bar max  → [0, 1]
   5   RSI(14)              ÷ 100                 → [0, 1]
   6   MACD line            ÷ Close               → small signed float
   7   MACD histogram       ÷ Close               → small signed float
   8   Bollinger %B         (close−lower)÷(upper−lower) → [0, 1]*
   9   Bollinger bandwidth  (upper−lower)÷Close         → >0

  * %B can exceed [0,1] during extreme moves — intentionally left unbounded
    so the network can detect breakouts.

Usage
-----
  # Inference only (weights already saved)
  from ddqn_trader import predict_action
  signal = predict_action("data/latest_bar.csv")   # "Buy" | "Sell" | "Hold"

  # Training loop
  from ddqn_trader import DDQNTrader
  agent = DDQNTrader(state_dim=10, action_dim=3)
  agent.train(env, episodes=500)
"""

from __future__ import annotations

import copy
import csv
import os
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ACTIONS = {0: "Buy", 1: "Sell", 2: "Hold"}
ACTION_IDX = {v: k for k, v in ACTIONS.items()}

DEFAULT_STATE_DIM = 10         # Open, High, Low, Close, Volume, RSI, MACD, MACDhist, BB%B, BBW
DEFAULT_ACTION_DIM = 3         # Buy, Sell, Hold
DEFAULT_WEIGHTS_PATH = Path("ddqn_weights.pt")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Neural network backbone
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    """Dueling DQN architecture for more stable Q-value estimation.

    The network splits into a *value stream* (how good is this state?) and an
    *advantage stream* (how much better is action a vs. average?) and combines
    them using the dueling formula:
        Q(s,a) = V(s) + A(s,a) − mean_a'[A(s,a')]
    """

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        # Value stream
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Advantage stream
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value = self.value_head(shared)                       # (B, 1)
        advantage = self.advantage_head(shared)               # (B, A)
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q                                              # (B, A)


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------
@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size circular buffer for experience replay."""

    def __init__(self, capacity: int = 50_000) -> None:
        self._buffer: deque[Transition] = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self._buffer, batch_size)

    def __len__(self) -> int:
        return len(self._buffer)


# ---------------------------------------------------------------------------
# Reward / P&L utility
# ---------------------------------------------------------------------------
def calculate_reward(
    action: int,
    entry_price: float,
    exit_price: float,
    position: int = 0,
    *,
    transaction_cost: float = 0.001,
    risk_free_rate: float = 0.0,
) -> float:
    """Compute a shaped reward signal based on realised P&L.

    Parameters
    ----------
    action:
        0 = Buy, 1 = Sell, 2 = Hold
    entry_price:
        Price at which the position was opened (or current close for Hold).
    exit_price:
        Price at the next time step.
    position:
        Current open position: +1 long, -1 short, 0 flat.
    transaction_cost:
        Fraction of trade value charged per round-trip leg (e.g. 0.001 = 0.1%).
    risk_free_rate:
        Per-step risk-free rate for opportunity cost shaping (default 0).

    Returns
    -------
    float
        Shaped reward:
        • Positive when the agent profits.
        • Penalises unnecessary trades via ``transaction_cost``.
        • Flat (0) reward for Hold when out of the market.
    """
    if entry_price <= 0:
        return 0.0

    pnl_pct = (exit_price - entry_price) / entry_price

    if action == 0:              # Buy — go / stay long
        reward = pnl_pct - transaction_cost
    elif action == 1:            # Sell — exit long / go short
        if position == 1:        # closing a long → realised profit
            reward = pnl_pct - transaction_cost
        else:                    # shorting
            reward = -pnl_pct - transaction_cost
    else:                        # Hold
        if position == 1:        # unrealised mark-to-market
            reward = pnl_pct - risk_free_rate
        elif position == -1:
            reward = -pnl_pct - risk_free_rate
        else:
            reward = 0.0         # flat, no exposure

    return float(reward)


def calculate_batch_rewards(
    df: pd.DataFrame,
    *,
    transaction_cost: float = 0.001,
) -> pd.Series:
    """Vectorised reward calculation over a DataFrame of trades.

    Expected columns: ``action`` (int 0/1/2), ``entry_price``, ``exit_price``,
    ``position`` (int +1/-1/0).

    Returns a ``pd.Series`` of per-step rewards aligned with ``df.index``.
    """
    required = {"action", "entry_price", "exit_price", "position"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame is missing columns: {missing}")

    rewards = []
    for row in df.itertuples(index=False):
        r = calculate_reward(
            row.action,
            row.entry_price,
            row.exit_price,
            row.position,
            transaction_cost=transaction_cost,
        )
        rewards.append(r)
    return pd.Series(rewards, index=df.index, name="reward")


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI — returns series in [0, 100]; NaN for first ``period`` rows."""
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD indicator (Gerald Appel, 1979).

    Returns a DataFrame with three columns:

    ``macd``      — MACD line      = EMA(fast) − EMA(slow)
    ``signal``    — Signal line    = EMA(macd, signal)
    ``histogram`` — MACD histogram = macd − signal

    All values are in the same units as ``close`` (price).
    Normalise by dividing by ``close`` before feeding into the network.
    """
    ema_fast = close.ewm(span=fast,   min_periods=fast,   adjust=False).mean()
    ema_slow = close.ewm(span=slow,   min_periods=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, min_periods=signal, adjust=False).mean()
    histogram   = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "histogram": histogram},
        index=close.index,
    )


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """Bollinger Bands (John Bollinger, 1983).

    Returns a DataFrame with four columns:

    ``upper``     — Upper band  = SMA + num_std × σ
    ``middle``    — Middle band = SMA(period)
    ``lower``     — Lower band  = SMA − num_std × σ
    ``pct_b``     — %B          = (close − lower) / (upper − lower)
                   Interpretation: 0 = at lower band, 1 = at upper band,
                   values outside [0,1] signal breakouts.
    ``bandwidth`` — Bandwidth   = (upper − lower) / middle
                   Measures volatility regime (wider = more volatile).
    """
    sma    = close.rolling(period, min_periods=period).mean()
    std    = close.rolling(period, min_periods=period).std(ddof=0)
    upper  = sma + num_std * std
    lower  = sma - num_std * std
    band_w = upper - lower
    pct_b  = (close - lower) / band_w.replace(0, np.nan)
    bandwidth = band_w / sma.replace(0, np.nan)
    return pd.DataFrame(
        {"upper": upper, "middle": sma, "lower": lower,
         "pct_b": pct_b, "bandwidth": bandwidth},
        index=close.index,
    )


def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute RSI, MACD, and Bollinger Bands and attach them to ``df``.

    Modifies a copy of ``df`` in-place and returns it.
    Input must have at minimum: ``Open``, ``High``, ``Low``, ``Close``, ``Volume``.
    """
    df = df.copy()
    close = df["Close"]

    if "RSI" not in df.columns:
        df["RSI"] = compute_rsi(close)

    macd = compute_macd(close)
    df["MACD"]      = macd["macd"]
    df["MACD_hist"] = macd["histogram"]

    bb = compute_bollinger_bands(close)
    df["BB_pct_b"]    = bb["pct_b"]
    df["BB_bandwidth"] = bb["bandwidth"]

    return df


def build_state_vector(
    df: pd.DataFrame,
    row_idx: int = -1,
    *,
    normalise: bool = True,
) -> np.ndarray:
    """Build a 10-feature state vector from an OHLCV DataFrame.

    Features
    --------
    0  Open          ÷ Close           (price-relative)
    1  High          ÷ Close
    2  Low           ÷ Close
    3  Close         = 1.0             (anchor)
    4  Volume        ÷ 20-bar max      → [0, 1]
    5  RSI(14)       ÷ 100             → [0, 1]
    6  MACD line     ÷ Close           → small signed float
    7  MACD histogram÷ Close           → small signed float
    8  Bollinger %B                    → [0, 1]*  (*can exceed during breakouts)
    9  Bollinger bandwidth ÷ Close     → >0

    Parameters
    ----------
    df:
        Must contain ``Open``, ``High``, ``Low``, ``Close``, ``Volume``.
        All indicators are auto-computed if not already present.
    row_idx:
        Bar index to extract (-1 = latest).
    normalise:
        If False, return raw (un-normalised) values.

    Returns
    -------
    np.ndarray, shape (10,)
    """
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col not in df.columns:
            raise ValueError(f"Missing required column: '{col}'")

    df = compute_all_features(df)
    row      = df.iloc[row_idx]
    close_ref = float(row["Close"])

    def _safe(val, fallback: float = 0.0) -> float:
        return fallback if (val is None or (isinstance(val, float) and np.isnan(val))) else float(val)

    if normalise and close_ref > 0:
        o   = _safe(row["Open"])  / close_ref
        h   = _safe(row["High"])  / close_ref
        l   = _safe(row["Low"])   / close_ref
        c   = 1.0

        vol_max = df["Volume"].rolling(20, min_periods=1).max().iloc[row_idx]
        v   = _safe(row["Volume"]) / vol_max if vol_max > 0 else 0.0

        rsi = _safe(row["RSI"], 50.0) / 100.0

        macd_n    = _safe(row["MACD"])      / close_ref
        macdh_n   = _safe(row["MACD_hist"]) / close_ref

        bb_pctb   = np.clip(_safe(row["BB_pct_b"],   0.5), -0.5, 1.5)
        bb_bw     = _safe(row["BB_bandwidth"], 0.02) / close_ref * close_ref
        # bandwidth is already (upper-lower)/sma, dimensionless — no extra division needed
        bb_bw     = _safe(row["BB_bandwidth"], 0.02)

    else:
        o, h, l, c = (float(row[k]) for k in ("Open", "High", "Low", "Close"))
        v       = float(row["Volume"])
        rsi     = _safe(row["RSI"], 50.0)
        macd_n  = _safe(row["MACD"])
        macdh_n = _safe(row["MACD_hist"])
        bb_pctb = _safe(row["BB_pct_b"],    0.5)
        bb_bw   = _safe(row["BB_bandwidth"], 0.02)

    return np.array([o, h, l, c, v, rsi, macd_n, macdh_n, bb_pctb, bb_bw],
                    dtype=np.float32)


# ---------------------------------------------------------------------------
# DDQN agent
# ---------------------------------------------------------------------------
class DDQNTrader:
    """Double DQN agent for trading.

    Double DQN decouples *action selection* (online net) from *action evaluation*
    (target net) to reduce the over-estimation bias of vanilla DQN:

        y = r + γ · Q_target(s', argmax_a Q_online(s', a))

    Parameters
    ----------
    state_dim:
        Size of the observation vector (default 6: OHLC + Volume + RSI).
    action_dim:
        Number of discrete actions (default 3: Buy / Sell / Hold).
    lr:
        Adam learning rate.
    gamma:
        Discount factor.
    epsilon_start / epsilon_end / epsilon_decay:
        ε-greedy exploration schedule.
    batch_size:
        Mini-batch size for gradient updates.
    target_update_freq:
        How many gradient steps between target-net hard updates.
    replay_capacity:
        Maximum transitions stored in the replay buffer.
    weights_path:
        File to load / save model weights.
    """

    def __init__(
        self,
        state_dim: int = DEFAULT_STATE_DIM,
        action_dim: int = DEFAULT_ACTION_DIM,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        target_update_freq: int = 100,
        replay_capacity: int = 50_000,
        weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.weights_path = Path(weights_path)

        # Networks
        self.online_net = QNetwork(state_dim, action_dim).to(DEVICE)
        self.target_net = QNetwork(state_dim, action_dim).to(DEVICE)
        self._sync_target()
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(replay_capacity)
        self._step_count = 0

    # ------------------------------------------------------------------
    # Weight management
    # ------------------------------------------------------------------
    def save_weights(self, path: Optional[Path | str] = None) -> None:
        """Persist online-net weights to disk."""
        save_path = Path(path) if path else self.weights_path
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "step_count": self._step_count,
            },
            save_path,
        )
        print(f"[DDQNTrader] Weights saved → {save_path}")

    def load_weights(self, path: Optional[Path | str] = None) -> None:
        """Load weights from disk (raises FileNotFoundError if missing)."""
        load_path = Path(path) if path else self.weights_path
        if not load_path.exists():
            raise FileNotFoundError(
                f"[DDQNTrader] No weights found at '{load_path}'. "
                "Train the model first or supply a valid path."
            )
        checkpoint = torch.load(load_path, map_location=DEVICE)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_end)
        self._step_count = checkpoint.get("step_count", 0)
        self.online_net.eval()
        self.target_net.eval()
        print(f"[DDQNTrader] Weights loaded ← {load_path}")

    def _sync_target(self) -> None:
        """Hard-copy online-net weights into the target net."""
        self.target_net.load_state_dict(copy.deepcopy(self.online_net.state_dict()))

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def select_action(self, state: np.ndarray, *, greedy: bool = False) -> int:
        """ε-greedy action selection.

        Parameters
        ----------
        state:
            1-D numpy array of shape (state_dim,).
        greedy:
            If True, always pick the argmax (no exploration).

        Returns
        -------
        int
            Action index (0=Buy, 1=Sell, 2=Hold).
        """
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        self.online_net.eval()
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            q_values = self.online_net(t)
        return int(q_values.argmax(dim=1).item())

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Return raw Q-values for each action given a state vector."""
        self.online_net.eval()
        with torch.no_grad():
            t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            return self.online_net(t).cpu().numpy().squeeze()

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------
    def _update(self) -> Optional[float]:
        """One gradient step of Double DQN.  Returns the scalar loss or None."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        transitions = self.replay_buffer.sample(self.batch_size)
        states = torch.FloatTensor(np.array([t.state for t in transitions])).to(DEVICE)
        actions = torch.LongTensor([t.action for t in transitions]).unsqueeze(1).to(DEVICE)
        rewards = torch.FloatTensor([t.reward for t in transitions]).unsqueeze(1).to(DEVICE)
        next_states = torch.FloatTensor(np.array([t.next_state for t in transitions])).to(DEVICE)
        dones = torch.FloatTensor([float(t.done) for t in transitions]).unsqueeze(1).to(DEVICE)

        self.online_net.train()

        # Current Q estimates
        current_q = self.online_net(states).gather(1, actions)

        # Double DQN target
        with torch.no_grad():
            # Select best action using online net
            next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
            # Evaluate that action using target net
            next_q = self.target_net(next_states).gather(1, next_actions)
            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = F.smooth_l1_loss(current_q, target_q)   # Huber loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._step_count += 1
        if self._step_count % self.target_update_freq == 0:
            self._sync_target()

        return loss.item()

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push one (s, a, r, s', done) tuple into the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def decay_epsilon(self) -> None:
        """Call once per episode to anneal exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # High-level training loop (environment-agnostic)
    # ------------------------------------------------------------------
    def train(
        self,
        env,
        episodes: int = 500,
        max_steps: int = 1_000,
        *,
        save_every: int = 50,
        verbose: bool = True,
        early_stop_patience: int = 0,
    ) -> List[float]:
        """Run the full DDQN training loop against a gym-compatible environment.

        Parameters
        ----------
        env:
            Must implement ``reset() → state`` and
            ``step(action) → (next_state, reward, done, info)``.
        episodes:
            Number of training episodes.
        max_steps:
            Maximum environment steps per episode.
        save_every:
            Persist weights every N episodes.
        verbose:
            Print episode summary to stdout.
        early_stop_patience:
            Stop training if avg10 reward has not improved for this many
            consecutive 10-episode windows. 0 = disabled (default).
            Saves the best weights seen so far before stopping.

        Returns
        -------
        List[float]
            Episode total rewards.
        """
        episode_rewards: List[float] = []
        best_avg10       = float("-inf")
        best_state_dict  = None
        no_improve_count = 0

        for ep in range(1, episodes + 1):
            state = env.reset()
            total_reward = 0.0

            for _ in range(max_steps):
                action = self.select_action(state)
                next_state, reward, done, *_ = env.step(action)

                self.store_transition(state, action, reward, next_state, done)
                self._update()

                state = next_state
                total_reward += reward

                if done:
                    break

            self.decay_epsilon()
            episode_rewards.append(total_reward)

            if ep % 10 == 0:
                avg = float(np.mean(episode_rewards[-10:]))
                if verbose:
                    print(
                        f"Episode {ep:>5}/{episodes}  "
                        f"reward={total_reward:+.4f}  "
                        f"avg10={avg:+.4f}  "
                        f"ε={self.epsilon:.4f}"
                    )

                # ── early stopping ─────────────────────────────────────────
                if early_stop_patience > 0:
                    if avg > best_avg10:
                        best_avg10      = avg
                        best_state_dict = copy.deepcopy(
                            self.online_net.state_dict()
                        )
                        no_improve_count = 0
                    else:
                        no_improve_count += 1
                        if no_improve_count >= early_stop_patience:
                            if verbose:
                                print(
                                    f"[EarlyStopping] No improvement for "
                                    f"{early_stop_patience * 10} episodes. "
                                    f"Restoring best weights "
                                    f"(avg10={best_avg10:+.4f})."
                                )
                            if best_state_dict is not None:
                                self.online_net.load_state_dict(best_state_dict)
                                self.target_net.load_state_dict(best_state_dict)
                            break

            if ep % save_every == 0:
                self.save_weights()

        return episode_rewards


# ---------------------------------------------------------------------------
# Top-level inference helper
# ---------------------------------------------------------------------------
def predict_action(
    state_csv: str | Path,
    *,
    weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
    state_dim: int = DEFAULT_STATE_DIM,
    action_dim: int = DEFAULT_ACTION_DIM,
    normalise: bool = True,
    row_idx: int = -1,
) -> str:
    """Load the latest weights and return a trading signal from a CSV file.

    Parameters
    ----------
    state_csv:
        Path to a CSV file with columns ``Open``, ``High``, ``Low``,
        ``Close``, ``Volume``.  Must contain at least 14 rows for RSI.
    weights_path:
        Path to the saved ``.pt`` checkpoint.
    state_dim:
        State vector length (default 6).
    action_dim:
        Number of actions (default 3).
    normalise:
        Whether to normalise the state vector before inference.
    row_idx:
        Which row to use as the current bar (-1 = most recent).

    Returns
    -------
    str
        One of ``"Buy"``, ``"Sell"``, or ``"Hold"``.

    Example
    -------
    >>> signal = predict_action("data/AAPL_1min.csv")
    >>> print(signal)   # "Buy"
    """
    df = pd.read_csv(state_csv)
    state = build_state_vector(df, row_idx=row_idx, normalise=normalise)

    agent = DDQNTrader(
        state_dim=state_dim,
        action_dim=action_dim,
        weights_path=weights_path,
    )
    agent.load_weights()

    action_idx = agent.select_action(state, greedy=True)
    q_vals = agent.q_values(state)

    signal = ACTIONS[action_idx]
    print(
        f"[predict_action] State: {np.round(state, 4)}\n"
        f"  Q-values → Buy={q_vals[0]:.4f}  Sell={q_vals[1]:.4f}  Hold={q_vals[2]:.4f}\n"
        f"  Signal   → {signal}"
    )
    return signal


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="DDQN Trader — inference from a CSV bar file."
    )
    sub = parser.add_subparsers(dest="cmd")

    # predict sub-command
    pred_p = sub.add_parser("predict", help="Return Buy/Sell/Hold signal")
    pred_p.add_argument("csv", help="Path to OHLCV CSV")
    pred_p.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH))
    pred_p.add_argument("--row", type=int, default=-1, help="Row index (-1=latest)")
    pred_p.add_argument("--no-normalise", action="store_true")

    # reward sub-command
    rew_p = sub.add_parser("reward", help="Compute reward from a trade CSV")
    rew_p.add_argument("csv", help="CSV with action, entry_price, exit_price, position")
    rew_p.add_argument("--cost", type=float, default=0.001)

    args = parser.parse_args()

    if args.cmd == "predict":
        signal = predict_action(
            args.csv,
            weights_path=args.weights,
            normalise=not args.no_normalise,
            row_idx=args.row,
        )
        print(f"Signal: {signal}")

    elif args.cmd == "reward":
        df = pd.read_csv(args.csv)
        rewards = calculate_batch_rewards(df, transaction_cost=args.cost)
        print(rewards.to_string())

    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
