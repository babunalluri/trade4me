"""Unit tests for the DDQN trader core components."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from trade4me.ddqn_trader import (
    QNetwork,
    ReplayBuffer,
    DDQNTrader,
    calculate_reward,
    calculate_batch_rewards,
    compute_rsi,
    compute_macd,
    compute_bollinger_bands,
    compute_all_features,
    build_state_vector,
    ACTIONS,
    DEFAULT_STATE_DIM,
)
from trade4me.config import Config
from trade4me.utils import sharpe_ratio, max_drawdown, win_rate, episode_summary

STATE_DIM = DEFAULT_STATE_DIM   # 10


# ──────────────────────────────────────────────────────────────────────────────
# QNetwork
# ──────────────────────────────────────────────────────────────────────────────

class TestQNetwork:
    def test_output_shape(self):
        net = QNetwork(state_dim=STATE_DIM, action_dim=3)
        x = torch.randn(4, STATE_DIM)
        out = net(x)
        assert out.shape == (4, 3), f"Expected (4,3), got {out.shape}"

    def test_single_sample(self):
        net = QNetwork(state_dim=STATE_DIM, action_dim=3)
        x = torch.randn(1, STATE_DIM)
        out = net(x)
        assert out.shape == (1, 3)

    def test_different_hidden_sizes(self):
        for hidden in (64, 128, 256):
            net = QNetwork(state_dim=STATE_DIM, action_dim=3, hidden=hidden)
            out = net(torch.randn(2, STATE_DIM))
            assert out.shape == (2, 3)


# ──────────────────────────────────────────────────────────────────────────────
# ReplayBuffer
# ──────────────────────────────────────────────────────────────────────────────

class TestReplayBuffer:
    def test_push_and_len(self):
        buf = ReplayBuffer(capacity=10)
        for i in range(5):
            buf.push(np.zeros(STATE_DIM), 0, 0.0, np.zeros(STATE_DIM), False)
        assert len(buf) == 5

    def test_capacity_cap(self):
        buf = ReplayBuffer(capacity=5)
        for i in range(20):
            buf.push(np.zeros(STATE_DIM), i % 3, float(i), np.zeros(STATE_DIM), False)
        assert len(buf) == 5

    def test_sample_size(self):
        buf = ReplayBuffer(capacity=100)
        for _ in range(50):
            buf.push(np.random.randn(STATE_DIM), 0, 0.0, np.random.randn(STATE_DIM), False)
        batch = buf.sample(16)
        assert len(batch) == 16


# ──────────────────────────────────────────────────────────────────────────────
# DDQNTrader
# ──────────────────────────────────────────────────────────────────────────────

class TestDDQNTrader:
    def _make_agent(self):
        return DDQNTrader(state_dim=STATE_DIM, action_dim=3)

    def test_select_action_range(self):
        agent = self._make_agent()
        state = np.random.randn(STATE_DIM).astype(np.float32)
        for _ in range(20):
            a = agent.select_action(state)
            assert a in (0, 1, 2)

    def test_greedy_action_deterministic(self):
        agent = self._make_agent()
        state = np.random.randn(STATE_DIM).astype(np.float32)
        actions = {agent.select_action(state, greedy=True) for _ in range(10)}
        assert len(actions) == 1, "Greedy action should be deterministic"

    def test_q_values_shape(self):
        agent = self._make_agent()
        q = agent.q_values(np.random.randn(STATE_DIM).astype(np.float32))
        assert q.shape == (3,)

    def test_save_load_weights(self):
        agent = self._make_agent()
        state = np.random.randn(STATE_DIM).astype(np.float32)
        q_before = agent.q_values(state).copy()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        agent.save_weights(path)
        agent2 = DDQNTrader(state_dim=STATE_DIM, action_dim=3)
        agent2.load_weights(path)
        q_after = agent2.q_values(state)
        np.testing.assert_allclose(q_before, q_after, atol=1e-5)

    def test_load_missing_weights_raises(self):
        agent = self._make_agent()
        with pytest.raises(FileNotFoundError):
            agent.load_weights("/nonexistent/path/weights.pt")

    def test_update_returns_loss_after_warmup(self):
        agent = DDQNTrader(state_dim=STATE_DIM, action_dim=3, batch_size=8)
        for _ in range(20):
            s = np.random.randn(STATE_DIM).astype(np.float32)
            agent.store_transition(s, 0, 1.0, s, False)
        loss = agent._update()
        assert loss is not None
        assert loss >= 0.0

    def test_epsilon_decays(self):
        agent = DDQNTrader(epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.9)
        for _ in range(50):
            agent.decay_epsilon()
        assert agent.epsilon < 1.0
        assert agent.epsilon >= 0.05


# ──────────────────────────────────────────────────────────────────────────────
# Reward
# ──────────────────────────────────────────────────────────────────────────────

class TestReward:
    def test_buy_profit(self):
        r = calculate_reward(0, 100.0, 102.0, position=0)
        assert r > 0

    def test_buy_loss(self):
        r = calculate_reward(0, 100.0, 98.0, position=0)
        assert r < 0

    def test_sell_closes_long(self):
        r_sell = calculate_reward(1, 100.0, 102.0, position=1)
        # selling when price goes up → still profit from close
        assert isinstance(r_sell, float)

    def test_hold_flat_zero(self):
        r = calculate_reward(2, 100.0, 101.0, position=0)
        assert r == 0.0

    def test_invalid_entry_price(self):
        r = calculate_reward(0, 0.0, 100.0)
        assert r == 0.0

    def test_batch_rewards(self):
        df = pd.DataFrame({
            "action":      [0, 2, 1],
            "entry_price": [100, 102, 102],
            "exit_price":  [102, 103, 100],
            "position":    [0, 1, 1],
        })
        rewards = calculate_batch_rewards(df)
        assert len(rewards) == 3

    def test_batch_missing_column_raises(self):
        df = pd.DataFrame({"action": [0], "entry_price": [100]})
        with pytest.raises(ValueError):
            calculate_batch_rewards(df)


# ──────────────────────────────────────────────────────────────────────────────
# Feature engineering
# ──────────────────────────────────────────────────────────────────────────────

class TestFeatures:
    def _sample_df(self, n=50):
        prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
        return pd.DataFrame({
            "Open":   prices * 0.999,
            "High":   prices * 1.005,
            "Low":    prices * 0.995,
            "Close":  prices,
            "Volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
        })

    def test_rsi_range(self):
        df = self._sample_df(50)
        rsi = compute_rsi(df["Close"])
        valid = rsi.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_macd_columns(self):
        df = self._sample_df(50)
        macd = compute_macd(df["Close"])
        assert set(macd.columns) == {"macd", "signal", "histogram"}
        assert len(macd) == len(df)

    def test_macd_histogram_identity(self):
        df = self._sample_df(50)
        macd = compute_macd(df["Close"])
        valid = macd.dropna()
        diff = (valid["macd"] - valid["signal"] - valid["histogram"]).abs()
        assert (diff < 1e-9).all(), "histogram must equal macd − signal"

    def test_bollinger_columns(self):
        df = self._sample_df(50)
        bb = compute_bollinger_bands(df["Close"])
        assert set(bb.columns) == {"upper", "middle", "lower", "pct_b", "bandwidth"}

    def test_bollinger_upper_gte_lower(self):
        df = self._sample_df(50)
        bb = compute_bollinger_bands(df["Close"]).dropna()
        assert (bb["upper"] >= bb["lower"]).all()

    def test_bollinger_bandwidth_positive(self):
        df = self._sample_df(50)
        bb = compute_bollinger_bands(df["Close"]).dropna()
        assert (bb["bandwidth"] >= 0).all()

    def test_compute_all_features_columns(self):
        df = self._sample_df(50)
        enriched = compute_all_features(df)
        for col in ("RSI", "MACD", "MACD_hist", "BB_pct_b", "BB_bandwidth"):
            assert col in enriched.columns, f"Missing column: {col}"

    def test_state_vector_shape(self):
        df = self._sample_df(50)
        s = build_state_vector(df)
        assert s.shape == (STATE_DIM,), f"Expected ({STATE_DIM},), got {s.shape}"

    def test_state_vector_10_features(self):
        df = self._sample_df(50)
        s = build_state_vector(df, normalise=True)
        assert len(s) == 10

    def test_state_vector_normalised_close(self):
        df = self._sample_df(50)
        s = build_state_vector(df, normalise=True)
        assert s[3] == pytest.approx(1.0), "Normalised close must be 1.0"

    def test_state_vector_no_nan(self):
        df = self._sample_df(50)
        s = build_state_vector(df, normalise=True)
        assert not np.any(np.isnan(s)), f"State vector contains NaN: {s}"

    def test_state_vector_missing_column(self):
        df = pd.DataFrame({"Open": [1.0], "Close": [1.0]})
        with pytest.raises(ValueError):
            build_state_vector(df)


# ──────────────────────────────────────────────────────────────────────────────
# Utils / metrics
# ──────────────────────────────────────────────────────────────────────────────

class TestUtils:
    def test_sharpe_positive(self):
        returns = [0.01] * 100
        s = sharpe_ratio(returns)
        assert s > 0

    def test_sharpe_zero_std(self):
        assert sharpe_ratio([0.0] * 10) == 0.0

    def test_max_drawdown_non_positive(self):
        eq = [100, 110, 105, 90, 95, 100]
        dd = max_drawdown(eq)
        assert dd <= 0

    def test_win_rate_range(self):
        rewards = [1, -1, 0, 2, -0.5]
        wr = win_rate(rewards)
        assert 0.0 <= wr <= 1.0

    def test_episode_summary_keys(self):
        s = episode_summary([1.0, -0.5, 2.0, 0.3])
        for key in ("mean_reward", "sharpe", "win_rate", "best_episode"):
            assert key in s


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_defaults(self):
        cfg = Config()
        assert cfg.state_dim == STATE_DIM
        assert cfg.action_dim == 3
        assert cfg.gamma == 0.99

    def test_round_trip_json(self):
        cfg = Config(lr=5e-4, episodes=200, seed=7)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        cfg.to_json(path)
        cfg2 = Config.from_json(path)
        assert cfg2.lr == pytest.approx(5e-4)
        assert cfg2.episodes == 200
        assert cfg2.seed == 7
