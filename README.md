# trade4me

AI-powered autonomous trading framework for Indian stock markets (NSE / BSE).

Combines a **Double Deep Q-Network (DDQN)** with a **Consensus Engine** (ORB + Supertrend + VWAP + DDQN) to generate high-confidence Buy / Sell / Hold signals and execute them automatically via Zerodha Kite Connect.

---

## How It Works

```
Market Data (yfinance / Kite)
         │
         ▼
┌─────────────────────────────────────────────┐
│           CONSENSUS ENGINE                  │
│                                             │
│  Signal 1 — ORB (Opening Range Breakout)    │  weight 2.0
│  Signal 2 — Supertrend(10, 3)               │  weight 1.5
│  Signal 3 — VWAP Reversion                 │  weight 1.0
│  Signal 4 — DDQN AI Model                  │  weight 1.0
│                                             │
│  Trade only when weighted score ≥ 50%       │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
          Risk Manager (SL / TP / Drawdown)
                   │
                   ▼
         Order Executor (Paper / Kite Live)
```

---

## Quick Start

### 1. Setup

```bash
git clone <repo>
cd trade4me
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Add a stock (one command does everything)

```bash
python scripts/setup_stock.py --ticker MAHABANK.NS
```

Downloads data → trains DDQN → tests on dry-run → reports if ready.

### 3. Paper trade with consensus engine

```bash
python scripts/consensus_trade.py \
  --ticker MAHABANK.NS \
  --dry-run --max-bars 300
```

### 4. Check all trained models

```bash
python scripts/check_models.py
```

### 5. Live trading (Kite Connect)

```bash
export KITE_API_KEY=your_key
export KITE_ACCESS_TOKEN=your_token

python scripts/consensus_trade.py \
  --ticker MAHABANK.NS \
  --interval 5 \
  --mode live
```

---

## Project Structure

```
trade4me/
├── trade4me/                   # Core package
│   ├── ddqn_trader.py          # DDQN model, replay buffer, training loop
│   ├── environment.py          # Gym-compatible backtesting environment
│   ├── config.py               # Hyperparameters and presets
│   ├── data_feed.py            # NSEDataFeed — yfinance + Kite Connect stub
│   ├── live_trainer.py         # Online bar-by-bar DDQN trainer
│   ├── auto_trader.py          # AI-only autonomous trader
│   ├── risk_manager.py         # Stop-loss, take-profit, drawdown limits
│   ├── console.py              # Colored terminal output
│   ├── utils.py                # Metrics, seeding utilities
│   └── signals/                # Consensus engine
│       ├── base.py             # BUY / SELL / HOLD types
│       ├── orb.py              # Opening Range Breakout
│       ├── supertrend.py       # Supertrend(10, 3)
│       ├── vwap.py             # VWAP reversion
│       ├── ddqn_signal.py      # DDQN wrapped as a signal
│       └── consensus.py        # Weighted voting engine
│
├── scripts/                    # CLI entry points
│   ├── consensus_trade.py      # ★ Main trading script (consensus engine)
│   ├── setup_stock.py          # One-command: download → train → test
│   ├── check_models.py         # Health-check all trained models
│   ├── batch_train.py          # Offline episodic DDQN training
│   ├── create_base_model.py    # Multi-stock base model (transfer learning)
│   ├── auto_trade.py           # AI-only trader (no consensus)
│   └── live_train.py           # Online live training
│
├── data/
│   └── downloaded/             # Auto-downloaded yfinance data (gitignored)
│
├── runs/
│   ├── weights/                # Saved DDQN model weights (.pt files)
│   ├── training/               # Training session logs
│   ├── auto/                   # Auto-trader signal logs
│   └── consensus/              # Consensus trader logs
│
└── tests/
    └── test_ddqn_trader.py     # Unit tests
```

---

## Scripts Reference

### `consensus_trade.py` — Main trading script

```bash
# Dry-run (replay last 60 days)
python scripts/consensus_trade.py --ticker MAHABANK.NS --dry-run

# Multiple stocks simultaneously
python scripts/consensus_trade.py --ticker MAHABANK.NS NMDC.NS --dry-run

# Pure TA mode (no AI required)
python scripts/consensus_trade.py --ticker MAHABANK.NS --no-ddqn --dry-run

# Lower threshold (more trades, lower confidence)
python scripts/consensus_trade.py --ticker MAHABANK.NS --threshold 0.35 --dry-run

# Live Kite trading
python scripts/consensus_trade.py --ticker MAHABANK.NS --mode live
```

### `setup_stock.py` — Add a new stock

```bash
# Full setup (first time)
python scripts/setup_stock.py --ticker MAHABANK.NS

# Multiple stocks at once
python scripts/setup_stock.py --ticker MAHABANK.NS NMDC.NS IOB.NS

# Weekly refresh (keeps weights, retrains on new data)
python scripts/setup_stock.py --ticker MAHABANK.NS --refresh
```

### `check_models.py` — Model health dashboard

```bash
# Test all trained models
python scripts/check_models.py

# Test specific stocks
python scripts/check_models.py --ticker MAHABANK.NS NMDC.NS

# Longer test (more reliable)
python scripts/check_models.py --bars 500
```

### `batch_train.py` — DDQN training

```bash
# Train on daily bars (5 years, prevents sell-bias)
python scripts/batch_train.py --ticker MAHABANK.NS --interval 1d --episodes 75

# Fine-tune on 5-min intraday bars
python scripts/batch_train.py --ticker MAHABANK.NS --interval 5m --episodes 50 --resume

# With early stopping (stops before overfitting)
python scripts/batch_train.py --ticker MAHABANK.NS --interval 5m --episodes 100 --early-stop 5
```

### `create_base_model.py` — Transfer learning base

```bash
# Build once, use for all future stocks (3x faster setup)
python scripts/create_base_model.py

# Add custom stocks to the base model
python scripts/create_base_model.py --tickers RELIANCE.NS TCS.NS MAHABANK.NS NMDC.NS
```

---

## State Vector (DDQN Inputs)

The model receives 10 normalised features per bar:

| # | Feature | Normalisation |
|---|---------|--------------|
| 0 | Open | ÷ Close |
| 1 | High | ÷ Close |
| 2 | Low | ÷ Close |
| 3 | Close | = 1.0 (anchor) |
| 4 | Volume | ÷ 20-bar rolling max |
| 5 | RSI(14) | ÷ 100 |
| 6 | MACD line | ÷ Close |
| 7 | MACD histogram | ÷ Close |
| 8 | Bollinger %B | clipped [-0.5, 1.5] |
| 9 | Bollinger bandwidth | dimensionless |

---

## Consensus Signal Weights

| Signal | Weight | Fires When |
|--------|--------|-----------|
| ORB | 2.0 | Price breaks opening range (9:15–9:30 IST) |
| Supertrend(10,3) | 1.5 | Trend direction changes |
| VWAP | 1.0 | Price deviates ≥ 0.3% from VWAP + RSI confirms |
| DDQN | 1.0 | AI model Q-value favours action |

Trade executes when weighted score ≥ 50% of active signal weight.

---

## Risk Parameters (defaults)

| Parameter | Default | Description |
|-----------|---------|-------------|
| Stop loss | 3% | Exit if position loses 3% |
| Take profit | 6% | Exit if position gains 6% |
| Max drawdown | 10% | Halt trading if portfolio down 10% |
| Daily loss limit | 3% | Halt if daily P&L drops 3% |
| Position size | 10% | Capital allocated per trade |

---

## ROI Math (at 55% win rate, 3% SL, 6% TP)

| Capital | Monthly | Annual |
|---------|---------|--------|
| ₹10,000 | ₹1,700 | ₹55,800 |
| ₹50,000 | ₹8,500 | ₹2,79,000 |
| ₹1,00,000 | ₹17,000 | ₹5,58,000 |

Break-even win rate: **34.5%** (because TP = 2× SL).

---

## Recommended Stocks (under ₹100, high volatility)

| Ticker | Price | Daily Volume | Ann. Vol | Best For |
|--------|-------|-------------|----------|---------|
| `MAHABANK.NS` | ₹70 | 22M | 32% | Swing + Intraday |
| `NMDC.NS` | ₹79 | 30M | 29% | Intraday |
| `YESBANK.NS` | ₹20 | 87M | 29% | Intraday (train on 5m only) |
| `NHPC.NS` | ₹74 | 16M | 25% | Swing |

---

## Weekly Workflow

```bash
# Monday morning (refresh models with last week's data)
python scripts/setup_stock.py --ticker MAHABANK.NS NMDC.NS --refresh

# Every market day (9:10 AM IST)
python scripts/consensus_trade.py \
  --ticker MAHABANK.NS NMDC.NS \
  --interval 5 \
  --stop-loss 0.03 \
  --take-profit 0.06

# Anytime (check model health)
python scripts/check_models.py
```

---

## Dependencies

```
torch >= 2.0
pandas >= 2.0
numpy >= 1.24
yfinance >= 0.2.38
pyarrow >= 14.0
kiteconnect >= 4.0   # optional — for live Kite trading
```

---

## Architecture Decisions

- **DDQN** over vanilla DQN: eliminates overestimation bias via decoupled action selection + evaluation.
- **Dueling network**: separate value and advantage streams for more stable Q-values.
- **Early stopping** in training: stops at peak model performance, prevents catastrophic forgetting.
- **Transfer learning**: base model trained on 7 NSE stocks; new stock fine-tunes in 50 episodes.
- **Consensus over single model**: 4 independent signals reduce false positives significantly.
