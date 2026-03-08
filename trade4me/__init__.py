"""
trade4me — AI + Consensus algorithmic trading framework for Indian markets (NSE/BSE).
"""

from trade4me.ddqn_trader import (
    ACTIONS,
    ACTION_IDX,
    DEVICE,
    DDQNTrader,
    QNetwork,
    ReplayBuffer,
    Transition,
    build_state_vector,
    calculate_batch_rewards,
    calculate_reward,
    compute_rsi,
    compute_macd,
    compute_bollinger_bands,
    compute_all_features,
    predict_action,
)
from trade4me.config import Config, IndianMarketConfig, load_config
from trade4me.data_feed import NSEDataFeed, is_market_open, now_ist, NSE_NIFTY50
from trade4me.live_trainer import LiveTrainer, MultiTickerLiveTrainer
from trade4me.auto_trader import AutoTrader, Signal, OrderExecutor
from trade4me.risk_manager import RiskManager, RiskConfig
from trade4me.console import (
    print_signal_card, print_training_bar,
    print_session_header, print_auto_summary, print_training_summary,
)

__all__ = [
    # DDQN core
    "ACTIONS",
    "ACTION_IDX",
    "DEVICE",
    "DDQNTrader",
    "QNetwork",
    "ReplayBuffer",
    "Transition",
    "build_state_vector",
    "calculate_batch_rewards",
    "calculate_reward",
    "compute_rsi",
    "compute_macd",
    "compute_bollinger_bands",
    "compute_all_features",
    "predict_action",
    # Config
    "Config",
    "IndianMarketConfig",
    "load_config",
    # Data feed
    "NSEDataFeed",
    "is_market_open",
    "now_ist",
    "NSE_NIFTY50",
    # Live training
    "LiveTrainer",
    "MultiTickerLiveTrainer",
    # Autonomous trading
    "AutoTrader",
    "Signal",
    "OrderExecutor",
    "RiskManager",
    "RiskConfig",
]

from trade4me.signals import (
    ConsensusEngine,
    ConsensusResult,
    ORBSignal,
    SupertrendSignal,
    VWAPSignal,
    DDQNSignal,
)

__all__ += [
    "ConsensusEngine",
    "ConsensusResult",
    "ORBSignal",
    "SupertrendSignal",
    "VWAPSignal",
    "DDQNSignal",
]

__version__ = "0.4.0"
