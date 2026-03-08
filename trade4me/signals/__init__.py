"""
trade4me.signals — Modular trading signal library
===================================================
Each signal independently generates BUY / SELL / HOLD.
The ConsensusEngine combines them via weighted voting.

Signals
-------
  ORBSignal        Opening Range Breakout  (most popular in India)
  SupertrendSignal Supertrend(10, 3)       (trend filter)
  VWAPSignal       VWAP reversion          (institutional filter)
  DDQNSignal       AI / DDQN model         (ML layer)

Usage
-----
  from trade4me.signals import ConsensusEngine
  engine = ConsensusEngine(ticker="MAHABANK.NS", weights_path="runs/weights/MAHABANK_NS.pt")
  result = engine.evaluate(df)
  print(result.final_action, result.confidence)
"""

from trade4me.signals.base import ACTION_BUY, ACTION_SELL, ACTION_HOLD, SignalResult
from trade4me.signals.orb import ORBSignal
from trade4me.signals.supertrend import SupertrendSignal
from trade4me.signals.vwap import VWAPSignal
from trade4me.signals.ddqn_signal import DDQNSignal
from trade4me.signals.consensus import ConsensusEngine, ConsensusResult

__all__ = [
    "ACTION_BUY", "ACTION_SELL", "ACTION_HOLD",
    "SignalResult",
    "ORBSignal", "SupertrendSignal", "VWAPSignal", "DDQNSignal",
    "ConsensusEngine", "ConsensusResult",
]
