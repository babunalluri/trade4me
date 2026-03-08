"""
Consensus Engine
================
Combines ORB + Supertrend + VWAP + DDQN via weighted voting.

Voting logic
------------
  Each signal casts a weighted vote:
    BUY  → +weight
    SELL → -weight
    HOLD →  0

  Total score = sum of all votes
  Max possible score = sum of all weights

  Consensus BUY  if score >=  buy_threshold  (fraction of max)
  Consensus SELL if score <= -sell_threshold (fraction of max)
  Consensus HOLD otherwise

Default thresholds: 0.5 → need at least 50% of total weight to agree.
With weights [ORB=2, ST=1.5, VWAP=1, DDQN=1] (total=5.5):
  Need score ≥ 2.75 for BUY  (e.g. ORB+ST or ORB+DDQN+VWAP)
  Need score ≤-2.75 for SELL
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import pandas as pd

from trade4me.signals.base import (
    BaseSignal, SignalResult,
    ACTION_BUY, ACTION_SELL, ACTION_HOLD,
    ACTION_LABELS,
)
from trade4me.signals.orb        import ORBSignal
from trade4me.signals.supertrend import SupertrendSignal
from trade4me.signals.vwap       import VWAPSignal
from trade4me.signals.ddqn_signal import DDQNSignal


@dataclass
class ConsensusResult:
    """Full output from the consensus engine for one bar."""
    final_action:   int
    score:          float          # raw weighted vote sum
    max_score:      float          # maximum possible |score|
    confidence:     float          # |score| / max_score  → [0, 1]
    signals:        List[SignalResult] = field(default_factory=list)
    timestamp:      str = ""
    close:          float = 0.0

    @property
    def label(self) -> str:
        return ACTION_LABELS[self.final_action]

    @property
    def agreement(self) -> str:
        """e.g. '3/4 agree'"""
        active = [s for s in self.signals if s.weight > 0]
        if not active:
            return "0/0"
        agreeing = sum(
            1 for s in active
            if (self.final_action == ACTION_BUY  and s.action == ACTION_BUY)
            or (self.final_action == ACTION_SELL and s.action == ACTION_SELL)
            or (self.final_action == ACTION_HOLD and s.action == ACTION_HOLD)
        )
        return f"{agreeing}/{len(active)}"


class ConsensusEngine:
    """Combine multiple signals via weighted voting.

    Parameters
    ----------
    ticker:
        NSE ticker (used to locate DDQN weights automatically).
    weights_path:
        Explicit path to DDQN .pt file. Auto-detected from ticker if None.
    weights_dir:
        Directory to search for .pt files (default: runs/weights/).
    buy_threshold:
        Fraction of max score required to call BUY (default 0.50).
    sell_threshold:
        Fraction of max score required to call SELL (default 0.50).
    orb_range_minutes:
        Opening range window in minutes (default 15).
    use_orb / use_supertrend / use_vwap / use_ddqn:
        Toggle individual signals on/off.
    """

    def __init__(
        self,
        ticker: str = "",
        weights_path: Optional[str] = None,
        weights_dir: str = "runs/weights",
        buy_threshold:  float = 0.50,
        sell_threshold: float = 0.50,
        orb_range_minutes: int = 15,
        use_orb:        bool = True,
        use_supertrend: bool = True,
        use_vwap:       bool = True,
        use_ddqn:       bool = True,
    ) -> None:
        self.buy_threshold  = buy_threshold
        self.sell_threshold = sell_threshold

        self._signals: List[BaseSignal] = []

        if use_orb:
            self._signals.append(ORBSignal(range_minutes=orb_range_minutes))

        if use_supertrend:
            self._signals.append(SupertrendSignal())

        if use_vwap:
            self._signals.append(VWAPSignal())

        if use_ddqn:
            if weights_path is None and ticker:
                safe = ticker.replace(".", "_")
                weights_path = f"{weights_dir}/{safe}.pt"
            if weights_path:
                self._signals.append(DDQNSignal(weights_path=weights_path))

    # ── public API ─────────────────────────────────────────────────────────────

    def evaluate(self, df: pd.DataFrame, timestamp: str = "") -> ConsensusResult:
        """Run all signals and return the consensus decision."""
        results: List[SignalResult] = [s.evaluate(df) for s in self._signals]

        total_score = sum(r.vote for r in results)
        # Only count weights of signals that took a definitive stance (BUY or SELL).
        # HOLD signals are "abstentions" and don't dilute the consensus.
        active_weight = sum(r.weight for r in results
                            if r.action != ACTION_HOLD and r.weight > 0)
        # Fallback: if all signals abstain, compare against total weight
        max_score = active_weight if active_weight > 0 else max(
            sum(r.weight for r in results if r.weight > 0), 1.0
        )

        norm = abs(total_score) / max_score   # 0 → 1

        if   total_score >=  self.buy_threshold  * max_score:
            final = ACTION_BUY
        elif total_score <= -self.sell_threshold * max_score:
            final = ACTION_SELL
        else:
            final = ACTION_HOLD

        close = float(df["Close"].iloc[-1]) if not df.empty else 0.0

        return ConsensusResult(
            final_action = final,
            score        = round(total_score, 4),
            max_score    = round(max_score,   4),
            confidence   = round(norm, 4),
            signals      = results,
            timestamp    = timestamp,
            close        = close,
        )

    def reset_daily(self) -> None:
        """Reset all stateful signals at the start of a new trading day."""
        for s in self._signals:
            if hasattr(s, "reset"):
                s.reset()

    # ── display helper ─────────────────────────────────────────────────────────

    def print_result(self, r: ConsensusResult) -> None:
        """Print a human-readable consensus card to stdout."""
        from trade4me.console import green, red, yellow, cyan, bold, dim

        COLORS = {
            ACTION_BUY:  green,
            ACTION_SELL: red,
            ACTION_HOLD: dim,
        }
        ICONS = {ACTION_BUY: "▲", ACTION_SELL: "▼", ACTION_HOLD: "─"}

        # individual signal rows
        for sig in r.signals:
            col   = COLORS[sig.action]
            icon  = ICONS[sig.action]
            wtag  = f"w={sig.weight:.1f}" if sig.weight > 0 else "off"
            print(f"  {dim(sig.name):<14} {col(f'{icon} {sig.label:<5}')}  "
                  f"{dim(wtag)}  {dim(sig.reason[:60])}")

        # consensus line
        bar   = "█" * int(r.confidence * 10) + "░" * (10 - int(r.confidence * 10))
        score = f"{r.score:+.2f}/{r.max_score:.2f}"
        col   = COLORS[r.final_action]
        agree = r.agreement

        print(
            f"  {'─'*60}\n"
            f"  {bold('CONSENSUS')}  {col(bold(f'{ICONS[r.final_action]} {r.label}'))}  "
            f"[{agree} agree]  score={score}  "
            f"{bar} {r.confidence:.0%}"
        )
