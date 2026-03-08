"""
Risk Manager
============

Guards the autonomous trader against catastrophic losses by enforcing:

  • Per-trade stop-loss          — exit if price moves against you by X%
  • Per-trade take-profit        — lock in gains at Y%
  • Maximum open drawdown        — halt trading if equity falls Z% from peak
  • Daily loss limit             — stop for the day once daily P&L hits -D%
  • Maximum consecutive losses   — cool-down after N losses in a row
  • Position size limiter        — never risk more than F% of capital per trade

All checks are stateless functions plus a stateful ``RiskManager`` class
that the ``AutoTrader`` consults before and after every order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Risk configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RiskConfig:
    """All risk parameters in one place.

    Parameters
    ----------
    stop_loss_pct:
        Exit a trade if it moves against you by this fraction.
        e.g. 0.02 = 2% stop-loss.
    take_profit_pct:
        Close a winning trade once it gains this fraction.
        e.g. 0.04 = 4% take-profit.
    max_drawdown_pct:
        Halt ALL trading if equity drops this much from its peak.
        e.g. 0.10 = 10% max drawdown.
    daily_loss_limit_pct:
        Stop trading for the day once today's P&L hits this negative fraction.
        e.g. 0.03 = −3% daily loss limit.
    max_consecutive_losses:
        After this many back-to-back losing trades, pause for ``cooldown_bars`` bars.
    cooldown_bars:
        Number of bars to skip after hitting ``max_consecutive_losses``.
    position_size_pct:
        Fraction of capital to risk per trade (simple fixed-fractional sizing).
        e.g. 0.10 = use 10% of capital per trade.
    max_positions:
        Maximum number of simultaneous open positions (for multi-ticker).
    """
    stop_loss_pct: float = 0.02          # 2%
    take_profit_pct: float = 0.04        # 4%
    max_drawdown_pct: float = 0.10       # 10%
    daily_loss_limit_pct: float = 0.03   # 3%
    max_consecutive_losses: int = 5
    cooldown_bars: int = 3
    position_size_pct: float = 0.10      # 10% of capital per trade
    max_positions: int = 1


# ─────────────────────────────────────────────────────────────────────────────
# Trade outcome
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TradeOutcome:
    pnl_pct: float          # realised P&L as a fraction
    is_win: bool
    exit_reason: str        # "signal" | "stop_loss" | "take_profit" | "eod"


# ─────────────────────────────────────────────────────────────────────────────
# Stateful risk manager
# ─────────────────────────────────────────────────────────────────────────────

class RiskManager:
    """Stateful guard that the AutoTrader calls on every bar.

    Usage
    -----
        rm = RiskManager(RiskConfig())

        # Before placing an order
        if not rm.allow_new_trade():
            skip order...

        # After position open — pass current price every bar
        override = rm.check_open_position(entry_price, current_price, direction)
        if override in ("stop_loss", "take_profit"):
            close position...

        # After closing a trade
        rm.record_trade(pnl_pct)
    """

    def __init__(self, cfg: Optional[RiskConfig] = None, initial_equity: float = 0.0) -> None:
        self.cfg = cfg or RiskConfig()

        # initialised on first update_equity() call if not provided
        self._equity_peak: float = initial_equity
        self._current_equity: float = initial_equity

        self._daily_start_equity: float = initial_equity
        self._today: date = date.today()
        self._initialised: bool = initial_equity > 0

        self._consecutive_losses: int = 0
        self._cooldown_remaining: int = 0

        self._open_positions: int = 0

        self.trade_history: List[TradeOutcome] = []

        # Audit log of every risk decision
        self._log: List[str] = []

    # ── equity tracking ───────────────────────────────────────────────────────

    def update_equity(self, equity: float) -> None:
        """Call after each bar with the current portfolio equity."""
        if not self._initialised:
            # First call — seed all baselines from actual starting capital
            self._equity_peak         = equity
            self._current_equity      = equity
            self._daily_start_equity  = equity
            self._initialised         = True
            return

        self._current_equity = equity
        if equity > self._equity_peak:
            self._equity_peak = equity

        # reset daily stats at new calendar day
        today = date.today()
        if today != self._today:
            self._today = today
            self._daily_start_equity = equity

    # ── pre-trade check ───────────────────────────────────────────────────────

    def allow_new_trade(self) -> tuple[bool, str]:
        """Return (True, "") if a new trade is allowed, else (False, reason)."""

        # cooldown
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return False, f"cooldown ({self._cooldown_remaining+1} bars remaining)"

        # max drawdown
        if self._equity_peak > 0:
            drawdown = (self._equity_peak - self._current_equity) / self._equity_peak
            if drawdown >= self.cfg.max_drawdown_pct:
                reason = f"max_drawdown breached ({drawdown:.2%} >= {self.cfg.max_drawdown_pct:.2%})"
                self._log_event("HALT", reason)
                return False, reason

        # daily loss limit
        daily_pnl = (self._current_equity - self._daily_start_equity) / max(self._daily_start_equity, 1e-9)
        if daily_pnl <= -self.cfg.daily_loss_limit_pct:
            reason = f"daily_loss_limit hit ({daily_pnl:.2%})"
            self._log_event("HALT", reason)
            return False, reason

        # position limit
        if self._open_positions >= self.cfg.max_positions:
            return False, f"max_positions ({self.cfg.max_positions}) reached"

        return True, ""

    # ── per-bar open-position check ───────────────────────────────────────────

    def check_open_position(
        self,
        entry_price: float,
        current_price: float,
        direction: int,     # +1 long, -1 short
    ) -> str:
        """Return an override signal or empty string.

        Returns
        -------
        str
            ``"stop_loss"``   — price hit stop-loss, force-close
            ``"take_profit"`` — price hit take-profit, force-close
            ``""``            — no override, continue holding
        """
        if entry_price <= 0:
            return ""

        pnl = direction * (current_price - entry_price) / entry_price

        if pnl <= -self.cfg.stop_loss_pct:
            self._log_event("STOP_LOSS", f"pnl={pnl:.4%}")
            return "stop_loss"

        if pnl >= self.cfg.take_profit_pct:
            self._log_event("TAKE_PROFIT", f"pnl={pnl:.4%}")
            return "take_profit"

        return ""

    # ── post-trade recording ──────────────────────────────────────────────────

    def record_trade(self, pnl_pct: float, exit_reason: str = "signal") -> None:
        """Record a closed trade and update streak / cooldown state."""
        is_win = pnl_pct > 0
        self.trade_history.append(
            TradeOutcome(pnl_pct=pnl_pct, is_win=is_win, exit_reason=exit_reason)
        )
        if self._open_positions > 0:
            self._open_positions -= 1

        if is_win:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            if self._consecutive_losses >= self.cfg.max_consecutive_losses:
                self._cooldown_remaining = self.cfg.cooldown_bars
                self._log_event(
                    "COOLDOWN",
                    f"{self._consecutive_losses} consecutive losses → "
                    f"pause {self.cfg.cooldown_bars} bars",
                )

    def open_position(self) -> None:
        """Call when a new order is placed."""
        self._open_positions += 1

    # ── position sizing ───────────────────────────────────────────────────────

    def position_size(self, capital: float, price: float) -> int:
        """Return number of shares/units to buy given current capital and price.

        Uses fixed-fractional sizing: risk ``position_size_pct`` of capital.
        """
        if price <= 0:
            return 0
        rupees = capital * self.cfg.position_size_pct
        return max(1, int(rupees / price))

    # ── reporting ─────────────────────────────────────────────────────────────

    @property
    def win_rate(self) -> float:
        if not self.trade_history:
            return 0.0
        return sum(1 for t in self.trade_history if t.is_win) / len(self.trade_history)

    @property
    def total_trades(self) -> int:
        return len(self.trade_history)

    @property
    def consecutive_losses(self) -> int:
        return self._consecutive_losses

    def summary(self) -> dict:
        pnls = [t.pnl_pct for t in self.trade_history]
        return {
            "total_trades":         self.total_trades,
            "win_rate":             round(self.win_rate, 4),
            "avg_pnl_pct":         round(sum(pnls) / len(pnls), 6) if pnls else 0,
            "best_trade":           round(max(pnls), 6) if pnls else 0,
            "worst_trade":          round(min(pnls), 6) if pnls else 0,
            "consecutive_losses":   self._consecutive_losses,
            "cooldown_remaining":   self._cooldown_remaining,
            "current_drawdown":     round(
                (self._equity_peak - self._current_equity) / max(self._equity_peak, 1e-9), 4
            ),
        }

    def _log_event(self, event: str, detail: str) -> None:
        msg = f"[RiskManager] {event}: {detail}"
        self._log.append(msg)
        logger.warning(msg)
        print(msg)
