"""
Console output helpers — coloured, aligned, human-readable.

Uses only stdlib ANSI escape codes (no third-party deps).
Colours are automatically disabled when stdout is not a TTY
(e.g. when piping to a file or running in CI).
"""

from __future__ import annotations

import sys
from typing import Optional

# ── ANSI codes ────────────────────────────────────────────────────────────────
_TTY = sys.stdout.isatty()

def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _TTY else text

def green(t: str)   -> str: return _c("32", t)
def red(t: str)     -> str: return _c("31", t)
def yellow(t: str)  -> str: return _c("33", t)
def cyan(t: str)    -> str: return _c("36", t)
def white(t: str)   -> str: return _c("97", t)
def bold(t: str)    -> str: return _c("1",  t)
def dim(t: str)     -> str: return _c("2",  t)
def magenta(t: str) -> str: return _c("35", t)

# ── RSI colour helper ─────────────────────────────────────────────────────────

def rsi_color(rsi: float) -> str:
    if rsi >= 70:  return red(f"{rsi:5.1f}")
    if rsi <= 30:  return green(f"{rsi:5.1f}")
    return yellow(f"{rsi:5.1f}")

# ── mini sparkline bar ────────────────────────────────────────────────────────

def equity_bar(equity: float, initial: float, width: int = 10) -> str:
    """Tiny text bar showing P&L from initial capital."""
    pnl = (equity / initial - 1) if initial > 0 else 0
    filled = max(0, min(width, int((pnl + 0.05) / 0.10 * width)))  # ±5% range
    bar = "█" * filled + "░" * (width - filled)
    color = green if pnl >= 0 else red
    return color(f"[{bar}]")

# ── confidence bar ────────────────────────────────────────────────────────────

def conf_bar(confidence: float, width: int = 5) -> str:
    filled = max(1, round(confidence * width))
    return "▓" * filled + "░" * (width - filled)

# ── position badge ────────────────────────────────────────────────────────────

def position_badge(position: int) -> str:
    if position ==  1: return green(" LONG  ")
    if position == -1: return red(  " SHORT ")
    return dim(             " FLAT  ")

# ── action badge ──────────────────────────────────────────────────────────────

def action_badge(label: str, blocked: bool = False) -> str:
    if blocked:
        return dim(f" {label:<4} ")
    if label == "Buy":  return green(bold(f" {label:<4} "))
    if label == "Sell": return red(  bold(f" {label:<4} "))
    return dim(f" {label:<4} ")

# ── separator ─────────────────────────────────────────────────────────────────

def rule(char: str = "─", width: int = 72) -> str:
    return dim(char * width)

# ─────────────────────────────────────────────────────────────────────────────
# Auto-trader bar card
# ─────────────────────────────────────────────────────────────────────────────

def print_signal_card(
    timestamp: str,
    ticker: str,
    close: float,
    rsi: float,
    action_label: str,
    confidence: float,
    q_buy: float,
    q_sell: float,
    q_hold: float,
    position: int,
    equity: float,
    initial_capital: float,
    risk_blocked: bool = False,
    risk_reason: str = "",
    risk_override: str = "",
    order_detail: Optional[str] = None,
) -> None:
    pnl     = (equity / initial_capital - 1) * 100 if initial_capital > 0 else 0
    pnl_str = green(f"{pnl:+.2f}%") if pnl >= 0 else red(f"{pnl:+.2f}%")

    # ── line 1: timestamp + ticker + price ────────────────────────────────────
    ts_str  = dim(f"[{timestamp}]")
    tick_str = cyan(bold(f"{ticker:<14}"))
    price_str = white(f"₹{close:>10,.2f}")

    # ── line 2: indicators ───────────────────────────────────────────────────
    rsi_str  = f"RSI {rsi_color(rsi)}"
    q_str    = (
        f"Q: {green(f'{q_buy:+.3f}')} "
        f"{red(f'{q_sell:+.3f}')} "
        f"{dim(f'{q_hold:+.3f}')}"
    )

    # ── action block ──────────────────────────────────────────────────────────
    act_str  = action_badge(action_label, blocked=risk_blocked)
    conf_str = f"{conf_bar(confidence)} {confidence:.0%}"
    if risk_blocked:
        act_display = f"{act_str} {dim('BLOCKED')}  {dim(risk_reason)}"
    elif risk_override:
        act_display = f"{act_str} {yellow(risk_override.upper())}"
    else:
        act_display = f"{act_str} {conf_str}"

    # ── equity block ─────────────────────────────────────────────────────────
    eq_str  = f"₹{equity:>12,.2f}  {pnl_str}  {equity_bar(equity, initial_capital)}"

    # ── assemble ──────────────────────────────────────────────────────────────
    print(
        f"{ts_str}  {tick_str}  {price_str}  "
        f"{rsi_str}  {q_str}  "
        f"│{position_badge(position)}│  "
        f"AI→{act_display}  "
        f"Equity: {eq_str}"
    )

    # ── order line (only when an order is placed) ─────────────────────────────
    if order_detail:
        print(f"  {'└' if '┌' not in order_detail else '┌'}─ {order_detail}")


def print_order_open(ticker: str, side: str, qty: int, price: float, ts: str) -> None:
    colour = green if side == "BUY" else red
    icon   = "🟢" if side == "BUY" else "🔴"
    print(
        f"  ┌─ {colour(bold(f'ORDER {side} {icon}'))}  "
        f"{cyan(ticker)}  {bold(f'x{qty}')} @ {white(f'₹{price:,.2f}')}  "
        f"{dim(f'[{ts}]')}"
    )


def print_order_close(
    ticker: str, price: float, pnl_pct: float, reason: str, equity: float
) -> None:
    icon   = "✅" if pnl_pct > 0 else "❌"
    pnl_s  = green(f"{pnl_pct:+.3%}") if pnl_pct > 0 else red(f"{pnl_pct:+.3%}")
    reason_s = yellow(reason) if reason in ("stop_loss", "take_profit") else dim(reason)
    print(
        f"  └─ CLOSE {icon}  {cyan(ticker)}  "
        f"@ {white(f'₹{price:,.2f}')}  "
        f"P&L={pnl_s}  "
        f"reason={reason_s}  "
        f"equity={white(f'₹{equity:,.2f}')}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Live-trainer bar line
# ─────────────────────────────────────────────────────────────────────────────

def print_training_bar(
    timestamp: str,
    ticker: str,
    close: float,
    rsi: float,
    action_label: str,
    position: int,
    reward: float,
    loss: Optional[float],
    equity: float,
    initial_capital: float,
    epsilon: float,
) -> None:
    pnl      = (equity / initial_capital - 1) * 100 if initial_capital > 0 else 0
    pnl_s    = green(f"{pnl:+.2f}%") if pnl >= 0 else red(f"{pnl:+.2f}%")
    reward_s = green(f"{reward:+.5f}") if reward >= 0 else red(f"{reward:+.5f}")
    loss_s   = dim(f"{loss:.5f}") if loss is not None else dim("  ---  ")
    eps_s    = dim(f"ε={epsilon:.3f}")

    print(
        f"{dim(f'[{timestamp}]')}  {cyan(f'{ticker:<14}')}  "
        f"{white(f'₹{close:>10,.2f}')}  "
        f"RSI {rsi_color(rsi)}  "
        f"{action_badge(action_label)}  "
        f"│{position_badge(position)}│  "
        f"R={reward_s}  Loss={loss_s}  "
        f"Eq={white(f'₹{equity:>10,.0f}')} {pnl_s}  "
        f"{eps_s}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session headers / summaries
# ─────────────────────────────────────────────────────────────────────────────

def print_session_header(
    ticker: str,
    mode: str,
    interval: int,
    capital: float,
    stop_loss: float,
    take_profit: float,
    max_dd: float,
    is_live: bool = False,
) -> None:
    w = 62
    mode_str = (red(bold("💸  LIVE ORDERS  ─  REAL MONEY"))
                if is_live else green("📝  PAPER TRADE"))
    print()
    print(bold(cyan("╔" + "═" * w + "╗")))
    print(bold(cyan("║")) + f"  {'trade4me  │  Autonomous AI Trader':<{w-1}}" + bold(cyan("║")))
    print(bold(cyan("╠" + "═" * w + "╣")))
    _row = lambda k, v: bold(cyan("║")) + f"  {dim(k):<22}{v:<{w-21}}" + bold(cyan("║"))
    print(_row("Ticker",      cyan(bold(ticker))))
    print(_row("Mode",        mode_str))
    print(_row("Interval",    f"{interval} min bars"))
    print(_row("Capital",     white(f"₹{capital:,.0f}")))
    print(_row("Stop-loss",   red(f"{stop_loss:.1%}")))
    print(_row("Take-profit", green(f"{take_profit:.1%}")))
    print(_row("Max drawdown",yellow(f"{max_dd:.1%}")))
    print(bold(cyan("╠" + "═" * w + "╣")))
    print(bold(cyan("║")) + f"  {'THE AI (DDQN) MAKES ALL CALLS  —  no human input':<{w-1}}" + bold(cyan("║")))
    print(bold(cyan("╚" + "═" * w + "╝")))
    print()
    # Column header
    print(
        dim(f"  {'TIMESTAMP':<28}  {'TICKER':<14}  {'PRICE':>10}  "
            f"{'RSI':>5}  {'Q-VALUES':^22}  "
            f"{'POS':^9}  {'AI SIGNAL':<18}  EQUITY")
    )
    print(rule())


def print_auto_summary(
    ticker: str,
    mode: str,
    bars: int,
    n_buy: int,
    n_sell: int,
    n_hold: int,
    trades: int,
    win_rate: float,
    equity: float,
    initial: float,
    max_dd: float,
    risk_blocks: int,
) -> None:
    pnl  = (equity / initial - 1) * 100 if initial > 0 else 0
    pnl_s = green(f"{pnl:+.2f}%") if pnl >= 0 else red(f"{pnl:+.2f}%")
    wr_s  = green(f"{win_rate:.1%}") if win_rate >= 0.5 else red(f"{win_rate:.1%}")
    w = 50
    print()
    print(bold(f"╔{'═'*w}╗"))
    print(bold(f"║  Session Summary  │  {cyan(ticker):<30}  ║"))
    print(bold(f"╠{'═'*w}╣"))
    def row(k, v):
        print(bold("║") + f"  {dim(k):<24}{v}" + "")
    print(f"  {dim('Bars processed'):<24}{bars}")
    print(f"  {dim('AI signals'):<24}"
          f"{green(f'Buy={n_buy}')}  {red(f'Sell={n_sell}')}  {dim(f'Hold={n_hold}')}")
    print(f"  {dim('Trades executed'):<24}{trades}")
    print(f"  {dim('Win rate'):<24}{wr_s}")
    print(f"  {dim('Final equity'):<24}{white(f'₹{equity:,.2f}')}")
    print(f"  {dim('P&L'):<24}{pnl_s}")
    print(f"  {dim('Max drawdown'):<24}{yellow(f'{max_dd:.2%}')}")
    print(f"  {dim('Risk blocks'):<24}{risk_blocks}")
    print(bold(f"╚{'═'*w}╝"))
    print()


def print_training_summary(
    ticker: str,
    bars: int,
    total_reward: float,
    pnl_pct: float,
    equity: float,
    sharpe: float,
    max_dd: float,
    win_rate: float,
    replay_size: int,
    epsilon: float,
) -> None:
    pnl_s  = green(f"{pnl_pct:+.2f}%") if pnl_pct >= 0 else red(f"{pnl_pct:+.2f}%")
    wr_s   = green(f"{win_rate:.1%}") if win_rate >= 0.5 else red(f"{win_rate:.1%}")
    sh_s   = green(f"{sharpe:.4f}") if sharpe >= 1 else (yellow(f"{sharpe:.4f}") if sharpe >= 0 else red(f"{sharpe:.4f}"))
    w = 52
    print()
    print(rule("═", w))
    print(f"  {bold('Training Summary')}  │  {cyan(ticker)}")
    print(rule("═", w))
    print(f"  {dim('Bars trained'):<26}{bars}")
    print(f"  {dim('Total reward'):<26}{green(f'{total_reward:+.4f}') if total_reward >= 0 else red(f'{total_reward:+.4f}')}")
    print(f"  {dim('P&L'):<26}{pnl_s}")
    print(f"  {dim('Final equity'):<26}{white(f'₹{equity:,.2f}')}")
    print(f"  {dim('Sharpe ratio'):<26}{sh_s}")
    print(f"  {dim('Max drawdown'):<26}{yellow(f'{max_dd:.4f}')}")
    print(f"  {dim('Win rate'):<26}{wr_s}")
    print(f"  {dim('Replay buffer'):<26}{replay_size:,}")
    print(f"  {dim('Final ε'):<26}{dim(f'{epsilon:.4f}')}")
    print(rule("═", w))
    print()
