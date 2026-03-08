#!/usr/bin/env python3
"""
One-Command Stock Setup
=======================
Downloads data, trains the DDQN model, tests it, and reports whether
the stock is ready to trade — all in a single command.

Usage
-----
  # Add a new stock (full pipeline)
  python scripts/setup_stock.py --ticker MAHABANK.NS

  # Add multiple stocks at once
  python scripts/setup_stock.py --ticker MAHABANK.NS NMDC.NS

  # Weekly refresh (keeps existing weights, just retrains on recent data)
  python scripts/setup_stock.py --ticker MAHABANK.NS --refresh

  # Aggressive training for a stubborn stock
  python scripts/setup_stock.py --ticker YESBANK.NS --daily-episodes 300 --intraday-episodes 150
"""

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


READY_WIN_RATE   = 0.50   # minimum to be considered "tradeable"
STRONG_WIN_RATE  = 0.55   # considered "strong"


def run(cmd: list[str]) -> tuple[int, str]:
    """Run a command, stream output live, return (exit_code, full_output)."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines = []
    for line in proc.stdout:
        print(line, end="")
        lines.append(line)
    proc.wait()
    return proc.returncode, "".join(lines)


def parse_auto_trade_summary(output: str) -> dict:
    """Extract key metrics from consensus_trade.py session summary output."""
    result = {}
    for line in output.splitlines():
        line = line.strip()
        if "Win rate" in line:
            try:
                result["win_rate"] = float(line.split()[-1].replace("%", "")) / 100
            except ValueError:
                pass
        if "Trades executed" in line:
            try:
                result["trades"] = int(line.split()[-1])
            except ValueError:
                pass
        if "P&L" in line and "%" in line:
            try:
                val = line.split()[-1].replace("%", "").replace("+", "")
                result["pnl"] = float(val)
            except ValueError:
                pass
    return result


def setup_single(ticker: str, args: argparse.Namespace) -> dict:
    ticker_safe = ticker.replace(".", "_")
    weights     = f"runs/weights/{ticker_safe}.pt"
    exists      = Path(weights).exists()

    print(f"\n{'═'*60}")
    print(f"  {'REFRESH' if args.refresh else 'SETUP'}  │  {ticker}")
    print(f"{'═'*60}\n")

    base = [sys.executable, "scripts/batch_train.py", "--ticker", ticker, "--quiet",
            "--transaction-cost", "0.0"]   # zero cost during training → no Hold bias

    # ── Phase 1: daily training (or transfer from base model) ─────────────────
    base_model = Path("runs/weights/base_model.pt")
    if not args.refresh or not exists:
        if base_model.exists() and not exists:
            # Transfer learning: load base model but save to ticker-specific path
            print(f"▶ Phase 1/3 — Transfer from base model  (50 episodes, no early stop)")
            rc, _ = run(base + [
                "--interval",      "1d",
                "--episodes",      "50",
                "--init-weights",  str(base_model),  # load FROM base; save TO ticker path
                "--early-stop",    "0",
            ])
        else:
            print(f"▶ Phase 1/3 — Daily training  ({args.daily_episodes} episodes, no early stop)")
            rc, _ = run(base + [
                "--interval",      "1d",
                "--episodes",      str(args.daily_episodes),
                "--epsilon-start", "1.0",
                "--early-stop",    "0",
            ])
        if rc != 0:
            return {"ticker": ticker, "status": "FAILED", "phase": "daily_train"}
    else:
        print(f"⏭ Phase 1/3 — Skipped (refresh mode, weights exist)")

    # ── Phase 2: intraday fine-tune ────────────────────────────────────────────
    if args.refresh:
        # Weekly refresh: use live_train.py which fetches NEW bars not seen before
        # This avoids replaying the same 60-day dataset (causes overfitting/forgetting)
        print(f"\n▶ Phase 2/3 — Weekly refresh via live_train  (500 recent bars)")
        rc, _ = run([
            sys.executable, "scripts/live_train.py",
            "--ticker",    ticker,
            "--interval",  "5",
            "--dry-run",
            "--max-bars",  "500",
        ])
    else:
        # First-time setup: batch train on full 60-day history
        print(f"\n▶ Phase 2/3 — Intraday fine-tune  ({args.intraday_episodes} episodes, early-stop=5)")
        rc, _ = run(base + [
            "--interval",    "5m",
            "--episodes",    str(args.intraday_episodes),
            "--resume",      # loads from ticker-specific weights (not base_model)
            "--early-stop",  "5",
        ])
    if rc != 0:
        return {"ticker": ticker, "status": "FAILED", "phase": "intraday_train"}

    # ── Phase 3: dry-run test via consensus engine ────────────────────────────
    print(f"\n▶ Phase 3/3 — Consensus dry-run test  (300 bars)")
    rc, output = run([
        sys.executable, "scripts/consensus_trade.py",
        "--ticker",      ticker,
        "--interval",    "5",
        "--dry-run",
        "--max-bars",    "300",
        "--stop-loss",   str(args.stop_loss),
        "--take-profit", str(args.take_profit),
        "--daily-loss",  "0.10",   # 10% limit for test — don't shut down after 3%
        "--no-wait",
    ])

    metrics = parse_auto_trade_summary(output)
    win_rate = metrics.get("win_rate", 0.0)
    trades   = metrics.get("trades", 0)
    pnl      = metrics.get("pnl", 0.0)

    if win_rate >= STRONG_WIN_RATE and trades >= 5:
        status = "STRONG ✓✓"
    elif win_rate >= READY_WIN_RATE and trades >= 5:
        status = "READY  ✓"
    elif trades == 0:
        status = "NO TRADES  ✗  (threshold too high or no signals)"
    elif pnl < -5.0:
        status = "WEAK   ✗  (needs more training)"
    else:
        status = "MARGINAL ✗  (needs fine-tuning)"

    return {
        "ticker":   ticker,
        "status":   status,
        "win_rate": win_rate,
        "trades":   trades,
        "pnl_pct":  pnl,
        "weights":  weights,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="One-command stock setup: download → train → test → report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--ticker", nargs="+", required=True,
                   help="One or more NSE tickers to set up")
    p.add_argument("--refresh", action="store_true",
                   help="Skip daily training, just retrain intraday (weekly refresh)")
    p.add_argument("--daily-episodes",    type=int, default=75)
    p.add_argument("--intraday-episodes", type=int, default=50)
    p.add_argument("--stop-loss",    type=float, default=0.03)
    p.add_argument("--take-profit",  type=float, default=0.06)
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    tickers = [t if t.endswith((".NS", ".BO")) else t + ".NS" for t in args.ticker]
    results = []

    for ticker in tickers:
        result = setup_single(ticker, args)
        results.append(result)

    # ── Final report ──────────────────────────────────────────────────────────
    print(f"\n\n{'═'*70}")
    print(f"  SETUP REPORT  ({len(results)} stock{'s' if len(results)>1 else ''})")
    print(f"{'═'*70}")
    print(f"  {'TICKER':<16} {'WIN RATE':>9}  {'TRADES':>7}  {'P&L':>8}  STATUS")
    print(f"  {'─'*16} {'─'*9}  {'─'*7}  {'─'*8}  {'─'*26}")

    for r in results:
        if r.get("status") == "FAILED":
            print(f"  {r['ticker']:<16}  {'—':>9}  {'—':>7}  {'—':>8}  FAILED")
            continue
        wr  = f"{r['win_rate']*100:.1f}%"
        pnl = f"{r['pnl_pct']:+.2f}%"
        print(f"  {r['ticker']:<16}  {wr:>9}  {r['trades']:>7}  {pnl:>8}  {r['status']}")

    print(f"{'═'*70}\n")

    # save report
    report_path = Path("runs") / "setup_report.json"
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Report saved → {report_path}\n")


if __name__ == "__main__":
    main()
