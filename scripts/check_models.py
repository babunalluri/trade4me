#!/usr/bin/env python3
"""
Model Health Check — Tests every trained stock in one command
=============================================================
Scans runs/weights/ for all .pt files, runs a 300-bar dry-run
for each, and prints a ranked summary table.

Usage
-----
  python scripts/check_models.py               # test all trained stocks
  python scripts/check_models.py --bars 500    # longer test (more reliable)
  python scripts/check_models.py --ticker MAHABANK.NS NMDC.NS  # specific stocks
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Health-check all trained DDQN models")
    p.add_argument("--ticker",   nargs="+", default=None,
                   help="Specific tickers to test. Default: all .pt files in runs/weights/")
    p.add_argument("--bars",     type=int,   default=300,
                   help="Test bars per stock (default: 300)")
    p.add_argument("--stop-loss",   type=float, default=0.03)
    p.add_argument("--take-profit", type=float, default=0.06)
    p.add_argument("--weights-dir", default="runs/weights")
    return p.parse_args()


def ticker_from_file(pt_file: Path) -> str:
    """MAHABANK_NS.pt  →  MAHABANK.NS"""
    name = pt_file.stem                       # MAHABANK_NS
    # last underscore-separated segment is the exchange suffix
    parts = name.rsplit("_", 1)
    if len(parts) == 2:
        return f"{parts[0]}.{parts[1]}"       # MAHABANK.NS
    return name


def run_test(ticker: str, bars: int, sl: float, tp: float) -> dict:
    cmd = [
        sys.executable, "scripts/auto_trade.py",
        "--ticker",      ticker,
        "--interval",    "5",
        "--dry-run",
        "--max-bars",    str(bars),
        "--stop-loss",   str(sl),
        "--take-profit", str(tp),
        "--no-wait",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=180
        )
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return {"ticker": ticker, "error": "timeout"}
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}

    metrics = {"ticker": ticker}
    for line in output.splitlines():
        line = line.strip()
        if "Win rate" in line:
            try:
                metrics["win_rate"] = float(line.split()[-1].replace("%", ""))
            except ValueError:
                pass
        if "Trades executed" in line:
            try:
                metrics["trades"] = int(line.split()[-1])
            except ValueError:
                pass
        if "P&L" in line and "%" in line:
            try:
                metrics["pnl"] = float(line.split()[-1].replace("%", ""))
            except ValueError:
                pass
        if "Max drawdown" in line:
            try:
                metrics["drawdown"] = float(line.split()[-1].replace("%", ""))
            except ValueError:
                pass
        if "Risk blocks" in line:
            try:
                metrics["risk_blocks"] = int(line.split()[-1])
            except ValueError:
                pass
        if "Buy=" in line:
            try:
                parts = {p.split("=")[0]: int(p.split("=")[1])
                         for p in line.split() if "=" in p and p.split("=")[1].isdigit()}
                metrics["buys"]  = parts.get("Buy", 0)
                metrics["sells"] = parts.get("Sell", 0)
            except Exception:
                pass
    return metrics


def grade(m: dict) -> str:
    if "error" in m:
        return "ERROR"
    wr     = m.get("win_rate", 0)
    trades = m.get("trades", 0)
    buys   = m.get("buys", 0)
    sells  = m.get("sells", 0)
    total  = buys + sells
    balanced = (min(buys, sells) / max(total, 1)) > 0.10

    if trades == 0:
        return "NO TRADES  ✗"
    if not balanced:
        return "BIASED     ✗"
    if wr >= 55:
        return "STRONG    ✓✓"
    if wr >= 50:
        return "READY      ✓"
    if wr >= 40:
        return "WEAK       ~"
    return "POOR       ✗"


def main() -> None:
    args    = parse_args()
    wdir    = Path(args.weights_dir)

    if args.ticker:
        tickers = [t if "." in t else t + ".NS" for t in args.ticker]
    else:
        pt_files = sorted(wdir.glob("*.pt"))
        pt_files = [f for f in pt_files if f.stem != "base_model"]
        tickers  = [ticker_from_file(f) for f in pt_files]

    if not tickers:
        print(f"No .pt weight files found in {wdir}/")
        sys.exit(1)

    print(f"\n{'═'*75}")
    print(f"  Model Health Check  —  {len(tickers)} stock(s)  —  {args.bars} bars each")
    print(f"{'═'*75}\n")

    results = []
    for i, ticker in enumerate(tickers, 1):
        pt = wdir / f"{ticker.replace('.','_')}.pt"
        if not pt.exists():
            print(f"  [{i}/{len(tickers)}] {ticker:<16}  ✗ no weights file — skipping")
            results.append({"ticker": ticker, "error": "no weights"})
            continue
        print(f"  [{i}/{len(tickers)}] Testing {ticker} ...", end=" ", flush=True)
        m = run_test(ticker, args.bars, args.stop_loss, args.take_profit)
        g = grade(m)
        wr  = f"{m['win_rate']:.1f}%" if "win_rate" in m else "—"
        pnl = f"{m['pnl']:+.2f}%"    if "pnl"      in m else "—"
        print(f"win={wr}  P&L={pnl}  → {g}")
        results.append(m)

    # ── ranked summary table ───────────────────────────────────────────────────
    valid = [r for r in results if "win_rate" in r]
    valid.sort(key=lambda x: x.get("win_rate", 0), reverse=True)

    print(f"\n{'═'*75}")
    print(f"  RANKED RESULTS")
    print(f"{'═'*75}")
    print(f"  {'#':<3} {'TICKER':<16} {'WIN RATE':>9}  {'P&L':>8}  "
          f"{'TRADES':>7}  {'DD':>7}  {'SIGNALS':>12}  GRADE")
    print(f"  {'─'*3} {'─'*16} {'─'*9}  {'─'*8}  {'─'*7}  {'─'*7}  {'─'*12}  {'─'*14}")

    for rank, m in enumerate(valid, 1):
        wr  = f"{m.get('win_rate',0):.1f}%"
        pnl = f"{m.get('pnl',0):+.2f}%"
        dd  = f"{m.get('drawdown',0):.1f}%"
        sig = f"{m.get('buys',0)}B/{m.get('sells',0)}S"
        g   = grade(m)
        print(f"  {rank:<3} {m['ticker']:<16} {wr:>9}  {pnl:>8}  "
              f"{m.get('trades',0):>7}  {dd:>7}  {sig:>12}  {g}")

    # skipped/errored
    for m in results:
        if "win_rate" not in m:
            print(f"  {'—':<3} {m['ticker']:<16} {'—':>9}  {'—':>8}  {'—':>7}  {'—':>7}  {'—':>12}  {grade(m)}")

    print(f"{'═'*75}")

    # recommendation
    ready   = [r for r in valid if r.get("win_rate", 0) >= 50]
    strong  = [r for r in valid if r.get("win_rate", 0) >= 55]
    needs   = [r for r in valid if r.get("win_rate", 0) <  50]

    print(f"\n  READY TO TRADE ({len(ready)}): "
          + (", ".join(r["ticker"] for r in ready) or "none"))
    print(f"  NEEDS TRAINING ({len(needs)}): "
          + (", ".join(r["ticker"] for r in needs) or "none"))

    if ready:
        tlist = " ".join(r["ticker"] for r in ready)
        print(f"\n  Run ready stocks:")
        print(f"  python scripts/auto_trade.py --ticker {tlist} \\")
        print(f"      --interval 5 --dry-run --stop-loss 0.03 --take-profit 0.06")

    if needs:
        for r in needs:
            print(f"\n  Retrain {r['ticker']}:")
            print(f"  python scripts/setup_stock.py --ticker {r['ticker']}")

    print()


if __name__ == "__main__":
    main()
