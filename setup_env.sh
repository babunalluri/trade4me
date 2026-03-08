#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────────
# setup_env.sh — create the virtual environment and install all dependencies
#
# Usage:
#   bash setup_env.sh            # create .venv and install
#   bash setup_env.sh --clean    # delete existing .venv first, then reinstall
# ────────────────────────────────────────────────────────────────────────────

set -euo pipefail

VENV_DIR=".venv"
PYTHON="${PYTHON:-python3}"   # override with: PYTHON=/opt/homebrew/bin/python3.11 bash setup_env.sh

# ── helpers ──────────────────────────────────────────────────────────────────
green() { printf '\033[0;32m%s\033[0m\n' "$*"; }
red()   { printf '\033[0;31m%s\033[0m\n' "$*"; }

# ── parse args ────────────────────────────────────────────────────────────────
CLEAN=0
for arg in "$@"; do
  [[ "$arg" == "--clean" ]] && CLEAN=1
done

# ── clean if requested ────────────────────────────────────────────────────────
if [[ $CLEAN -eq 1 && -d "$VENV_DIR" ]]; then
  green "Removing existing virtual environment..."
  rm -rf "$VENV_DIR"
fi

# ── verify python ─────────────────────────────────────────────────────────────
if ! command -v "$PYTHON" &>/dev/null; then
  red "Python interpreter not found: $PYTHON"
  red "Set the PYTHON env var, e.g.  PYTHON=python3.11 bash setup_env.sh"
  exit 1
fi

PY_VER=$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
green "Using Python $PY_VER  ($($PYTHON -c 'import sys; print(sys.executable)'))"

# ── create venv ───────────────────────────────────────────────────────────────
if [[ ! -d "$VENV_DIR" ]]; then
  green "Creating virtual environment in $VENV_DIR ..."
  "$PYTHON" -m venv "$VENV_DIR"
fi

# ── activate ──────────────────────────────────────────────────────────────────
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
green "Virtual environment activated: $(which python)"

# ── upgrade pip ───────────────────────────────────────────────────────────────
pip install --quiet --upgrade pip

# ── install dependencies ──────────────────────────────────────────────────────
green "Installing dependencies from requirements.txt ..."
pip install --upgrade -r requirements.txt

# ── editable install ──────────────────────────────────────────────────────────
if [[ -f pyproject.toml ]]; then
  green "Installing trade4me in editable mode ..."
  pip install -e ".[dev]" --quiet
fi

# ── smoke test ────────────────────────────────────────────────────────────────
green "Running quick smoke test ..."
python - <<'EOF'
from trade4me import DDQNTrader, calculate_reward
import numpy as np
agent = DDQNTrader(state_dim=6, action_dim=3)
q = agent.q_values(np.random.rand(6).astype("float32"))
r = calculate_reward(0, 100.0, 102.0, position=0)
print(f"  Q-values: {q.round(4)}")
print(f"  Reward (Buy +2%): {r:.6f}")
print("  Smoke test PASSED")
EOF

echo ""
green "────────────────────────────────────────────────"
green " Setup complete!  Activate with:"
green "   source $VENV_DIR/bin/activate"
green ""
green " Quick start:"
green "   python scripts/train.py"
green "   python scripts/predict.py data/sample/ohlcv_sample.csv"
green "   pytest tests/"
green "────────────────────────────────────────────────"
