#!/usr/bin/env bash
set -euo pipefail

if ! command -v brew >/dev/null 2>&1; then
  echo "Error: Homebrew not found. Install from https://brew.sh/ first."
  exit 1
fi

# Use Homebrew-installed Python 3.11 to create / point Poetry env
PYTHON_BIN="$(brew --prefix python@3.11)/bin/python3.11"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Error: Python not found at $PYTHON_BIN"
  echo "Install with: brew install python@3.11"
  exit 1
fi

echo "Using Python: $PYTHON_BIN"

# Install poetry to user site if missing
if ! command -v poetry >/dev/null 2>&1; then
  echo "Poetry not found — installing to user site packages (requires pip)."
  "$PYTHON_BIN" -m pip install --user poetry
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v poetry >/dev/null 2>&1; then
  echo "Error: Poetry install failed or is not on PATH."
  exit 1
fi

echo "Configuring poetry to use $PYTHON_BIN for this project..."
poetry env use "$PYTHON_BIN"

echo "Installing project dependencies from pyproject.toml..."
poetry install --no-root

echo "Done. To activate the Poetry shell run: poetry shell"
