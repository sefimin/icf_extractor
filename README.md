Environment & setup

This project uses Poetry (pyproject.toml) and requires Python >= 3.11.

Preferred setup (macOS Homebrew Python 3.11):

1. Ensure Homebrew Python 3.11 is installed:

```bash
brew install python@3.11
```

2. Run the helper script to install Poetry (if missing), configure Poetry to use the Homebrew Python, and install dependencies:

```bash
./scripts/setup_poetry_env.sh
```

This script uses the Homebrew Python binary at `$(brew --prefix python@3.11)/bin/python3.11` and then runs `poetry env use` followed by `poetry install`.

Manual alternative:

```bash
PYTHON_BIN="$(brew --prefix python@3.11)/bin/python3.11"
$PYTHON_BIN -m pip install --user poetry    # if poetry missing
poetry env use "$PYTHON_BIN"
poetry install
```

Notes
- API keys and secrets: place `OPENAI_API_KEY` and other secrets in a local `.env` file (or export as environment variables). Do not commit `.env`.
- Notebooks: open `notebooks/01_analysis.ipynb` with `jupyter lab` or `poetry run jupyter lab` after activating the Poetry shell.
