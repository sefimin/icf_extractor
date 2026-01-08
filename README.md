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
  - Example: copy `.env.example` to `.env` and fill in your key.
- Required data files (place in `data/`):
  - `Input_discharge_note.xlsx`
  - `ICF_Code_vocabulary.xlsx`
  - `ICF_WHO manual 1.pdf`
  - Ground-truth files like `patient_1_output_codes.xlsx` (optional but needed for precision/recall)
- First app run builds `data/merged_defs.pkl` and `data/icf_vector_db/` if missing. This can take a few minutes.

Run the app
```bash
poetry run streamlit run app.py
```

Smoke test (fast)
```bash
# In the UI, enable "Debug: limit number of queries" and set to 3,
# then run patient 1 to verify the pipeline works end-to-end.
```

Convenience script
```bash
./scripts/run_app.sh
```

Optional (notebook workflow)
```bash
poetry run jupyter lab
```
