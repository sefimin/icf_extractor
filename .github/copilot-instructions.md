Purpose
Provide concise, actionable guidance so AI coding agents are immediately productive in this repository.

Repository quick facts
- **Project type:** Python data-science / extraction pipeline
- **Key files:** [pyproject.toml](pyproject.toml#L1) (dependencies and python requirement), [notebooks/01_analysis.ipynb](notebooks/01_analysis.ipynb) (primary analysis), `data/` (input datasets)
- **Python:** requires >=3.11 (see `pyproject.toml`)
- **Dependencies:** declared in `pyproject.toml` (notable: `openai`, `pandas`, `pydantic`, `streamlit`, `python-dotenv`)

What an agent should do first
- Read [pyproject.toml](pyproject.toml#L1) to confirm runtime and deps before making edits.
- Open [notebooks/01_analysis.ipynb](notebooks/01_analysis.ipynb) to understand current analysis flow — most logic and experiment code lives in notebooks rather than a `src/` package.
- Check the `data/` directory contents; treat files there as input data (do not delete or modify raw files without explicit instructions).

Environment & run hints (project-specific)
- Preferred setup: this project uses a `pyproject.toml` build backend. Use `poetry` if available: `python -m pip install poetry` then `poetry install` and `poetry shell` to run commands in the same environment as the author.
- Alternative setup: create a venv and install the main libraries listed in `pyproject.toml` (Python >=3.11).
- API keys and secrets: the project includes `python-dotenv` in dependencies. Expect OpenAI and other secrets in an `.env` file (look for `OPENAI_API_KEY`). Never hardcode secrets or print them to logs.
- Notebooks: to run or iterate, use `jupyter lab`/`notebook` or `poetry run jupyter lab` so kernel packages match environment.

Code & contribution patterns discovered here
- Single-module / notebook-first layout: There is no `src/` package or test folder. Changes that add reusable logic should introduce a small module (e.g., `icf_extractor/` or `src/`) and import it from notebooks.
- Config through environment: use `.env` and `python-dotenv` for configuration (do not create project-global configuration files unless necessary).
- OpenAI usage: `openai` is a declared dependency. Keep API interactions isolated behind helper functions (so prompts and network calls are easy to stub/mask in PRs).

What NOT to assume
- There are no tests or CI files in the repo to run. Do not assume a test runner is present — add minimal tests if changing core logic.
- `README.md` is referenced in `pyproject.toml` but may be missing; update README when adding onboarding steps.

Examples and concrete pointers
- To inspect dependencies: open [pyproject.toml](pyproject.toml#L1).
- To run the analysis interactively: start a notebook server in the project root and open [notebooks/01_analysis.ipynb](notebooks/01_analysis.ipynb).
- To add reusable code: create a new package directory at the project root (for example `icf_extractor/`) and import from notebooks using relative imports.

Safety, privacy, and secrets
- Do not expose values from `.env` or from local environment in PRs or comments. When demonstrating OpenAI prompt examples, sanitize keys and patient data.

When to ask a human
- If data in `data/` looks sensitive or contains PHI, ask before modifying or using it in demos.
- If running the code would require adding secrets (OpenAI key, DB creds), request guidance on a safe test key or sandbox.

If anything is unclear, ask the repo owner for missing files (README, example `.env`) or for preferred packaging (poetry vs pip).

Feedback
After applying changes to code or notebooks, ask the user: "Do you want me to run the notebook, add a small `src/` module, or create a README with setup commands?"
