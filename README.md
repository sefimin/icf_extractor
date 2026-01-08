# ICF Extractor



## Environment & setup

**Prerequisites**
This project uses Poetry (pyproject.toml) and requires Python >= 3.11.
You will also need OpenAI key.

Preferred setup (macOS Homebrew Python 3.11):

1. clone repo
```bash
git clone https://github.com/sefimin/icf_extractor.git
cd icf_extractor
```

2. Ensure Homebrew Python 3.11 is installed:

```bash
brew install python@3.11
```

3. Run the helper script to install Poetry (if missing), configure Poetry to use the Homebrew Python, and install dependencies:

```bash
./scripts/setup_poetry_env.sh
```

This script uses the Homebrew Python binary at `$(brew --prefix python@3.11)/bin/python3.11` and then runs `poetry env use` followed by `poetry install --no-root`.

4. Create the folder `data/`, Place the required data files in the folder (this repo does not include them):
   - `Input_discharge_note.xlsx`
   - `ICF_Code_vocabulary.xlsx`
   - `ICF_WHO manual 1.pdf`
   - Ground-truth files like `patient_1_output_codes.xlsx` (optional but needed for precision/recall)

Manual alternative (if not using the script):

```bash
PYTHON_BIN="$(brew --prefix python@3.11)/bin/python3.11"
$PYTHON_BIN -m pip install --user poetry    # if poetry missing
poetry env use "$PYTHON_BIN"
poetry install --no-root
``` 

5. Create a .env file in the root directory with your api key.
place `OPENAI_API_KEY` and other secrets in a local `.env` file (or export as environment variables). Do not commit `.env`.
  - Example: copy `.env.example` to `.env` and fill in your key.

Notes
- Local caching:
  - LangChain responses are cached locally in `.langchain.db` to speed up iterative runs and reduce API calls.
- First app run builds `data/merged_defs.pkl` and `data/icf_vector_db/` if missing. This can take a few minutes.

6. **Runing the app**
```bash
poetry run streamlit run app.py
```

**NOTE**: running the app for the first time invokes building the vector DB and might take a few minutes!

- Smoke test (fast) - optional:
In the UI, enable "Debug: limit number of queries" and set to 3,
then run patient 1 to verify the pipeline works end-to-end.

---

## Repository structure
```text
icf_extractor/
├─ app.py                         # Streamlit UI
├─ README.md                      # Setup + assignment write-up
├─ pyproject.toml                 # Poetry dependencies
├─ poetry.lock                    # Locked dependency versions
├─ .env.example                   # Example env var file (no secrets)
├─ scripts/
│  └─ setup_poetry_env.sh          # Poetry setup helper (macOS)
├─ data/                           # Input files and generated artifacts (not tracked)
├─ results/                        # Final predicted codes per patient (TSV)
├─ notebooks/                      # Exploration and analysis notebooks
├─ src/                            # Pipeline + retrieval + evaluation code
│  ├─ __init__.py                   # Package marker
│  ├─ build_index.py                # Index building and merged defs generation
│  ├─ config.py                     # Global config (models, paths, API keys)
│  ├─ data_loader.py                # Load/parse PDF + Excel sources
│  ├─ evaluator.py                  # Precision/recall/F1 evaluation
│  ├─ icf_codes_retriever.py        # Candidate retrieval over vector DB
│  ├─ icf_codes_validator.py        # LLM-based candidate validation
│  ├─ llm_client.py                 # LLM client interface + OpenAI impl
│  ├─ models.py                     # Pydantic schemas
│  ├─ pipeline.py                   # End-to-end orchestration
│  ├─ query_generator.py            # Hebrew note -> English queries
│  └─ rag_utils.py                  # RAG text construction helpers
```

---

## Assignment write-up

### Pipeline overview (end-to-end)
The system transforms a Hebrew discharge note into structured ICF codes using a two-stage approach: generate English search queries per Hebrew segment, retrieve candidate ICF codes from a vector index, then validate each candidate using strict evidence rules. This is designed to keep retrieval broad and shift the final decision to a context-aware validator.

### Pipeline and design choices
- Data preparation (ICF vocabulary + manual):
  - Parsed the ICF vocabulary Excel into a flat table of codes and titles.
  - Extracted definitions from the WHO ICF manual PDF (pages 53–219), normalized code strings, and merged with the vocabulary.
  - Result is persisted as `merged_defs.pkl` and used to build the vector index.
- Index building:
  - Built a Chroma vector database over “RAG content” that combines hierarchy context, title, and detailed notes (definition text from the ICF manual).
  - Index creation is triggered automatically if missing.
- Retrieval:
  - Used a retriever to allow the LLM to translate English queries into filtered searches over the index metadata.
  - Parameter 'k' is exposed in the UI to control how many candidates are retrieved per query.
  - Strategy: Retrieves k=7 (default value) candidates per query gave the best balanca (using trial and error) of getting broad enough but not too broad candidates. The logic later (during validation) is responsible for filtering out irrelevant codes.
- Query generation (Hebrew -> English):
  - The LLM segments the Hebrew discharge note and generates neutral English “search queries” per segment.
  - These queries drive retrieval, reducing the need for the validator to read the full note every time.
  - Optimization: Uses a "Specific > Generic" rule. If the text says "Back pain", it extracts "Pain in back" (Specific) and ignores "Pain" (Generic).
- Candidate validation:
  - For each query, candidates are validated using strict rules that require **explicit evidence** in the **Hebrew context**.
  - Logic: Implements a "Triangle of Truth" check:
    - Does the code match the English Query?
    - Is it supported by the Hebrew Evidence?
    - Is it not too specific (e.g., rejecting "Walking on ice" if text just says "Walking")?
- Deduplication and evaluation:
  - Evaluation is reported both with strict metrics and fuzzy parent-child matching metrics.
    - Looking at many examples, my code found what seemed to be correct codes while the ground truth provided only a parent code.

### Manual PDF parsing sanity check
- While parsing the PDF, I found 122 codes that appear in the Excel vocabulary but not in the PDF text.
- To verify this wasn’t a parsing mistake, I used Gemini (in a notebook, not in the production app) to confirm these codes do not appear in the PDF.

### Prompting techniques used (with examples)
- **Few-shot prompting** (query generation and validation)

- **Negative reasoning** rules. For example, in validator:
  ```text
  REJECT HALLUCINATIONS: If the code implies details that are NOT in the Hebrew text, REJECT it.
  REJECT OVER-SPECIFICITY: If the text says "Difficulty Moving" (General), reject "Difficulty Moving Hand" (Specific).
  REJECT GENERIC STATUS: If the Hebrew context is a generic status update (e.g., "במגמת שיפור"), REJECT all codes.
  ```

- **Reasoning-first decisions**, e.g.
  ```text
  You must explain your reasoning before deciding True/False.
  ```
  This reduces unstable yes/no outputs and encourages explicit evidence matching.

- **Output reasoning before final verdict**, like in the icf_codes validator.

- **Strict evidence rules**
  ```text
  Evidence Match: The Hebrew Text explicitly supports this concept.
  ```

### UI features
- Select a patient and view the discharge note.
- Run the full pipeline with progress reporting.
- View predicted codes with Hebrew evidence context.
- View ground-truth codes and mismatch details.
- Export predicted codes and the required submission table format.

### Results discussion
- See my result files under the folder `results` (`submission_codes_patient_x.tsv`).
- There is a tension between building a strong extractor and optimizing for the provided output files.
  - I did not “train” or tune the system to the output files specifically.
  - A better evaluation dataset would be more explicit and consistent with the ICF hierarchy.
  - Many times, I did not "agree" with the ground truth, and I found it missing correct codes that I was able to extract.
- Fuzzy matching:
  - Often the model predicts a correct child code while the ground truth lists only the parent.
  - I report both strict metrics and fuzzy parent-child metrics to show this effect.
- Precision is low mainly because the extractor is recall-oriented and outputs many codes that are clinically relevant, but not present in the labeled files.
  - The ground truth often omits relevant findings or uses inconsistent hierarchy levels (see ground-truth issues section), so many correct predictions are counted as false positives.
  - I will add concrete examples of such valid-but-unlabeled predictions.

### Results (per patient)
Strict matching
| Patient | Predicted codes | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| p1 | 59 | 0.03 | 0.29 | 0.06 |
| p2 | 93 | 0.05 | 0.45 | 0.10 |
| p3 | 15 | 0.13 | 0.22 | 0.17 |
| p4 | 20 | 0.15 | 0.30 | 0.20 |
| p5 | 57 | 0.23 | 0.59 | 0.33 |

Fuzzy parent-child matching
| Patient | Predicted codes | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| p1 | 59 | 0.03 | 0.29 | 0.06 |
| p2 | 93 | 0.08 | 0.64 | 0.13 |
| p3 | 15 | 0.20 | 0.33 | 0.25 |
| p4 | 20 | 0.25 | 0.50 | 0.33 |
| p5 | 57 | 0.23 | 0.59 | 0.33 |

#### Final predicted outputs
- TSV files with one row per predicted code are stored in `results/` (e.g., `submission_patient_1.csv`).

### Ground-truth file issues (summary)
I did some manual analysis of the ground truth files, here are some of the issues I found:
- **Categories without codes** appear in the GT files (e.g., patient 1 lists “- - - Pain”).
- **Invented or invalid codes** appear (e.g., patient 2 includes d929 “Community, social and civil life” and d650.1 “Major Life Areas,” which are not valid codes in the valid format).
- **Missing codes for explicit concepts** (e.g., patient 3 lacks “- - - - - - Pain in lower limb” - it should have it. My pipeline identifis it).
- **Code/title mismatches or wrong code assignments** (e.g., patient 3 lists d850 for “Employment,” but the code belongs elsewhere).
- **Formatting and typo issues in titles** (e.g., patient 5: “Moving around in different loactions,” instead of locations, “washing onself,” instead of oneself, missing dashes).

### Future work
- Extract severities (qualifiers):
  - Use the ICF qualifiers (.0, .1, etc., e.g., described around page 53 and in the excel table right after the codes).
- Extract higher-level categories even when codes are missing, to reflect hierarchy.
- Add similarity thresholds to the retriever:
  - I intentionally deferred strict filtering to the validator, which has access to Hebrew context.
- Support English discharge notes directly (not sure how it will act on english notes).
- Handle negation (e.g., “no difficulty walking” vs. "can't walk") - right now will produce the same output
