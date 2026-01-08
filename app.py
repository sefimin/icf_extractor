from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

from src.build_index import build_icf_index
from src.config import DATA_DIR, RAG_DB_DIR
from src.icf_codes_retriever import get_retriever
from src.pipeline import get_patient_note, load_input_df, run_pipeline_for_note


DATA_PATH = DATA_DIR / "Input_discharge_note.xlsx"
GROUND_TRUTH_DIR = DATA_DIR


st.set_page_config(page_title="ICF Extractor", layout="wide")
st.title("ICF Extraction App")


def ensure_required_files() -> None:
    required = [
        DATA_DIR / "Input_discharge_note.xlsx",
        DATA_DIR / "ICF_Code_vocabulary.xlsx",
        DATA_DIR / "ICF_WHO manual 1.pdf",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        st.error("Missing required files in data/: " + ", ".join(missing))
        st.info("Please add the missing files to the data folder and reload the app.")
        st.stop()

    gt_files = list(DATA_DIR.glob("patient_*_output*.xlsx"))
    if not gt_files:
        st.warning("No patient ground-truth files found in data/. Precision/recall will be empty.")


def ensure_vector_db() -> None:
    db_path = Path(RAG_DB_DIR)
    if db_path.exists() and db_path.is_dir():
        return
    status = st.status("Preparing ICF index...", expanded=True)
    progress_bar = st.progress(0)

    def progress_callback(message: str, step: int, total: int) -> None:
        status.update(label=message, state="running")
        if total > 0:
            progress_bar.progress(min(int((step / total) * 100), 100))

    try:
        build_icf_index(progress_callback=progress_callback)
        status.update(label="ICF index ready.", state="complete")
        progress_bar.progress(100)
    except Exception as exc:
        status.update(label="Failed to build ICF index.", state="error")
        st.error(f"Index build failed: {exc}")
        st.info("Please add the required files to data/ and reload the app.")
        st.stop()


def load_ground_truth_df(patient_id: int) -> pd.DataFrame:
    search_pattern = f"patient_{patient_id}_output"
    matches = [
        path for path in DATA_DIR.glob("*.xlsx")
        if search_pattern in path.name.lower()
        and not path.name.startswith(("~$", "."))
    ]
    if not matches:
        return pd.DataFrame()
    df = pd.read_excel(matches[0])
    df.columns = df.columns.str.strip()
    human_col = next((c for c in df.columns if c.lower() == "human"), None)
    if human_col and human_col != "Human":
        df = df.rename(columns={human_col: "Human"})
    return df


def build_submission_table(patient_id: int, predicted_codes: Dict[str, str]) -> pd.DataFrame:
    """Build the required submission table with LLM and human flags."""
    gt_df = load_ground_truth_df(patient_id)
    if gt_df.empty:
        raise FileNotFoundError(f"No ground-truth file found for patient {patient_id}.")

    gt_df.columns = gt_df.columns.str.strip()
    human_col = next((c for c in gt_df.columns if c.lower() == "human"), None)
    if not human_col:
        raise ValueError("Ground-truth file missing Human column.")

    missing_cols = [c for c in ["Code", "Title"] if c not in gt_df.columns]
    if missing_cols:
        raise ValueError(f"Ground-truth file missing columns: {', '.join(missing_cols)}")

    gt_df["code"] = gt_df["Code"].astype(str).str.strip()
    gt_df["title"] = gt_df["Title"].astype(str).str.strip()
    gt_df["Human_ground_truth"] = gt_df[human_col].astype(str).str.lower().eq("yes").astype(int)

    pred_df = pd.DataFrame(
        [{"code": code, "title": title} for code, title in predicted_codes.items()]
    )
    if not pred_df.empty:
        pred_df["code"] = pred_df["code"].astype(str).str.strip()
        pred_df["title"] = pred_df["title"].astype(str).str.strip()

    merged = gt_df[["code", "title", "Human_ground_truth"]].merge(
        pred_df,
        on="code",
        how="outer",
        suffixes=("_gt", "_pred"),
    )
    merged["title"] = merged["title_gt"].where(merged["title_gt"].notna() & (merged["title_gt"] != ""), merged["title_pred"])
    merged["LLM_predicted"] = merged["code"].isin(predicted_codes.keys()).astype(int)
    merged["Human_ground_truth"] = merged["Human_ground_truth"].fillna(0).astype(int)

    return merged[["code", "title", "LLM_predicted", "Human_ground_truth"]]


@st.cache_data(show_spinner=False)
def cached_input_df(path: Path) -> pd.DataFrame:
    return load_input_df(path)


ensure_required_files()
ensure_vector_db()

input_df = cached_input_df(DATA_PATH)
patient_ids = input_df["PT#"].tolist() if "PT#" in input_df.columns else list(range(len(input_df)))


@st.cache_resource(show_spinner=False)
def cached_retriever(k: int):
    return get_retriever(k=k)

with st.sidebar:
    st.header("Run Settings")
    selected_patient = st.selectbox("Patient ID", patient_ids)
    limit_queries = st.checkbox("Debug: limit number of queries", value=False)
    max_values = None
    if limit_queries:
        max_values = int(st.number_input("Max queries/validations", min_value=1, value=10, step=1))
    retrieval_k = st.slider("Retrieval k (top candidates)", min_value=1, max_value=20, value=7, step=1)

    run_pipeline = st.button("Run Extraction", type="primary")
    stop_pipeline = st.button("Stop Run")

if stop_pipeline:
    st.session_state["cancel_run"] = True
    st.warning("Stop requested. The pipeline will halt at the next safe checkpoint.")


note_text = get_patient_note(input_df, selected_patient)
st.subheader("Selected Note")
st.text_area("Discharge note (read-only)", note_text, height=240, disabled=True)


if run_pipeline:
    st.session_state["cancel_run"] = False
    progress_bar = st.progress(0)
    status = st.empty()

    # Progress callback reports retrieval and validation stages to the UI.
    def progress_callback(stage: str, current: int, total: int) -> None:
        if total == 0:
            progress_bar.progress(0)
            return
        if stage == "retrieval":
            pct = int((current / total) * 50)
            status.write(f"Retrieving candidates {current}/{total}...")
        else:
            pct = 50 + int((current / total) * 50)
            status.write(f"Validating candidates {current}/{total}...")
        progress_bar.progress(min(pct, 100))

    try:
        with st.spinner("Running pipeline..."):
            results = run_pipeline_for_note(
                note_text=note_text,
                patient_id=selected_patient,
                max_values=max_values,
                ground_truth_dir=GROUND_TRUTH_DIR,
                retriever=cached_retriever(retrieval_k),
                progress_callback=progress_callback,
                cancel_check=lambda: st.session_state.get("cancel_run", False),
            )
        st.session_state["results"] = results
    except Exception as exc:
        if "cancelled" in str(exc).lower():
            st.warning("Pipeline cancelled.")
            st.stop()
        st.error(f"Pipeline failed: {exc}")
        st.stop()

    progress_bar.progress(100)
    status.write("Done.")

if "results" in st.session_state:
    results = st.session_state["results"]
    st.subheader("Results")
    strict_col, fuzzy_col = st.columns(2)
    with strict_col:
        st.caption("Strict match")
        st.metric("Precision", results.metrics.get("precision", 0))
        st.metric("Recall", results.metrics.get("recall", 0))
        st.metric("F1", results.metrics.get("f1", 0))
    with fuzzy_col:
        st.caption("Fuzzy parent match")
        st.metric("Precision", results.fuzzy_metrics.get("precision", 0))
        st.metric("Recall", results.fuzzy_metrics.get("recall", 0))
        st.metric("F1", results.fuzzy_metrics.get("f1", 0))

    tab_codes, tab_gt, tab_details = st.tabs(["Predicted Codes", "Ground Truth Codes", "Mismatch details"])

    with tab_codes:
        st.write(f"Total predicted codes: {len(results.deduped_codes)}")
        if results.predicted_rows:
            predicted_df = pd.DataFrame(results.predicted_rows)
            st.dataframe(predicted_df)
            export_name = f"predicted_codes_patient_{selected_patient}.tsv"
            export_path = DATA_DIR / export_name
            if st.button("Export predicted codes to data/"):
                predicted_df.to_csv(export_path, sep="\t", index=False, encoding="utf-8-sig")
                st.success(f"Saved {export_name} in data/.")
            if st.button("Export submission table to data/"):
                try:
                    submission_df = build_submission_table(selected_patient, results.deduped_codes)
                    submission_name = f"submission_patient_{selected_patient}.csv"
                    submission_path = DATA_DIR / submission_name
                    submission_df.to_csv(submission_path, index=False)
                    st.success(f"Saved {submission_name} in data/.")
                except Exception as exc:
                    st.error(f"Failed to build submission table: {exc}")
        else:
            st.info("No validated codes found.")

    with tab_gt:
        gt_df = load_ground_truth_df(selected_patient)
        if gt_df.empty:
            st.info("No ground-truth file found for this patient.")
        else:
            cols = [c for c in ["Code", "Title", "Human"] if c in gt_df.columns]
            if cols:
                st.dataframe(gt_df[cols])
            else:
                st.dataframe(gt_df)

    with tab_details:
        st.write("Missed ground-truth codes/titles:")
        st.write(results.metrics.get("missed", []))
        st.write("Extra predicted codes:")
        st.write(results.metrics.get("extra", []))
        parent_matches = results.fuzzy_metrics.get("parent_matches", [])
        if parent_matches:
            st.write("Matched via parent-child fallback:")
            st.dataframe(pd.DataFrame(parent_matches))
        st.write("Counts:")
        st.json(
            {
                "ground_truth_total": results.metrics.get("gt_total", 0),
                "predicted_total": len(results.deduped_codes),
                "matches": results.metrics.get("matches_count", 0),
            }
        )
else:
    st.info("Run the pipeline to view results and export predicted codes.")
