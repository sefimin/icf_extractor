from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

from src.evaluator import Evaluator
from src.icf_codes_retriever import get_retriever, search_candidates
from src.icf_codes_validator import dedupe_validated_codes, validate_candidates
from src.query_generator import generate_queries_for_note


ProgressCallback = Callable[[str, int, int], None]
CancelCheck = Callable[[], bool]


@dataclass
class PipelineResult:
    queries: List[Dict[str, str]]
    candidates: List[Dict[str, object]]
    validated: List[List[object]]
    deduped_codes: Dict[str, str]
    predicted_rows: List[Dict[str, str]]
    metrics: Dict[str, object]
    fuzzy_metrics: Dict[str, object]


def load_input_df(path: Path) -> pd.DataFrame:
    """Load the input discharge notes dataframe."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    return pd.read_excel(path)


def get_patient_note(input_df: pd.DataFrame, patient_id: int, id_column: str = "PT#", note_column: str = "Text Note") -> str:
    """
    Retrieve a single note for a patient from an input DataFrame.

    This function has two modes of operation, depending on whether "id_column"
    exists in "input_df":

    1. ID-based lookup (preferred):
       If "id_column" is present in "input_df.columns", "patient_id" is
       treated as a patient identifier. The first row where
       "input_df[id_column] == patient_id" is returned. A "ValueError" is
       raised if no matching row is found.

    2. Index-based lookup (fallback):
       If "id_column" is NOT present, "patient_id" is interpreted as a
       zero-based row index into "input_df". An "IndexError" is raised if
       the index is out of bounds.

    In both modes, the note text is read from "note_column" in the selected
    row and returned as a string.

    Parameters
    ----------
    input_df:
        DataFrame containing at least the note column, and optionally an ID
        column.
    patient_id:
        Patient identifier (if "id_column" exists) or zero-based row index
        (if it does not).
    id_column:
        Name of the column holding patient identifiers. If this column does not
        exist, index-based lookup is used instead.
    note_column:
        Name of the column containing the free-text note.
    """
    if note_column not in input_df.columns:
        raise KeyError(f"Missing note column: {note_column}")
    if id_column in input_df.columns:
        matches = input_df[input_df[id_column] == patient_id]
        if matches.empty:
            raise ValueError(f"Patient ID {patient_id} not found in column {id_column}")
        return str(matches.iloc[0][note_column])
    if patient_id < 0 or patient_id >= len(input_df):
        raise IndexError(f"Patient index out of range: {patient_id}")
    return str(input_df.iloc[patient_id][note_column])


def run_pipeline_for_note(
    note_text: str,
    patient_id: int,
    max_values: Optional[int] = None,
    ground_truth_dir: Path = Path("data"),
    retriever=None,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> PipelineResult:
    """Run the full extraction pipeline for a single note."""
    # High-level flow: generate queries -> retrieve candidates -> validate -> dedupe -> evaluate
    queries = generate_queries_for_note(note_text)
    if max_values is not None:
        queries = queries[:max_values]

    retriever = retriever or get_retriever()
    candidates: List[Dict[str, object]] = []

    total_queries = len(queries)
    for idx, query_obj in enumerate(queries, start=1):
        if cancel_check and cancel_check():
            raise RuntimeError("Run cancelled by user.")
        candidates.append(
            search_candidates(
                retriever,
                query_obj["english_query"],
                query_obj["hebrew_context"],
            )
        )
        if progress_callback:
            progress_callback("retrieval", idx, total_queries)

    validated: List[List[object]] = []
    total_validations = len(candidates) if max_values is None else min(len(candidates), max_values)

    for idx, cand in enumerate(candidates[:total_validations], start=1):
        if cancel_check and cancel_check():
            raise RuntimeError("Run cancelled by user.")
        validated.append(
            validate_candidates(
                cand["hebrew_context"],
                cand["english_query"],
                cand["candidates"],
            )
        )
        if progress_callback:
            progress_callback("validation", idx, total_validations)

    predicted_by_code: Dict[str, Dict[str, str]] = {}
    for cand, validation_results in zip(candidates, validated):
        for selection in validation_results:
            if selection.code in predicted_by_code:
                continue
            predicted_by_code[selection.code] = {
                "code": selection.code,
                "title": selection.title,
                "hebrew_context": cand["hebrew_context"],
                "english_query": cand["english_query"],
                "reasoning": selection.reasoning,
            }

    predicted_rows = list(predicted_by_code.values())

    deduped_codes = dedupe_validated_codes(validated)

    evaluator = Evaluator(ground_truth_dir=str(ground_truth_dir))
    metrics = evaluator.calculate_metrics(patient_id, deduped_codes, fuzzy_parent_match=False)
    fuzzy_metrics = evaluator.calculate_metrics(patient_id, deduped_codes, fuzzy_parent_match=True)

    return PipelineResult(
        queries=queries,
        candidates=candidates,
        validated=validated,
        deduped_codes=deduped_codes,
        predicted_rows=predicted_rows,
        metrics=metrics,
        fuzzy_metrics=fuzzy_metrics,
    )
