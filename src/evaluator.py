import os
import re
from typing import Dict, List, Set, Tuple

import pandas as pd


class Evaluator:
    """Evaluate predicted ICF codes against ground truth."""

    def __init__(self, ground_truth_dir: str = "../data") -> None:
        self.gt_dir = ground_truth_dir 
        self.ground_truth = {}  # Cache for ground truth data

    def _normalize_title(self, text: str) -> str:
        """
        Helper to normalize titles for comparison.
        Removes leading dashes, extra spaces, and converts to lower case.
        """
        if not isinstance(text, str):
            return ""
        # Remove leading dashes or bullets often found in copy-pasted text (e.g., "- Walking")
        text = re.sub(r'^[\s\-\u2013\u2014]+', '', text)
        return text.strip().lower()
        
    def get_ground_truth(self, patient_id: int) -> List[Dict[str, str]]:
        """
        Returns a LIST of dictionaries: [{'code': 'd450', 'title': 'Walking'}, ...]
        Only returns rows where Human == 'yes'.
        """

        # Check if calculated before
        if patient_id in self.ground_truth:
            return self.ground_truth[patient_id]

        # Finds: "Patient_1_Output_Codes.xlsx"
        # Adjust logic to match your exact filenames
        try:
            # 1. Find the file (Case Insensitive)
            search_pattern = f"patient_{patient_id}_output".lower()
            
            files = [
                f for f in os.listdir(self.gt_dir)
                if (
                    search_pattern in f.lower()
                    and f.lower().endswith(".xlsx")
                    and not f.startswith(("~$", "."))
                )
            ]
                        
            if not files:
                print(f"Warning: No GT file found containing '{search_pattern}'")
                return [] # Return empty list, not set

            # Take the first match
            path = os.path.join(self.gt_dir, files[0])
            df = pd.read_excel(path)
            
            # 2. Normalize Columns
            df.columns = df.columns.str.strip()
            
            # 3. Filter for Human == 'yes' (Case insensitive)
            # Ensure 'Human' column exists
            human_col = next((c for c in df.columns if c.lower() == 'human'), None)
            if not human_col:
                print("Warning: 'Human' column missing in GT file.")
                return []

            filtered_df = df[df[human_col].astype(str).str.lower() == 'yes'].copy()
            
            # 4. Extract Code and Title pairs
            gt_data = []
            for _, row in filtered_df.iterrows():
                # Handle potential missing codes (NaN)
                raw_code = row.get('Code', '')
                code = str(raw_code).strip() if pd.notna(raw_code) else ""
                
                # Handle titles
                raw_title = row.get('Title', '')
                title = str(raw_title).strip() if pd.notna(raw_title) else ""
                
                gt_data.append({'code': code, 'title': title})
            
            self.ground_truth[patient_id] = gt_data
            return self.ground_truth[patient_id]
        except Exception as e:
            print(f"Error loading GT: {e}")
            return set()

    def _build_prediction_maps(self, predicted_code_title_dict: Dict[str, str]) -> Tuple[Set[str], Dict[str, str]]:
        """Build lookup maps for predicted codes and titles."""
        pred_codes = set(predicted_code_title_dict.keys())
        pred_title_map = {}
        for p_code, p_title in predicted_code_title_dict.items():
            norm_title = self._normalize_title(p_title)
            if norm_title:
                pred_title_map[norm_title] = p_code
        return pred_codes, pred_title_map

    def _build_parent_match_map(self, pred_codes: Set[str]) -> Dict[str, str]:
        """Build a map of parent codes to matching predicted child codes."""
        parent_map = {}
        for code in pred_codes:
            if not code or code == 'nan':
                continue
            for i in range(3, len(code)):
                parent = code[:i]
                if parent not in parent_map:
                    parent_map[parent] = code
        return parent_map

    def _match_ground_truth(
        self,
        gt_list: List[Dict[str, str]],
        pred_codes: Set[str],
        pred_title_map: Dict[str, str],
        parent_map: Dict[str, str],
    ) -> Tuple[Set[int], Set[str], List[Dict[str, str]]]:
        """Match ground truth items to predicted codes."""
        matched_gt_indices = set()
        matched_pred_codes = set()
        parent_matches = []
        use_parent_map = bool(parent_map)

        for i, gt_item in enumerate(gt_list):
            gt_code = gt_item.get('code', '')
            gt_title = gt_item.get('title', '')
            match_code = None
            matched_by_parent = False

            if gt_code and gt_code != 'nan' and gt_code in pred_codes:
                match_code = gt_code
            elif use_parent_map and gt_code and gt_code != 'nan':
                match_code = parent_map.get(gt_code)
                matched_by_parent = match_code is not None

            if match_code is None and gt_title:
                norm_gt_title = self._normalize_title(gt_title)
                if norm_gt_title:
                    match_code = pred_title_map.get(norm_gt_title)

            if match_code:
                matched_gt_indices.add(i)
                matched_pred_codes.add(match_code)
                if matched_by_parent:
                    parent_matches.append(
                        {
                            "gt_code": gt_code,
                            "gt_title": gt_title,
                            "matched_pred_code": match_code,
                        }
                    )

        return matched_gt_indices, matched_pred_codes, parent_matches

    def _collect_missed(self, gt_list: List[Dict[str, str]], matched_gt_indices: Set[int]) -> List[str]:
        """Collect ground-truth items that were missed."""
        missed_gt = []
        for i, item in enumerate(gt_list):
            if i not in matched_gt_indices:
                code = item.get('code', '')
                label = code if code and code != 'nan' else item.get('title', '')
                missed_gt.append(label)
        return missed_gt

    def calculate_metrics(
        self,
        patient_id: int,
        predicted_code_title_dict: Dict[str, str],
        fuzzy_parent_match: bool = False,
    ) -> Dict[str, object]:
        """predicted_code_title_dict is a dictionary with key as code and title as value."""
        gt_list = self.get_ground_truth(patient_id)

        pred_codes, pred_title_map = self._build_prediction_maps(predicted_code_title_dict)
        parent_map = self._build_parent_match_map(pred_codes) if fuzzy_parent_match else {}
        matched_gt_indices, matched_pred_codes, parent_matches = self._match_ground_truth(
            gt_list,
            pred_codes,
            pred_title_map,
            parent_map,
        )

        tp_count = len(matched_gt_indices)
        missed_gt = self._collect_missed(gt_list, matched_gt_indices)
        extra_pred = list(pred_codes - matched_pred_codes)

        total_gt = len(gt_list)
        total_pred = len(pred_codes)

        precision = tp_count / total_pred if total_pred > 0 else 0.0
        recall = tp_count / total_gt if total_gt > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 2),
            "recall": round(recall, 2),
            "f1": round(f1, 2),
            "matches_count": tp_count,
            "missed": missed_gt,     # List of strings (Code or Title)
            "extra": extra_pred,     # List of codes
            "gt_total": total_gt,
            "parent_matches": parent_matches,
        }
