import pandas as pd
import os
import re


class Evaluator:
    def __init__(self, ground_truth_dir="./data"):
        self.gt_dir = ground_truth_dir

    def _normalize_title(self, text):
        """
        Helper to normalize titles for comparison.
        Removes leading dashes, extra spaces, and converts to lower case.
        """
        if not isinstance(text, str):
            return ""
        # Remove leading dashes or bullets often found in copy-pasted text (e.g., "- Walking")
        text = re.sub(r'^[\s\-\u2013\u2014]+', '', text)
        return text.strip().lower()
        
    def get_ground_truth(self, patient_id):
        """
        Returns a LIST of dictionaries: [{'code': 'd450', 'title': 'Walking'}, ...]
        Only returns rows where Human == 'yes'.
        """
        # Finds: "Patient_1_Output_Codes.xlsx"
        # Adjust logic to match your exact filenames
        try:
            # 1. Find the file (Case Insensitive)
            search_pattern = f"patient_{patient_id}_output".lower()
            
            files = [f for f in os.listdir(self.gt_dir) 
                     if search_pattern in f.lower() and f.lower().endswith(".xlsx")]
            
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
            
            return gt_data
        except Exception as e:
            print(f"Error loading GT: {e}")
            return set()

    def calculate_metrics(self, patient_id, predicted_code_title_dict):
        '''predicted_code_title_dict is a dictionary with key as code and title as value.'''
        # TODO stopped here
        gt_list = self.get_ground_truth(patient_id)
        
        # Prepare Predictions
        # We need a reverse lookup for title matching: { normalized_title: [code1, code2] }
        pred_codes = set(predicted_code_title_dict.keys())
        pred_title_map = {}
        
        for p_code, p_title in predicted_code_title_dict.items():
            norm_title = self._normalize_title(p_title)
            if norm_title:
                if norm_title not in pred_title_map:
                    pred_title_map[norm_title] = []
                pred_title_map[norm_title].append(p_code)

        # Trackers
        matched_gt_indices = set() # Indices of GT items we successfully found
        matched_pred_codes = set() # Codes from our prediction that we "used" for a match

        # --- MATCHING LOGIC ---
        
        for i, gt_item in enumerate(gt_list):
            gt_code = gt_item['code']
            gt_title = gt_item['title']
            match_found = False

            # 1. Try EXACT CODE Match
            # We ignore code matching if GT code is missing/nan
            if gt_code and gt_code != 'nan' and gt_code in pred_codes:
                matched_gt_indices.add(i)
                matched_pred_codes.add(gt_code)
                match_found = True
            
            # 2. If no code match, try FUZZY TITLE Match
            if not match_found and gt_title:
                norm_gt_title = self._normalize_title(gt_title)
                
                # Check if this title exists in our predictions
                if norm_gt_title in pred_title_map:
                    matched_gt_indices.add(i)
                    # Mark the predicted code associated with this title as "used"
                    # We take the first code that maps to this title
                    found_pred_code = pred_title_map[norm_gt_title][0]
                    matched_pred_codes.add(found_pred_code)
                    match_found = True

        # --- CALCULATE METRICS ---
        
        tp_count = len(matched_gt_indices)
        
        # False Negatives: GT items we didn't find
        missed_gt = []
        for i, item in enumerate(gt_list):
            if i not in matched_gt_indices:
                # Store readable label (Code if exists, else Title)
                label = item['code'] if item['code'] and item['code'] != 'nan' else item['title']
                missed_gt.append(label)

        # False Positives: Predictions that didn't match anything
        # (Total Predicted Codes - Codes that were used for a match)
        extra_pred = list(pred_codes - matched_pred_codes)
        
        # Counts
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
            "gt_total": total_gt
        }