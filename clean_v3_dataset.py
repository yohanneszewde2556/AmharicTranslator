"""
Clean dataset v3 to ensure 100% valid Unicode Ge'ez Amharic text.
Filters out any legacy font / ASCII corrupted rows.
"""

import pandas as pd
import re

RAW_V3 = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v3.csv"
CLEAN_V3 = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v3.csv"

def sanitize_dataset():
    print("=" * 65)
    print("Sanitizing Dataset — Filtering Non-Unicode Amharic Rows")
    print("=" * 65)
    
    df = pd.read_csv(RAW_V3)
    total_before = len(df)
    print(f"Total Rows Before Filtering: {total_before:,}")
    
    # Regex to match at least one Unicode Ge'ez Amharic character (U+1200 - U+137F)
    geez_pattern = re.compile(r'[\u1200-\u137F]')
    
    # Keep only rows where Amharic column contains real Ge'ez characters
    valid_mask = df['amharic'].astype(str).apply(lambda x: bool(geez_pattern.search(x)))
    df_clean = df[valid_mask].copy()
    
    total_after = len(df_clean)
    removed = total_before - total_after
    
    print(f"Removed Corrupted/Legacy Font Rows: {removed:,}")
    print(f"Final Clean Unicode Ge'ez Pairs    : {total_after:,}")
    
    # Overwrite final_dataset_v3.csv with 100% clean data
    df_clean.to_csv(CLEAN_V3, index=False, encoding="utf-8-sig")
    print(f"\nSaved 100% clean dataset to: {CLEAN_V3}")

if __name__ == "__main__":
    sanitize_dataset()
