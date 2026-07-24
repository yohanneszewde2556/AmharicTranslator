"""
Merge 4,968 Tesseract OCR extracted dictionary pairs into final_dataset_v2.csv
to generate clean, expanded final_dataset_v3.csv.
"""

import pandas as pd
import re
import os

V2_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v2.csv"
OCR_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean_ocr.csv"
V3_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v3.csv"

def merge_ocr_dataset():
    print("=" * 65)
    print("Merging Pristine Tesseract OCR Dictionary Pairs into v3 Dataset")
    print("=" * 65)
    
    # Load v2 dataset
    df_v2 = pd.read_csv(V2_PATH)
    print(f"v2 Baseline Parallel Pairs: {len(df_v2):,}")
    
    # Load OCR dataset
    df_ocr = pd.read_csv(OCR_PATH)
    print(f"OCR Extracted Dictionary   : {len(df_ocr):,}")
    
    # Select clean columns
    df_ocr_clean = df_ocr[['amharic', 'english']].dropna()
    
    # Filter for valid English and Amharic script
    geez_pattern = re.compile(r'[\u1200-\u137F]')
    df_ocr_clean = df_ocr_clean[df_ocr_clean['amharic'].astype(str).apply(lambda x: bool(geez_pattern.search(x)))]
    df_ocr_clean = df_ocr_clean[df_ocr_clean['english'].str.len() > 3]
    
    # Concatenate datasets
    df_v3 = pd.concat([df_v2, df_ocr_clean], ignore_index=True)
    
    # Deduplicate
    before_dedup = len(df_v3)
    df_v3.drop_duplicates(subset=['amharic', 'english'], inplace=True)
    after_dedup = len(df_v3)
    
    print(f"\nMerged Total Pairs         : {before_dedup:,}")
    print(f"Deduplicated Total Pairs   : {after_dedup:,}")
    
    # Save v3 dataset
    df_v3.to_csv(V3_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSuccessfully created clean v3 dataset at: {V3_PATH}")

if __name__ == "__main__":
    merge_ocr_dataset()
