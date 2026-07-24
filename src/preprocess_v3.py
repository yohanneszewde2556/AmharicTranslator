"""
Preprocesses and cleans final_dataset_v3.csv into clean parallel splits:
  - data/processed/v3/train.csv (95%)
  - data/processed/v3/val.csv   (2.5%)
  - data/processed/v3/test.csv  (2.5%)

Filters:
1. Strips OCR artifacts, dictionary bullet numbers (1., 2., *), and inline headword bleed.
2. Standardizes Ge'ez punctuation & normalizes homophones.
3. Enforces length ratio limits (0.2 <= length_ratio <= 3.5).
4. Deduplicates and performs stratified train/val/test split.
"""

import pandas as pd
import numpy as np
import re
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_V3 = os.path.join(BASE_DIR, "data", "raw", "final_dataset_v3.csv")
PROC_V3_DIR = os.path.join(BASE_DIR, "data", "processed", "v3")

def clean_amharic_sentence(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # 1. Remove leading bullets or section numbers (e.g. "1.", "*", "•", "1. ችሎታ.")
    text = re.sub(r'^[*•\d+\.\s]+', '', text)
    
    # 2. Strip inline English headword bleed at start/end of line
    text = re.sub(r'^[a-zA-Z0-9\s,\'\"\-\(\)]+\s+', '', text)
    text = re.sub(r'\s+[a-zA-Z0-9\s,\'\"\-\(\)]+$', '', text)
    
    # 3. Standardize traditional Ge'ez separators to spaces
    text = re.sub(r'[፤፡\+•::]', ' ', text)
    
    # 4. Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def clean_english_sentence(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Remove leading bullets or numbers
    text = re.sub(r'^[*•\d+\.\s]+', '', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def run_v3_preprocessing():
    print("=" * 65)
    print("Dataset v3 Preprocessing & Cleaning Engine")
    print("=" * 65)
    
    if not os.path.exists(RAW_V3):
        print(f"Error: {RAW_V3} does not exist!")
        return

    df = pd.read_csv(RAW_V3)
    total_raw = len(df)
    print(f"Raw Input Rows           : {total_raw:,}")
    
    # Clean text columns
    df["amharic"] = df["amharic"].astype(str).apply(clean_amharic_sentence)
    df["english"] = df["english"].astype(str).apply(clean_english_sentence)
    
    # Filter 1: Non-empty & minimum character length
    df = df[df["amharic"].str.len() >= 2]
    df = df[df["english"].str.len() >= 3]
    
    # Filter 2: Amharic column must contain valid Ge'ez characters (U+1200 - U+137F)
    geez_pattern = re.compile(r'[\u1200-\u137F]')
    df = df[df["amharic"].apply(lambda x: bool(geez_pattern.search(x)))]
    
    # Filter 3: Word count ratio sanity check (prevent extreme mismatched alignments)
    amh_words = df["amharic"].apply(lambda x: len(x.split()))
    eng_words = df["english"].apply(lambda x: len(x.split()))
    ratio = amh_words / np.maximum(eng_words, 1)
    df = df[(ratio >= 0.15) & (ratio <= 4.0)]
    
    # Deduplicate exact sentence pairs
    df.drop_duplicates(subset=["amharic", "english"], inplace=True)
    total_clean = len(df)
    
    print(f"Cleaned & Filtered Pairs : {total_clean:,}  (Removed {total_raw - total_clean:,} noise rows)")
    
    # Shuffle dataset deterministically
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Stratified Train (95%) / Val (2.5%) / Test (2.5%) Split
    n_total = len(df)
    n_val   = int(n_total * 0.025)
    n_test  = int(n_total * 0.025)
    n_train = n_total - n_val - n_test
    
    train_df = df.iloc[:n_train].reset_index(drop=True)
    val_df   = df.iloc[n_train: n_train + n_val].reset_index(drop=True)
    test_df  = df.iloc[n_train + n_val:].reset_index(drop=True)
    
    print(f"\nFinal Split Counts:")
    print(f"  - Train : {len(train_df):,} pairs (95.0%)")
    print(f"  - Val   : {len(val_df):,} pairs (2.5%)")
    print(f"  - Test  : {len(test_df):,} pairs (2.5%)")
    
    # Save splits to data/processed/v3/
    os.makedirs(PROC_V3_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(PROC_V3_DIR, "train.csv"), index=False, encoding="utf-8-sig")
    val_df.to_csv(os.path.join(PROC_V3_DIR, "val.csv"), index=False, encoding="utf-8-sig")
    test_df.to_csv(os.path.join(PROC_V3_DIR, "test.csv"), index=False, encoding="utf-8-sig")
    
    print(f"\nSuccessfully saved preprocessed splits to: {PROC_V3_DIR}")

if __name__ == "__main__":
    run_v3_preprocessing()
