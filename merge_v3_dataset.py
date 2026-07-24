"""
Merge dictionary_clean.csv into final_dataset_v2.csv to produce final_dataset_v3.csv.
"""

import pandas as pd
import os
import re

V2_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v2.csv"
DICT_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean.csv"
V3_PATH = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\final_dataset_v3.csv"

def merge_datasets():
    print("=" * 60)
    print("Merging Leslau Dictionary Data into v3 Dataset")
    print("=" * 60)
    
    # Load v2 dataset
    df_v2 = pd.read_csv(V2_PATH)
    print(f"v2 Dataset Pairs  : {len(df_v2):,}")
    
    # Load dictionary dataset
    df_dict = pd.read_csv(DICT_PATH)
    print(f"Dictionary Pairs  : {len(df_dict):,}")
    
    # Select columns
    df_dict_clean = df_dict[['amharic', 'english']].dropna()
    
    # Filter dictionary rows that contain valid English text and length > 3
    df_dict_clean = df_dict_clean[df_dict_clean['english'].str.len() > 3]
    df_dict_clean = df_dict_clean[df_dict_clean['amharic'].str.len() > 2]
    
    # Concatenate datasets
    df_v3 = pd.concat([df_v2, df_dict_clean], ignore_index=True)
    
    # Deduplicate based on English and Amharic text
    before_dedup = len(df_v3)
    df_v3.drop_duplicates(subset=['amharic', 'english'], inplace=True)
    after_dedup = len(df_v3)
    
    print(f"Merged Total Pairs: {before_dedup:,}")
    print(f"Deduplicated Total: {after_dedup:,}")
    
    # Save v3 dataset
    df_v3.to_csv(V3_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSuccessfully created v3 dataset at: {V3_PATH}")

if __name__ == "__main__":
    merge_datasets()
