"""
Inspect extracted dictionary_clean.csv pairs.
"""
import pandas as pd
import os

csv_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean.csv"

def inspect():
    df = pd.read_csv(csv_path)
    print(f"Total Rows Extracted: {len(df)}")
    print("\n--- First 20 Rows ---")
    for idx, row in df.head(20).iterrows():
        print(f"Row {idx+1} [Page {row['page']}]:")
        print(f"  ENG: {row['english']}")
        print(f"  AMH: {row['amharic']}\n")

if __name__ == "__main__":
    inspect()
