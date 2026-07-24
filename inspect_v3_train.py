"""
Inspect clean preprocessed data/processed/v3/train.csv pairs.
"""
import pandas as pd
import os

train_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\processed\v3\train.csv"

def inspect():
    df = pd.read_csv(train_path)
    print(f"Total Preprocessed Training Pairs: {len(df):,}")
    print("\nSample Preprocessed Pairs:")
    for idx, row in df.head(15).iterrows():
        print(f"Row {idx+1}:")
        print(f"  AMH: {row['amharic']}")
        print(f"  ENG: {row['english']}\n")

if __name__ == "__main__":
    inspect()
