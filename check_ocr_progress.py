"""
Check dictionary_clean_ocr.csv extraction progress.
"""
import pandas as pd
import os

csv_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean_ocr.csv"

def check():
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Current OCR Extracted Rows: {len(df):,}")
        print("\nLatest Extracted Sample Pairs:")
        print(df.tail(10)[['english', 'amharic']])
    else:
        print("OCR processing is currently rendering pages and running Tesseract engine...")

if __name__ == "__main__":
    check()
