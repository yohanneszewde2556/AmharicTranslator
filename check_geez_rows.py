"""
Check Unicode Ge'ez vs legacy font rows in dictionary_clean.csv.
"""
import pandas as pd
import re

csv_path = r"c:\Users\User\Documents\yohannes\amharic-translator\data\raw\dictionary_clean.csv"

def check_clean_rows():
    df = pd.read_csv(csv_path)
    print(f"Total Rows Extracted: {len(df)}")
    
    geez_pattern = re.compile(r'[\u1200-\u137F]')
    
    valid_geez_rows = []
    legacy_rows = []
    
    for idx, row in df.iterrows():
        amh = str(row['amharic'])
        if geez_pattern.search(amh):
            valid_geez_rows.append(row)
        else:
            legacy_rows.append(row)
            
    print(f"Rows with True Unicode Ge'ez Amharic text: {len(valid_geez_rows)}")
    print(f"Rows with Legacy Font strings            : {len(legacy_rows)}")
    
    if valid_geez_rows:
        print("\nSample Valid Unicode Ge'ez Rows:")
        df_valid = pd.DataFrame(valid_geez_rows)
        print(df_valid.head(10)[['english', 'amharic']])

if __name__ == "__main__":
    check_clean_rows()
