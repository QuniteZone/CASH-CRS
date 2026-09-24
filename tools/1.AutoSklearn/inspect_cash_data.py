import pandas as pd
import json

INPUT_PATH = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\AutoSklearnFull.csv"

def inspect():
    print("Loading data...")
    try:
        df = pd.read_csv(INPUT_PATH, low_memory=False)
    except FileNotFoundError:
        print("File not found.")
        return

    print("All Columns:", df.columns.tolist())
    
    # Filter for no_preprocessing
    no_preproc = df[df['feature_preprocessor:__choice__'] == 'no_preprocessing']
    print(f"\nFound {len(no_preproc)} records with 'no_preprocessing'.")
    
    if not no_preproc.empty:
        # Check for potential score columns
        potential_score_cols = [c for c in df.columns if 'score' in c.lower() or 'accuracy' in c.lower() or 'result' in c.lower() or 'loss' in c.lower() or 'metric' in c.lower()]
        print("\nPotential Score Columns:", potential_score_cols)
        
        # Show values in these columns for the first few records
        print("\nValues in potential score columns (head):")
        print(no_preproc[potential_score_cols].head().to_string())
        
        # Check non-null counts in potential score columns
        print("\nNon-null counts in potential score columns:")
        print(no_preproc[potential_score_cols].count())

if __name__ == "__main__":
    inspect()