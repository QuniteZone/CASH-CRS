import pandas as pd
import numpy as np

INPUT_PATH = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\1.AutoSklearn_CASH_Experience_Library_Full.csv"

def analyze_missing_scores():
    print("Loading full library...")
    try:
        df = pd.read_csv(INPUT_PATH, low_memory=False)
    except FileNotFoundError:
        print("File not found.")
        return

    # Filter for no_preprocessing
    no_preproc = df[df['feature_preprocessor:__choice__'] == 'no_preprocessing'].copy()
    print(f"Total no_preprocessing records: {len(no_preproc)}")
    
    # Define columns we are currently checking
    score_cols = ['accuracy', 'balanced_accuracy', 'log_loss', 'result']
    
    # Create a mask for rows where ALL score columns are null
    # Note: Using astype(float) because some might be object type if mixed
    missing_mask = pd.Series(True, index=no_preproc.index)
    for col in score_cols:
        if col in no_preproc.columns:
            # Check if column is numeric
            is_numeric = pd.to_numeric(no_preproc[col], errors='coerce').notna()
            missing_mask = missing_mask & (~is_numeric)
    
    missing_rows = no_preproc[missing_mask]
    print(f"Records with missing scores: {len(missing_rows)}")
    
    if not missing_rows.empty:
        print("\n--- Analysis of Missing Score Records ---")
        
        # 1. Check 'metric' column distribution
        if 'metric' in missing_rows.columns:
            print("\nDistribution of 'metric' column in missing rows:")
            print(missing_rows['metric'].value_counts())
            
        # 2. Check for other potential score columns
        # Look for columns with numeric values that are not configuration parameters
        print("\nScanning for other potential numeric columns in missing rows...")
        potential_cols = []
        for col in missing_rows.columns:
            # Skip known config/id columns
            if col.startswith("classifier:") or col.startswith("preprocessor:") or col in score_cols or col in ['algorithm', 'instance_id', 'metric', 'task_type', 'data_type']:
                continue
                
            # Check if it has non-null values
            non_null_count = missing_rows[col].count()
            if non_null_count > 0:
                # Check if it looks numeric
                sample_val = missing_rows[col].dropna().iloc[0]
                if isinstance(sample_val, (int, float, np.number)):
                     potential_cols.append((col, non_null_count))
                elif isinstance(sample_val, str) and sample_val.replace('.','',1).isdigit():
                     potential_cols.append((col, non_null_count))

        if potential_cols:
            print("Found potential numeric columns (name, count):")
            for name, count in potential_cols:
                print(f"  - {name}: {count}")
        else:
            print("No other obvious numeric columns found.")

        # 3. Inspect a few raw records to see if we missed anything obvious
        print("\nSample missing record (non-null columns only):")
        sample_row = missing_rows.iloc[0]
        for col, val in sample_row.items():
            if pd.notna(val):
                print(f"  {col}: {val}")
                
        # 4. Check if 'status' or error columns exist in ARFF source (which might not be in CSV if not extracted)
        # We can infer this by looking at what columns ARE present.
        
    else:
        print("Great! No missing scores found with current logic.")

if __name__ == "__main__":
    analyze_missing_scores()