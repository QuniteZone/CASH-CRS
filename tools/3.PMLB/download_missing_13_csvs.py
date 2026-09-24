import os
import openml
import pandas as pd

OUTPUT_DIR = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data"
CACHE_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "openml_cache")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)
openml.config.set_root_cache_directory(CACHE_DIR)

# The 13 missing dataset IDs from the error log
missing_ids = [
    182,    # satimage
    40997,  # jungle_chess_2pcs_endgame_panther_lion
    40475,  # thyroid-allhyper
    43483,  # Pima-Indians-Diabetes-Dataset
    1110,   # KDDCup99_full
    1502,   # skin-segmentation
    40476,  # thyroid-allhypo
    1120,   # MagicTelescope
    1498,   # sa-heart
    1414,   # Kaggle_bike_sharing_demand_challange
    9,      # autos
    43701,  # Contraceptive-Method-Choice
    181     # yeast
]

def main():
    print(f"Starting to download {len(missing_ids)} missing datasets...")
    
    for did in missing_ids:
        try:
            # Get basic dataset info to construct the filename
            dataset = openml.datasets.get_dataset(did, download_data=False)
            official_name = dataset.name
            output_path = os.path.join(OUTPUT_DIR, f"{official_name}_{did}.csv")
            
            if os.path.exists(output_path):
                print(f"[{did}] {official_name} already exists at {output_path}. Skipping.")
                continue
                
            print(f"[{did}] Downloading {official_name}...")
            # Download the actual data
            dataset = openml.datasets.get_dataset(did, download_data=True)
            X, y, _, _ = dataset.get_data(target=dataset.default_target_attribute, dataset_format='dataframe')
            
            df = X.copy()
            if y is not None:
                target_name = dataset.default_target_attribute
                # Prevent column name collision
                if target_name in df.columns:
                    target_name = f"{target_name}_target"
                df[target_name] = y
            
            # Save to CSV
            df.to_csv(output_path, index=False)
            print(f"  -> Successfully saved to {output_path}")
            
        except Exception as e:
            print(f"  -> Error downloading/saving ID {did}: {e}")

    print("\nDownload script finished.")

if __name__ == "__main__":
    main()