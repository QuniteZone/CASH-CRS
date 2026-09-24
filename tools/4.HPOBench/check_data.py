
import json
import os
import sys

# Define the path to the data file
file_path = r"d:\QuniteZoneData\研究生资料\2.研究方向及CASH问题\2.CASH问题研究工作\tools\4.HPOBench\data\hpobench_cash_data.json"

def print_separator(title):
    print("\n" + "="*50)
    print(f" {title} ")
    print("="*50)

def main():
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return

    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(f"File found: {file_path}")
    print(f"Size: {file_size_mb:.2f} MB")
    
    # Try to load the JSON file
    # Note: For truly massive files (>2GB), we should use ijson, but json.load is usually fine for <1GB
    try:
        print("Loading JSON data... (this might take a moment if the file is large)")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print("Data loaded successfully.")
        
        if isinstance(data, list):
            print_separator("General Statistics")
            total_records = len(data)
            print(f"Total Records: {total_records}")
            
            # Extract unique values for summary
            try:
                unique_models = set(item.get('model', 'Unknown') for item in data)
                unique_tasks = set(item.get('task_id', 'Unknown') for item in data)
                print(f"Unique Models ({len(unique_models)}): {sorted(list(unique_models))}")
                print(f"Unique Tasks ({len(unique_tasks)}): {len(unique_tasks)} tasks found")
            except Exception as e:
                print(f"Could not extract summary stats: {e}")

            print_separator("Data Sample (First 2 Records)")
            # Print the first 2 records formatted nicely
            for i, record in enumerate(data[:2]):
                print(f"\n--- Record {i+1} ---")
                print(json.dumps(record, indent=4, ensure_ascii=False))
                
            print_separator("Data Structure Analysis")
            # Analyze keys present in the first record
            if total_records > 0:
                keys = list(data[0].keys())
                print(f"Keys available in records: {keys}")
                
        elif isinstance(data, dict):
            print_separator("Dictionary Structure")
            print(f"Root keys: {list(data.keys())}")
            for k, v in data.items():
                if isinstance(v, list):
                    print(f"Key '{k}' is a list of length {len(v)}")
                    if len(v) > 0:
                        print(f"Sample item from '{k}':")
                        print(json.dumps(v[0], indent=4, ensure_ascii=False))
                else:
                    print(f"Key '{k}' is type {type(v).__name__}")

    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
    except MemoryError:
        print("Error: File is too large to load into memory with standard json library.")
        print("Consider using 'ijson' for streaming or processing in chunks.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()
