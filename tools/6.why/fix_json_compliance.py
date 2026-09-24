import os
import json
import math

def clean_json_data(input_path, output_path):
    print(f"Reading {input_path}...")
    try:
        # Read the file content as a string first to handle non-compliant JSON values
        with open(input_path, 'r') as f:
            content = f.read()
        
        # Replace non-compliant values
        # Python's json module produces Infinity, -Infinity, NaN which are valid in Python but not in standard JSON
        # Standard JSON only supports finite numbers.
        # We will replace them with null or a specific string/number. 
        # Usually for performance scores, -Infinity might mean failure.
        # Let's replace -Infinity with a very small number or null.
        # Given this is for a CASH knowledge base, maybe null is safer, or -1e9.
        # Let's use null for safety and standard compliance.
        
        # However, a simple string replace is risky if these words appear in text.
        # But "performance_score": -Infinity is quite specific.
        
        # Let's try to load it using a custom decoder that handles these, then dump it back with allow_nan=False (which will raise error) or handle them.
        # Actually, standard json.load in Python *does* support Infinity/-Infinity/NaN by default!
        # The error "lexical error: malformed number" suggests the tool 'look_check_data.py' uses a strict parser (like ijson in the traceback) 
        # or the file has something like "-Infinity" (with quotes? no, traceback shows without quotes).
        
        # The traceback shows: "performance_score": -Infinity
        # ijson (used in look_check_data.py) is strict and doesn't like -Infinity.
        
        data = json.loads(content)
        
        # Recursively clean data
        def clean_item(item):
            if isinstance(item, float):
                if math.isinf(item) or math.isnan(item):
                    return None # Replace with null
                return item
            elif isinstance(item, dict):
                return {k: clean_item(v) for k, v in item.items()}
            elif isinstance(item, list):
                return [clean_item(i) for i in item]
            return item
            
        cleaned_data = clean_item(data)
        
        print(f"Saving cleaned data to {output_path}...")
        with open(output_path, 'w') as f:
            # ensure_ascii=False for better readability if any non-ascii
            # allow_nan=False will force error if we missed any, guaranteeing standard JSON
            json.dump(cleaned_data, f, indent=4, allow_nan=False)
            
        print("Done. JSON is now standard compliant.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    input_file = os.path.join(os.path.expanduser("~"), r"acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why/data/why_benchmark_data.json")
    # Overwrite the same file
    clean_json_data(input_file, input_file)
