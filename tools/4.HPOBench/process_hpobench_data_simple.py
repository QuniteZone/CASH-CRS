import ijson
import json
import os
import sys
from decimal import Decimal
from collections import defaultdict

# Configuration
INPUT_FILE = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json"
OUTPUT_FILE = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data_aggregated.json"

# Helper class for JSON serialization
class DecimalEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Decimal):
            return float(obj)
        return super(DecimalEncoder, self).default(obj)

def process_data():
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found: {INPUT_FILE}")
        return

    print(f"Starting to process: {INPUT_FILE}")
    print(f"Output will be saved to: {OUTPUT_FILE}")
    
    # Data structure for aggregation
    # Key: (dataset_id, algorithm, frozen_hyperparameters_json_string)
    # Value: {
    #   'count': int,
    #   'sums': { 'metric_name': float, ... }
    #   'base_record': dict (stores non-numeric fields like dataset_id, algorithm, etc.)
    # }
    aggregated_data = {}
    
    count = 0
    skipped = 0
    
    try:
        with open(INPUT_FILE, 'rb') as f:
            # Use ijson to stream items from the JSON array
            parser = ijson.items(f, 'item')
            
            for item in parser:
                count += 1
                if count % 100000 == 0:
                    print(f"Processed {count} records...", end='\r')
                    sys.stdout.flush()
                
                try:
                    # Extract key components
                    dataset_id = item.get('dataset_id')
                    algorithm = item.get('algorithm')
                    hyperparameters = item.get('hyperparameters', {})
                    
                    if not dataset_id or not algorithm:
                        skipped += 1
                        continue

                    # Create a unique key for the configuration
                    hp_key = json.dumps(hyperparameters, sort_keys=True)
                    unique_key = (dataset_id, algorithm, hp_key)
                    
                    if unique_key not in aggregated_data:
                        aggregated_data[unique_key] = {
                            'count': 0,
                            'sums': defaultdict(float),
                            'base_record': {
                                'dataset_id': dataset_id,
                                'algorithm': algorithm,
                                'hyperparameters': hyperparameters
                            }
                        }
                    
                    entry = aggregated_data[unique_key]
                    entry['count'] += 1
                    
                    # Accumulate Root Metrics
                    for metric in ['cost', 'function_value']:
                        if metric in item and item[metric] is not None:
                            entry['sums'][metric] += float(item[metric])
                            
                    # Accumulate Result Metrics (inside 'result' dict)
                    if 'result' in item and isinstance(item['result'], dict):
                        for k, v in item['result'].items():
                            if v is not None and isinstance(v, (int, float, Decimal)):
                                entry['sums'][k] += float(v)
                                
                except Exception as e:
                    # print(f"\nError processing record #{count}: {e}")
                    skipped += 1
                    continue

        print(f"\nFinished reading. Total records processed: {count}")
        print(f"Total unique configurations found: {len(aggregated_data)}")
        print("Calculating averages and writing to file...")
        
        # Convert aggregated data to final list format
        final_output = []
        
        for key, data in aggregated_data.items():
            n = data['count']
            if n == 0:
                continue
            
            # Create the final record based on the base record
            record = data['base_record'].copy()
            
            # Calculate averages
            record['result'] = {}
            for metric, total_sum in data['sums'].items():
                avg_val = total_sum / n
                
                # If metric is a root metric, put it back at root level
                if metric in ['cost', 'function_value']:
                    record[metric] = avg_val
                else:
                    # Otherwise put it in 'result' dictionary
                    record['result'][metric] = avg_val
            
            # Add a meta field to indicate how many runs were averaged
            record['meta_run_count'] = n
            
            final_output.append(record)
            
        # Write to output file
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, cls=DecimalEncoder, indent=4, ensure_ascii=False)
            
        print(f"Successfully wrote {len(final_output)} aggregated records to {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"\nCritical Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    process_data()
