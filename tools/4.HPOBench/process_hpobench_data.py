import ijson
import json
import os
import math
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
    #   'seeds': [],
    #   'metrics': {
    #       'metric_name': {'sum': float, 'sum_sq': float}
    #   }
    # }
    aggregated_data = defaultdict(lambda: {
        'count': 0,
        'seeds': [],
        'metrics': defaultdict(lambda: {'sum': 0.0, 'sum_sq': 0.0})
    })
    
    # Metrics to track
    # Note: 'result' contains dictionary of metrics like accuracy, f1, etc.
    # We also track 'cost' and 'function_value' from the root level.
    ROOT_METRICS = ['cost', 'function_value']
    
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
                    # Sort keys to ensure consistent string representation
                    hp_key = json.dumps(hyperparameters, sort_keys=True)
                    unique_key = (dataset_id, algorithm, hp_key)
                    
                    entry = aggregated_data[unique_key]
                    entry['count'] += 1
                    
                    # Track seed if available
                    seed = None
                    if 'info' in item and 'seed' in item['info']:
                        seed = item['info']['seed']
                    if seed is not None:
                        entry['seeds'].append(seed)
                        
                    # Aggregate Root Metrics
                    for metric in ROOT_METRICS:
                        if metric in item and item[metric] is not None:
                            val = float(item[metric])
                            entry['metrics'][metric]['sum'] += val
                            entry['metrics'][metric]['sum_sq'] += val * val
                            
                    # Aggregate Result Metrics (inside 'result' dict)
                    if 'result' in item and isinstance(item['result'], dict):
                        for k, v in item['result'].items():
                            if v is not None and isinstance(v, (int, float, Decimal)):
                                val = float(v)
                                entry['metrics'][k]['sum'] += val
                                entry['metrics'][k]['sum_sq'] += val * val
                                
                except Exception as e:
                    print(f"\nError processing record #{count}: {e}")
                    skipped += 1
                    continue

        print(f"\nFinished reading. Total records processed: {count}")
        print(f"Total unique configurations found: {len(aggregated_data)}")
        print("Calculating statistics and writing to file...")
        
        # Convert aggregated data to final list format
        final_output = []
        
        for (dataset_id, algorithm, hp_key), data in aggregated_data.items():
            n = data['count']
            if n == 0:
                continue
                
            record = {
                'dataset_id': dataset_id,
                'algorithm': algorithm,
                'hyperparameters': json.loads(hp_key),
                'meta': {
                    'run_count': n,
                    'seeds': data['seeds']
                },
                'metrics': {}
            }
            
            # Calculate Mean and StdDev for each metric
            for metric_name, stats in data['metrics'].items():
                mean_val = stats['sum'] / n
                
                # Calculate Sample Standard Deviation
                # Var = (SumSq - (Sum^2)/n) / (n-1)
                # If n=1, std_dev is 0 (or undefined, but we set to 0 for single run)
                std_dev = 0.0
                if n > 1:
                    variance_numerator = stats['sum_sq'] - (stats['sum'] * stats['sum']) / n
                    # Ensure non-negative due to float precision
                    if variance_numerator < 0:
                        variance_numerator = 0
                    variance = variance_numerator / (n - 1)
                    std_dev = math.sqrt(variance)
                
                record['metrics'][f'mean_{metric_name}'] = mean_val
                record['metrics'][f'std_{metric_name}'] = std_dev
            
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
