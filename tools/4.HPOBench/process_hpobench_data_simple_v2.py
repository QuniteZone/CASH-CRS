import ijson
import json
import os
import sys
from decimal import Decimal
from collections import defaultdict

# Configuration
_BASE = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(_BASE, "data", "hpobench_cash_data.json")
OUTPUT_FILE = os.path.join(_BASE, "data", "hpobench_cash_data_aggregated.json")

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
    # Key: (dataset_id, algorithm, configuration_json_string)
    # Value: {
    #   'count': int,
    #   'total_score': float,
    #   'base_record': dict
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
                    # Extract key components using CORRECT keys
                    dataset_id = item.get('dataset_id')
                    algorithm = item.get('algorithm')
                    configuration = item.get('configuration', {})
                    metric = item.get('metric')
                    score = item.get('performance_score')
                    
                    if not dataset_id or not algorithm:
                        skipped += 1
                        continue
                        
                    if score is None:
                        skipped += 1
                        continue

                    # Create a unique key for the configuration
                    config_key = json.dumps(configuration, sort_keys=True, cls=DecimalEncoder)
                    unique_key = (dataset_id, algorithm, config_key)
                    
                    if unique_key not in aggregated_data:
                        aggregated_data[unique_key] = {
                            'count': 0,
                            'total_score': 0.0,
                            'base_record': {
                                'dataset_id': dataset_id,
                                'algorithm': algorithm,
                                'configuration': configuration,
                                'metric': metric,
                                'task_type': item.get('task_type')
                            }
                        }
                    
                    entry = aggregated_data[unique_key]
                    entry['count'] += 1
                    entry['total_score'] += float(score)
                                
                except Exception as e:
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
            
            # Calculate average score
            avg_score = data['total_score'] / n
            record['performance_score'] = avg_score
            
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
