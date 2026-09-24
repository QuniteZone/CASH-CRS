"""
Streaming script to add task_type field to hpobench_cash_data.json.
Reads the pretty-printed JSON file line by line, tracking record boundaries.
"""
import json
import os

INPUT = "/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json"
OUTPUT = INPUT + ".tmp"

def infer_task_type(metric: str) -> str:
    if not isinstance(metric, str) or not metric.strip():
        return "unknown"
    m = metric.strip().lower()
    cls_metrics = {
        "accuracy", "balanced_accuracy", "bal_accuracy",
        "f1", "f1_macro", "f1_micro", "f1_weighted",
        "macrof1", "precision", "recall",
        "roc_auc", "auc", "average_precision",
        "log_loss", "matthews_correlation_coefficient", "cohen_kappa",
    }
    reg_metrics = {
        "r2", "r2_score", "mean_absolute_error", "mean_squared_error",
        "root_mean_squared_error", "neg_rmse",
        "mean_squared_log_error", "median_absolute_error",
    }
    if m in cls_metrics:
        return "classification"
    elif m in reg_metrics:
        return "regression"
    else:
        return "unknown"

size = os.path.getsize(INPUT)
print(f"Input: {INPUT} ({size / 1024**3:.2f} GB)")

count = 0
brace_depth = 0
in_record = False
record_lines = []
record_has_comma = False

with open(INPUT, 'r', encoding='utf-8') as fin, \
     open(OUTPUT, 'w', encoding='utf-8') as fout:

    for line in fin:
        stripped = line.rstrip('\n').rstrip('\r')

        # Copy blank lines and array brackets as-is
        if not stripped.strip():
            fout.write(line)
            continue

        if stripped.strip() == '[':
            fout.write(line)
            continue

        if stripped.strip() == ']':
            fout.write(line)
            continue

        # Count braces in this line
        found_open_brace = False
        for ch in stripped:
            if ch == '{':
                if brace_depth == 0:
                    in_record = True
                    record_has_comma = False
                    found_open_brace = True
                brace_depth += 1
            elif ch == '}':
                brace_depth -= 1

        if in_record:
            record_lines.append(line)
            if brace_depth == 0:
                # Record just ended - check for trailing comma
                stripped_line = stripped.strip()
                has_comma = stripped_line.endswith(',')
                record_has_comma = has_comma

                # Now parse the complete record
                rec_text = ''.join(record_lines)
                # Remove trailing comma for JSON parsing
                parse_text = rec_text.strip()
                if parse_text.endswith(','):
                    parse_text = parse_text[:-1]

                try:
                    record = json.loads(parse_text)
                    if 'task_type' not in record and 'metric' in record:
                        record['task_type'] = infer_task_type(record['metric'])
                    # Write updated record
                    new_rec_text = json.dumps(record, indent=4, ensure_ascii=False)
                    # Add trailing comma if original had one
                    if record_has_comma:
                        new_rec_text += ','
                    fout.write(new_rec_text + '\n')
                except json.JSONDecodeError as e:
                    print(f"ERROR at record {count}: {e}")
                    print(f"Text: {parse_text[:200]}")
                    # Fall back to writing original
                    fout.write(rec_text)

                count += 1
                in_record = False
                record_lines = []
                if count % 100000 == 0:
                    print(f"  Processed {count}...", end='\r')
        else:
            # Between records - just copy
            fout.write(line)

print(f"\nTotal records processed: {count}")

# Replace original
os.replace(OUTPUT, INPUT)
print("Done!")
