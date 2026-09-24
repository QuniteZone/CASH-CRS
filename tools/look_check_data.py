import ijson
import json
import random
import os
import sys
from decimal import Decimal

# 文件路径配置
# DATA_PATH = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json"

# DATA_PATH= rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data/PMLB_benchmarks_clean.json"
# DATA_PATH = rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data/PMLB_benchmarks_final.json"
# DATA_PATH = r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data.json"
DATA_PATH = rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data/hpobench_cash_data_aggregated.json"
# DATA_PATH = rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo/data/TabRepo_Records.json"
# DATA_PATH = rf"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why/data/why_benchmark_data.json"

SAMPLE_SIZE = 5  # 随机采样数量
CONSECUTIVE_SIZE = 5 # 连续采样数量

# 随机选择一个起点开始截取连续数据
# 基于之前已知的大概2400万条数据，我们在前2000万条中随机选一个起点
# 如果文件很小，这个逻辑会在运行时通过检查 count 调整，或者根本采不到（这在预期内，因为是针对大文件的）
CONSECUTIVE_START = random.randint(100000, 2000000)

class DecimalEncoder(json.JSONEncoder):
    """
    处理 Decimal 类型的 JSON 编码器。
    将 Decimal 对象转换为 float 以便序列化。
    """
    def default(self, obj):
        if isinstance(obj, Decimal):
            return float(obj)
        return super(DecimalEncoder, self).default(obj)

def look_data():
    """
    查看并采样大文件数据的函数。
    1. 使用蓄水池采样算法进行全局随机采样。
    2. 采集指定区域的连续数据。
    """
    if not os.path.exists(DATA_PATH):
        print(f"错误：找不到文件 {DATA_PATH}")
        return

    print(f"正在打开文件: {DATA_PATH}")
    print(f"计划从第 {CONSECUTIVE_START} 条记录开始，连续截取 {CONSECUTIVE_SIZE} 条数据用于局部查看。")
    print("开始扫描数据，请稍候...")
    
    reservoir = []
    consecutive_samples = []
    count = 0
    
    try:
        # 使用 ijson 流式读取，提高效率
        with open(DATA_PATH, 'rb') as f:
            # ijson.items(f, 'item') 适用于顶层是数组的情况
            parser = ijson.items(f, 'item')
            
            for item in parser:
                count += 1
                
                # 1. 蓄水池采样算法 (全局随机)
                if len(reservoir) < SAMPLE_SIZE:
                    reservoir.append(item)
                else:
                    j = random.randint(0, count - 1)
                    if j < SAMPLE_SIZE:
                        reservoir[j] = item
                
                # 2. 连续采样 (局部连续)
                if count >= CONSECUTIVE_START and len(consecutive_samples) < CONSECUTIVE_SIZE:
                    consecutive_samples.append(item)

                # 进度提示
                if count % 50000 == 0:
                    print(f"已扫描 {count} 条记录...", end='\r')
                    sys.stdout.flush()
                    
        print(f"\n扫描完成，共 {count} 条记录。")
        print("=" * 80)
        
        print(f"【全局随机采样】({len(reservoir)} 条):")
        for i, record in enumerate(reservoir):
            print(f"随机记录 #{i + 1}:")
            print(json.dumps(record, cls=DecimalEncoder, indent=4, ensure_ascii=False))
            print("-" * 30)
            
        print("=" * 80)
        
        if consecutive_samples:
            print(f"【局部连续采样】(从第 {CONSECUTIVE_START} 条开始的 {len(consecutive_samples)} 条):")
            for i, record in enumerate(consecutive_samples):
                print(f"连续记录 #{CONSECUTIVE_START + i}:")
                print(json.dumps(record, cls=DecimalEncoder, indent=4, ensure_ascii=False))
                print("-" * 30)
        else:
            print(f"【局部连续采样】未采集到数据 (文件总记录数 {count} 小于 起点 {CONSECUTIVE_START})")
            
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    look_data()
