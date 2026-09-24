import json

def load_weight_scores(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    weight_map = []
    for item in data['weight_scores']:
        weight_map.append({
            'alpha': item['alpha'],
            'beta': item['beta'],
            'gamma': item['gamma'],
            'AvgRealPerf@5': item['AvgRealPerf@5']
        })
    return weight_map

# 加载各次实验的数据
experiments = [
    ("第一次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260529第一次的结果保存001/phase4_results/weight_scores.json'),
    ("第二次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第二次的结果保存001\604/phase4_results/weight_scores.json'),
    ("第三次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第三次的结果保存001\550/phase4_results/weight_scores.json'),
    ("第四次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第四次的结果保存001\560/phase4_results/weight_scores.json'),
    ("第五次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260601第五次的结果保存460/phase4_results-新/weight_scores.json'),
    ("第六次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260601第六次的结果保存640/phase4_results/weight_scores.json'),
]

# 加载所有实验数据并提取top-10
exp_data = {}
for name, path in experiments:
    try:
        data = load_weight_scores(path)
        # 按AvgRealPerf@5降序排序，然后按权重组合稳定排序
        sorted_data = sorted(data, key=lambda x: (-x['AvgRealPerf@5'], (x['alpha'], x['beta'], x['gamma'])))[:10]
        exp_data[name] = sorted_data
        print(f"\n{name} Top-10 权重组合:")
        for i, item in enumerate(sorted_data, 1):
            print(f"  {i}. ({item['alpha']:.1f}, {item['beta']:.1f}, {item['gamma']:.1f}): {item['AvgRealPerf@5']:.6f}")
    except Exception as e:
        print(f"加载 {name} 失败: {e}")
        exp_data[name] = None

# 生成Markdown表格
print("\n\n===== Markdown表格 =====\n")

# 打印表头
print("| 排名 | " + " | ".join([name for name, _ in experiments]) + " |")
print("|------|" + "|".join(["---" for _ in experiments]) + "|")

# 打印每一行（每个排名位置）
for rank in range(10):
    row = [f"**{rank+1}**"]
    for name, _ in experiments:
        if exp_data[name] and rank < len(exp_data[name]):
            item = exp_data[name][rank]
            row.append(f"({item['alpha']:.1f}, {item['beta']:.1f}, {item['gamma']:.1f})<br>{item['AvgRealPerf@5']:.4f}")
        else:
            row.append("-")
    print("| " + " | ".join(row) + " |")
