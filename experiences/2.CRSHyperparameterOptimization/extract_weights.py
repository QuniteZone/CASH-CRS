import json

# 定义关键权重组合
key_weights = [
    (0.0, 0.0, 1.0),    # (0,0,1)
    (0.0, 0.05, 0.95),  # (0,0.05,0.95)
    (0.0, 0.1, 0.9),    # (0,0.1,0.9)
    (0.2, 0.2, 0.6),    # (0.2,0.2,0.6)
    (0.4, 0.4, 0.2),    # (0.4,0.4,0.2)
    (0.6, 0.4, 0.0),    # (0.6,0.4,0)
    (0.0, 0.6, 0.4),    # (0,0.6,0.4)
    (0.5, 0.5, 0.0),    # (0.5,0.5,0)
    (1.0, 0.0, 0.0),    # (1,0,0)
]

def load_weight_scores(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    weight_map = {}
    for item in data['weight_scores']:
        key = (item['alpha'], item['beta'], item['gamma'])
        weight_map[key] = item['AvgRealPerf@5']
    return weight_map

def find_similar_weight(weight_map, target):
    for w in weight_map:
        if abs(w[0]-target[0]) < 0.01 and abs(w[1]-target[1]) < 0.01 and abs(w[2]-target[2]) < 0.01:
            return w
    return None

# 加载各次实验的数据（路径有反斜杠）
experiments = [
    ("第一次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260529第一次的结果保存001/phase4_results/weight_scores.json'),
    ("第二次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第二次的结果保存001\604/phase4_results/weight_scores.json'),
    ("第三次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第三次的结果保存001\550/phase4_results/weight_scores.json'),
    ("第四次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260531第四次的结果保存001\560/phase4_results/weight_scores.json'),
    ("第五次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260601第五次的结果保存460/phase4_results-新/weight_scores.json'),
    ("第六次实验", r'/home/qinguozhong/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/experiences/2.CRSHyperparameterOptimization/20260601第六次的结果保存640/phase4_results/weight_scores.json'),
]

# 加载所有实验数据
exp_data = {}
for name, path in experiments:
    try:
        exp_data[name] = load_weight_scores(path)
        print(f"成功加载 {name}")
    except Exception as e:
        print(f"加载 {name} 失败: {e}")
        exp_data[name] = None

# 打印表格
header = "权重组合(α,β,γ)\t" + "\t".join([name for name, _ in experiments])
print("\n" + header)
print("-" * 250)
for w in key_weights:
    row = [f"({w[0]:.1f}, {w[1]:.1f}, {w[2]:.1f})"]
    for name, _ in experiments:
        if exp_data[name]:
            w_found = find_similar_weight(exp_data[name], w)
            s = exp_data[name][w_found] if w_found else "N/A"
            s_str = f"{s:.6f}" if isinstance(s, float) else s
        else:
            s_str = "N/A"
        row.append(s_str)
    print("\t".join(row))

# 打印各次实验的最优权重
print("\n\n各次实验最优权重:")
for name, _ in experiments:
    if exp_data[name]:
        best = max(exp_data[name].items(), key=lambda x: x[1])
        print(f"{name}: 权重 {best[0]}, 分数 {best[1]:.6f}")
