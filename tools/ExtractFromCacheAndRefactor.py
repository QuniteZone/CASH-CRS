import os
import shutil
import json
import logging
import pandas as pd
import xml.etree.ElementTree as ET
import glob

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 项目根目录 (根据脚本位置动态获取)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = SCRIPT_DIR  # 脚本在 tools 目录下，即根目录

# 定义各个工具包的配置
TOOL_CONFIGS = {
    "1.AutoSklearn": {
        "cache_dir": "1.AutoSklearn/openml_cache",
        "data_dir": "1.AutoSklearn/data",
        "metadata_files": ["1.AutoSklearn/data/AutoSklearnNoFeatureProcessing.json"]
    },
    "2.Exploring One Million": {
        "cache_dir": "2.Exploring One Million/openml_cache",
        "data_dir": "2.Exploring One Million/data",
        "metadata_files": ["2.Exploring One Million/data/ExploringOneMillionNoFeatureProcessing.json"]
    },
    # 3.PMLB 暂时跳过，用户指示
    "4.HPOBench": {
        "cache_dir": "4.HPOBench/openml_cache",
        "data_dir": "4.HPOBench/data",
        # 修复: 修改为用户指定的 aggregated.json
        "metadata_files": ["4.HPOBench/data/hpobench_cash_data_aggregated.json"]
    },
    "5.TabRepo": {
        "cache_dir": "5.TabRepo/openml_cache",
        "data_dir": "5.TabRepo/data",
        "metadata_files": ["5.TabRepo/data/TabRepo_Records.json"]
    },
    "6.why": {
        "cache_dir": "6.why/openml_cache",
        "data_dir": "6.why/data",
        "metadata_files": ["6.why/data/why_benchmark_data.json"]
    }
}


def parse_openml_description(xml_path):
    """
    解析 OpenML 的 description.xml 文件，获取数据集名称和ID，并获取目标列名（如果有）。
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ns = {'oml': 'http://openml.org/openml'}
        
        name = root.find('oml:name', ns).text
        did = root.find('oml:id', ns).text
        
        # 尝试获取目标列名 (可选)
        target_node = root.find('oml:default_target_attribute', ns)
        target_col = target_node.text if target_node is not None else "class"
        
        return name, did, target_col
    except Exception as e:
        logger.error(f"解析 XML 失败 {xml_path}: {e}")
        return None, None, None


def load_dataset_from_cache(dataset_dir, target_col="class"):
    """
    从缓存目录加载数据集。
    修复: 处理 Pickle 缓存返回 Tuple (X, y, ...) 的情况。
    """
    # 优先尝试 Parquet (通常是 DataFrame)
    pq_files = glob.glob(os.path.join(dataset_dir, "*.pq"))
    if pq_files:
        try:
            return pd.read_parquet(pq_files[0])
        except Exception as e:
            logger.warning(f"读取 Parquet 失败 {pq_files[0]}: {e}")

    # 尝试 Pickle
    pkl_files = glob.glob(os.path.join(dataset_dir, "*.pkl*"))
    if pkl_files:
        try:
            data = pd.read_pickle(pkl_files[0])
            
            # 修复：处理 Tuple 类型的数据
            if isinstance(data, tuple):
                # 通常是 (X, y, categorical_indicator, attribute_names)
                X = data[0]
                y = data[1]
                
                # 如果 X 不是 DataFrame (例如 scipy sparse matrix 或 numpy array)
                if not isinstance(X, pd.DataFrame):
                    # 尝试转换
                    if hasattr(X, "toarray"): # sparse
                        X = pd.DataFrame(X.toarray())
                    else:
                        X = pd.DataFrame(X)
                        
                # 确保 y 是 Series 并且有名字
                if not isinstance(y, pd.Series):
                    y = pd.Series(y, name=target_col)
                elif y.name is None:
                    y.name = target_col
                    
                # 合并 X 和 y
                # 如果 X 和 y 的索引不一致，重置索引
                X.reset_index(drop=True, inplace=True)
                y.reset_index(drop=True, inplace=True)
                
                df = pd.concat([X, y], axis=1)
                return df
                
            elif isinstance(data, pd.DataFrame):
                return data
            else:
                logger.warning(f"Pickle 包含未知类型数据: {type(data)}")
                return None
                
        except Exception as e:
            logger.warning(f"读取 Pickle 失败 {pkl_files[0]}: {e}")
            
    # 尝试 CSV
    csv_files = glob.glob(os.path.join(dataset_dir, "*.csv"))
    if csv_files:
         try:
            return pd.read_csv(csv_files[0])
         except Exception as e:
            logger.warning(f"读取 CSV 失败 {csv_files[0]}: {e}")

    return None


def update_json_metadata(json_path, name_id_map):
    """
    更新 JSON 文件中的 dataset_id 字段。
    name_id_map: {OldName: NewName_ID}
    """
    if not os.path.exists(json_path):
        logger.warning(f"JSON 文件不存在，跳过更新: {json_path}")
        return

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        updated_count = 0
        
        # 很多 JSON 是一个 List
        if isinstance(data, list):
            for entry in data:
                old_id = entry.get('dataset_id')
                # 精确匹配
                if old_id and old_id in name_id_map:
                    entry['dataset_id'] = name_id_map[old_id]
                    updated_count += 1
                # 大小写不敏感匹配
                elif old_id:
                     for k, v in name_id_map.items():
                         if k.lower() == str(old_id).lower():
                             entry['dataset_id'] = v
                             updated_count += 1
                             break
                             
        # 有些 JSON 可能是一个 Dict，key是数据集名称 (例如 hpobench_cash_data_aggregated.json 可能的结构)
        elif isinstance(data, dict):
            new_dict = {}
            for old_key, val in data.items():
                new_key = old_key
                # 查找映射
                for k, v in name_id_map.items():
                    if k.lower() == str(old_key).lower():
                        new_key = v
                        updated_count += 1
                        break
                # 如果内部字典也有 dataset_id，顺便更新
                if isinstance(val, dict) and 'dataset_id' in val:
                    val['dataset_id'] = new_key
                new_dict[new_key] = val
            data = new_dict
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            
        logger.info(f"成功更新 JSON: {json_path} (更新了 {updated_count} 条记录)")
        
    except Exception as e:
        logger.error(f"更新 JSON 失败 {json_path}: {e}")


def process_tool(tool_name, config):
    logger.info(f"\n========== 开始处理工具包: {tool_name} ==========")
    
    base_cache_path = os.path.join(PROJECT_ROOT, config["cache_dir"], "org", "openml", "www", "datasets")
    target_data_path = os.path.join(PROJECT_ROOT, config["data_dir"])
    
    if not os.path.exists(base_cache_path):
        logger.warning(f"缓存目录不存在，跳过: {base_cache_path}")
        return

    os.makedirs(target_data_path, exist_ok=True)
    
    name_to_new_id_map = {}
    
    dataset_dirs = [d for d in os.listdir(base_cache_path) if d.isdigit() and os.path.isdir(os.path.join(base_cache_path, d))]
    logger.info(f"发现 {len(dataset_dirs)} 个缓存数据集，开始提取...")
    
    success_count = 0
    fail_count = 0
    
    for did in dataset_dirs:
        current_dir = os.path.join(base_cache_path, did)
        xml_path = os.path.join(current_dir, "description.xml")
        
        if not os.path.exists(xml_path):
            continue
            
        name, _, target_col = parse_openml_description(xml_path)
        if not name:
            continue
            
        new_filename = f"{name}_{did}"
        new_filename_csv = f"{new_filename}.csv"
        name_to_new_id_map[name] = new_filename 
        
        target_csv_path = os.path.join(target_data_path, new_filename_csv)
        
        # 提取并转换数据
        df = load_dataset_from_cache(current_dir, target_col=target_col)
        if df is not None:
            try:
                df.to_csv(target_csv_path, index=False)
                success_count += 1
            except Exception as e:
                logger.error(f"保存 CSV 失败 {new_filename}: {e}")
                fail_count += 1
        else:
            logger.warning(f"无法从缓存中加载数据: {name} (ID: {did})")
            fail_count += 1

    logger.info(f"数据提取完成，成功: {success_count}, 失败/跳过: {fail_count}")
    
    logger.info("开始更新关联的 JSON 元数据...")
    for json_rel_path in config["metadata_files"]:
        json_full_path = os.path.join(PROJECT_ROOT, json_rel_path)
        update_json_metadata(json_full_path, name_to_new_id_map)

    logger.info(f"工具包 {tool_name} 处理完毕。")


def main():
    print("\n################# ExtractFromCacheAndRefactor, Start... #################")
    
    for tool_name, config in TOOL_CONFIGS.items():
        process_tool(tool_name, config)
        
    print("\n################# ExtractFromCacheAndRefactor, End... #################\n")


if __name__ == "__main__":
    main()
