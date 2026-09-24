'''
本脚本用于处理原始数据集，将其去重并保存到目标目录。
每个数据集文件的MD5值会被记录在一个JSON文件中，避免重复处理。
'''

import os
import shutil
import hashlib
import json
import logging

# 配置日志格式
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 源数据目录列表 (这些是存放原始数据集的目录)
SourceDatasetsPathLists = [
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/1.AutoSklearn/data",
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/2.Exploring One Million/data",
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/3.PMLB/data",
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/4.HPOBench/data",
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/5.TabRepo/data",
    r"/root/acmis_qgz/PythonProjects/2.研究方向及CASH问题/2.CASH问题研究工作/tools/6.why/data",
]

# 目标目录 (本脚本所在目录，即去重后的数据集存放位置)
TARGET_DIR = os.path.dirname(os.path.abspath(__file__))

# 记录文件路径 (用于存储已处理文件的MD5信息，避免重复计算)
RECORD_FILE = os.path.join(TARGET_DIR, "dataset_checksums.json")


def calculate_md5(file_path, chunk_size=8192):
    """
    计算文件的MD5哈希值。
    使用分块读取方式，避免大文件占用过多内存。
    """
    md5 = hashlib.md5()
    try:
        with open(file_path, 'rb') as f:
            while chunk := f.read(chunk_size):
                md5.update(chunk)
        return md5.hexdigest()
    except Exception as e:
        logger.error(f"无法读取文件计算MD5: {file_path}, 错误: {e}")
        return None


def load_records():
    """
    加载已处理的文件记录 (JSON格式)。
    如果记录文件不存在，则返回空的记录结构。
    结构: {"files": {"filename1.csv": "md5_hash_1", ...}}
    """
    if os.path.exists(RECORD_FILE):
        try:
            with open(RECORD_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"读取记录文件失败，将使用空记录: {e}")
            return {"files": {}}
    return {"files": {}}


def save_records(records):
    """
    保存处理记录到JSON文件。
    """
    try:
        with open(RECORD_FILE, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=4)
        logger.info(f"处理记录已更新至: {RECORD_FILE}")
    except Exception as e:
        logger.error(f"保存记录文件失败: {e}")


def ProcessConstructData():
    """
    主处理函数：
    1. 加载历史记录。
    2. 遍历源目录下的所有CSV文件。
    3. 计算MD5并与记录比对。
    4. 根据比对结果决定是复制、忽略还是报警。
    5. 保存更新后的记录。
    """
    logger.info("正在加载历史处理记录...")
    records = load_records()
    
    # 建立反向索引: md5 -> filename (用于快速查找内容是否重复)
    # 注意：如果存在哈希冲突(极低概率)或者之前的记录有误，这里会覆盖，但在本场景下可忽略
    md5_to_filename = {v: k for k, v in records["files"].items()}
    
    # 统计信息
    stats = {
        "processed": 0,         # 扫描到的文件总数
        "copied": 0,            # 成功复制的新文件数
        "skipped_duplicate": 0, # 因完全重复而跳过的文件数
        "conflict_name": 0,     # 同名但内容不同的异常数
        "conflict_content": 0   # 内容相同但文件名不同的异常数
    }

    logger.info("开始扫描并处理源数据集...")

    for source_dir in SourceDatasetsPathLists:
        if not os.path.exists(source_dir):
            logger.warning(f"源目录不存在，跳过: {source_dir}")
            continue
            
        logger.info(f"正在处理目录: {source_dir}")
        
        # 获取目录下所有文件 (不递归，仅处理当前层级，如需递归可改为os.walk)
        try:
            files = [f for f in os.listdir(source_dir) if f.endswith(".csv")]
        except Exception as e:
            logger.error(f"无法列出目录内容: {source_dir}, 错误: {e}")
            continue

        for file_name in files:
            source_path = os.path.join(source_dir, file_name)
            stats["processed"] += 1
            
            # 计算当前文件的MD5
            current_md5 = calculate_md5(source_path)
            if not current_md5:
                continue
            
            # 获取已存在的记录信息
            existing_md5 = records["files"].get(file_name)
            existing_filename_with_same_content = md5_to_filename.get(current_md5)

            # ---------------------------------------------------------
            # 核心判断逻辑
            # ---------------------------------------------------------

            # 情况 B: 完全重复 (文件名存在 且 MD5一致)
            if existing_md5 and existing_md5 == current_md5:
                # logger.info(f"忽略完全重复文件: {file_name}") # 如果不想刷屏，可以注释掉这行
                stats["skipped_duplicate"] += 1
                continue
            
            # 情况 C: 同名异义 (文件名存在 但 MD5不同) -> 异常，不处理
            if existing_md5 and existing_md5 != current_md5:
                logger.warning(f"【异常-同名异义】发现文件名冲突但内容不同！")
                logger.warning(f"    源文件: {source_path}")
                logger.warning(f"    已存在: {os.path.join(TARGET_DIR, file_name)}")
                logger.warning(f"    建议人工检查。")
                stats["conflict_name"] += 1
                continue
            
            # 情况 D: 同义异名 (MD5已存在 但 文件名不同) -> 也需要复制，但打出特定日志
            if existing_filename_with_same_content and existing_filename_with_same_content != file_name:
                try:
                    target_path = os.path.join(TARGET_DIR, file_name)
                    shutil.copy2(source_path, target_path)
                    
                    records["files"][file_name] = current_md5
                    # 这里不需要更新 md5_to_filename，因为同一个 MD5 现在对应多个文件名，
                    # 只要 records["files"] 记录了它，下次再遇到同样的 file_name 和 MD5 就会命中情况B
                    
                    logger.info(f"成功收录新数据集（存在同义异名）: {file_name}")
                    stats["copied"] += 1
                except Exception as e:
                    logger.error(f"复制文件失败(同义异名) {file_name}: {e}")
                
                stats["conflict_content"] += 1
                continue
            
            # 情况 A: 全新数据 (文件名不存在 且 MD5不存在) -> 复制并记录
            try:
                target_path = os.path.join(TARGET_DIR, file_name)
                # 使用 copy2 保留文件元数据(如时间戳)
                shutil.copy2(source_path, target_path)
                
                # 更新内存中的记录
                records["files"][file_name] = current_md5
                md5_to_filename[current_md5] = file_name
                
                logger.info(f"成功收录新数据集: {file_name}")
                stats["copied"] += 1
            except Exception as e:
                logger.error(f"复制文件失败 {file_name}: {e}")

    # 所有处理完成后，保存记录
    save_records(records)
    
    # 打印最终统计报告
    logger.info("\n" + "="*40)
    logger.info("ProcessConstructData 处理完成统计报告:")
    logger.info(f"扫描文件总数: {stats['processed']}")
    logger.info(f"成功复制新增: {stats['copied']}")
    logger.info(f"忽略完全重复: {stats['skipped_duplicate']}")
    logger.info(f"异常(同名异义): {stats['conflict_name']}  <-- 请重点关注")
    logger.info(f"异常(同义异名): {stats['conflict_content']}  <-- 请重点关注(已复制)")
    logger.info("="*40 + "\n")


if __name__ == "__main__":
    print("\n############### ProcessConstructData, Start... ################")
    ProcessConstructData()
    print("############### ProcessConstructData, End... ################\n")
