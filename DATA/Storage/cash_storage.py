import sqlite3
import json
import os
import faiss
import numpy as np
import pandas as pd
from datetime import datetime
import sys

# 获取当前 cash_storage.py 所在的目录 (DATA/Storage)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取 DATA 目录
data_dir = os.path.dirname(current_dir)
# 获取项目根目录 (2.CASH问题研究工作)
project_root = os.path.dirname(data_dir)

# 将项目根目录添加到系统路径，以便导入 Config.settings
if project_root not in sys.path:
    sys.path.append(project_root)

from Config import settings

class KnowledgeBaseStorage:
    def __init__(self, db_path=None, buffer_size=10000):
        """
        初始化 SQLite 存储用于键值访问。
        添加批处理能力以提高写入性能。
        """
        if db_path is None:
            db_path = settings.SQLITE_DB_PATH
            
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # 开启 WAL 模式 (Write-Ahead Logging) 以极大地提升写入性能
        self.conn.execute('PRAGMA journal_mode=WAL')
        # 调整同步模式，在断电风险与性能间取平衡
        self.conn.execute('PRAGMA synchronous=NORMAL')
        # 增加内存缓存大小 (约 64MB)
        self.conn.execute('PRAGMA cache_size=-64000')
        
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS kv_store (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        ''')
        self.conn.commit()
        
        # 批处理缓冲
        self.buffer_size = buffer_size
        self.write_buffer = []
    
    def put(self, key: str, value: dict):
        """按键存储 JSON 对象（使用内存缓冲批量写入）。"""
        value_json = json.dumps(value)
        self.write_buffer.append((key, value_json))
        
        # 当缓冲区达到阈值时，执行批量写入
        if len(self.write_buffer) >= self.buffer_size:
            self.flush()
            
    def flush(self):
        """将内存中的缓冲区数据批量提交到 SQLite"""
        if not self.write_buffer:
            return
            
        # 开启事务进行批量插入，这是提升 SQLite 写入速度的核心
        self.cursor.executemany('''
            INSERT OR IGNORE INTO kv_store (key, value) VALUES (?, ?)
        ''', self.write_buffer)
        self.conn.commit()
        self.write_buffer.clear()
        
    def get(self, key: str):
        """按键检索 JSON 对象。"""
        self.cursor.execute('SELECT value FROM kv_store WHERE key = ?', (key,))
        row = self.cursor.fetchone()
        if row is None:
            return None
        return json.loads(row[0])
    
    def close(self):
        # 关闭前确保缓冲池被清空
        self.flush()
        self.conn.close()

class VectorIndex:
    def __init__(self, dimension=64, index_path=settings.FAISS_INDEX_PATH):
        """
        初始化 FAISS 向量索引用于相似度搜索。
        """
        self.dimension = dimension
        self.index_path = index_path
        self.id_map_path = index_path + ".ids"
        
        # 初始化或加载索引
        if os.path.exists(index_path) and os.path.exists(self.id_map_path):
            self.load()
        else:
            self.index = faiss.IndexHNSWFlat(dimension, 32)
            self.id_map = []
    
    def add(self, vector: list, record_id: str):
        """将向量及其关联的记录 ID 添加到索引。"""
        vec_np = np.array([vector], dtype='float32')
        if vec_np.shape[1] != self.dimension:
            raise ValueError(f"向量维度不匹配: 预期 {self.dimension}, 实际 {vec_np.shape[1]}")
            
        self.index.add(vec_np)
        self.id_map.append(record_id)
    
    def search(self, query_vector: list, top_k=5):
        """搜索相似向量。"""
        vec_np = np.array([query_vector], dtype='float32')
        distances, indices = self.index.search(vec_np, top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.id_map):
                record_id = self.id_map[idx]
                dist = float(distances[0][i])
                results.append((record_id, dist))
        return results
    
    def save(self):
        """使用 Python I/O 将索引和 ID 映射保存到磁盘以支持 Unicode 路径。"""
        # 将索引序列化为字节
        chunk = faiss.serialize_index(self.index)
        # 使用 Python 将字节写入文件
        with open(self.index_path, 'wb') as f:
            f.write(chunk.tobytes())
            
        with open(self.id_map_path, 'w') as f:
            json.dump(self.id_map, f)
    
    def load(self):
        """使用 Python I/O 从磁盘加载索引和 ID 映射以支持 Unicode 路径。"""
        # 从文件读取字节
        with open(self.index_path, 'rb') as f:
            chunk_bytes = f.read()
        
        # 将字节转换回 numpy 数组
        chunk = np.frombuffer(chunk_bytes, dtype='uint8')
            
        # 反序列化索引
        self.index = faiss.deserialize_index(chunk)
        
        with open(self.id_map_path, 'r') as f:
            self.id_map = json.load(f)

class AnalyticsExporter:
    def __init__(self, storage_path=settings.PARQUET_PATH):
        """
        初始化 Parquet 存储用于批量分析。
        """
        self.storage_path = storage_path
        os.makedirs(storage_path, exist_ok=True)
        self.buffer = []
        self.buffer_size = 1000  # 每 1000 条记录刷新一次
    
    def add_record(self, record: dict):
        """将扁平化的记录添加到缓冲区。"""
        # 如有必要，扁平化嵌套字典或存储为 JSON 字符串列
        # 为简单起见，我们假设记录相对扁平或仅存储关键字段
        flat_record = record.copy()
        if 'meta_features' in record and isinstance(record['meta_features'], dict):
             for k, v in record['meta_features'].items():
                 flat_record[f"mf_{k}"] = v
             del flat_record['meta_features']
             
        self.buffer.append(flat_record)
        if len(self.buffer) >= self.buffer_size:
            self.flush()
            
    def flush(self):
        """将缓冲区写入 Parquet 文件。"""
        if not self.buffer:
            return
            
        df = pd.DataFrame(self.buffer)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"part_{timestamp}.parquet"
        file_path = os.path.join(self.storage_path, filename)
        
        # 将对象列转换为字符串以避免 Arrow 处理混合类型时出错
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str)
        
        # pandas to_parquet 支持 Unicode 路径
        df.to_parquet(file_path, engine='pyarrow', compression='snappy')
        self.buffer = []
        print(f"已将 {len(df)} 条记录刷新到 {filename}")

class RetrievalEngine:
    def __init__(self, kb_storage: KnowledgeBaseStorage):
        """
        初始化性能感知的检索引擎。
        :param kb_storage: 底层的 SQLite 知识库实例
        """
        self.kb = kb_storage

    def search_with_crs(self, target_features: dict, top_k: int = 50, 
                        alpha: float = 0.6, beta: float = 0.2, gamma: float = 0.2):
        """
        基于 Comprehensive Recommendation Score (CRS) 进行相似性检索与重排。
        
        :param target_features: 目标数据集的元特征字典
        :param top_k: 期望返回的 Top N 记录数
        :param alpha: 特征相似度 (S_sim) 的权重，建议占主导地位
        :param beta: 配置质量 (S_config_quality) 的权重
        :param gamma: 排名得分 (S_rank) 的权重
        :return: list of dict, 按 CRS 降序排列的推荐配置记录
        """
        if not target_features:
            raise ValueError("目标特征字典不能为空")

        dataset_distance_cache = {}
        record_distances = []

        # 1. 扫描知识库计算欧氏距离 (此处简化处理，扫描前 20000 条以保性能)
        self.kb.cursor.execute("SELECT key, value FROM kv_store LIMIT 20000")
        rows = self.kb.cursor.fetchall()

        for key, value_str in rows:
            try:
                record = json.loads(value_str)
                hist_dataset = record.get("Dataset_Meta_Info", {}).get("Name")
                if not hist_dataset: continue

                # 利用缓存避免同数据集重复计算特征距离
                if hist_dataset in dataset_distance_cache:
                    dist = dataset_distance_cache[hist_dataset]
                else:
                    hist_features = record.get("Dataset_Meta_Info", {}).get("Meta_Features", {}).get("Explicit", {})
                    if not hist_features: continue

                    common_keys = set(target_features.keys()).intersection(set(hist_features.keys()))
                    if not common_keys: continue

                    sq_sum = 0.0
                    for k in common_keys:
                        v1, v2 = target_features[k], hist_features[k]
                        if v1 is None or np.isnan(v1): v1 = 0.0
                        if v2 is None or np.isnan(v2): v2 = 0.0
                        sq_sum += (float(v1) - float(v2)) ** 2

                    dist = np.sqrt(sq_sum)
                    dataset_distance_cache[hist_dataset] = dist

                record_distances.append((key, dist, record))
            except Exception:
                continue

        if not record_distances:
            return []

        # 2. 计算归一化基准 (最大距离)
        valid_dists = [x[1] for x in record_distances if x[1] > 0]
        max_dist = max(valid_dists) if valid_dists else 1.0

        crs_results = []
        # 3. 计算综合得分 CRS
        for key, dist, record in record_distances:
            perf_outcomes = record.get("Performance_Outcomes", {})

            # S_sim: 采用指数衰减将距离映射到 (0, 1]
            s_sim = np.exp(-dist / (max_dist * 0.1)) if max_dist > 0 else 1.0

            s_config_quality = perf_outcomes.get("Config_Quality", 0.0)
            s_config_quality = 0.0 if s_config_quality is None or np.isnan(float(s_config_quality)) else float(s_config_quality)

            s_rank = perf_outcomes.get("Rank_Score", 0.0)
            s_rank = 0.0 if s_rank is None or np.isnan(float(s_rank)) else float(s_rank)

            crs_score = (alpha * s_sim) + (beta * s_config_quality) + (gamma * s_rank)

            crs_results.append({
                "record_id": key,
                "dist": dist,
                "s_sim": s_sim,
                "s_config_quality": s_config_quality,
                "s_rank": s_rank,
                "crs": crs_score,
                "record": record
            })

        # 4. 按 CRS 降序排列并截取 Top-K
        crs_results.sort(key=lambda x: x["crs"], reverse=True)
        return crs_results[:top_k]
