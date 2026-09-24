"""
tools/7.OnlinePlatformData/1.PlatformGetData/KaggleTask

从 Kaggle 平台获取真实竞赛数据，补充 CASH 知识库。

API 认证方式（三选一）：
    1. export KAGGLE_API_TOKEN=KGAT_xxx
    2. echo KGAT_xxx > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token
    3. ~/.kaggle/kaggle.json (传统方式)

已验证的 API 端点：
    ✓ GET /api/v1/competitions/list                     → 竞赛列表
    ✓ GET /api/v1/competitions/{ref}/leaderboard/view   → 排行榜
    ✓ GET /api/v1/kernels/list                          → Notebook 搜索
    ✓ GET /api/v1/kernels/pull/{author}/{slug}          → Notebook 源码
    ✓ kagglehub.competition_download()                  → 竞赛数据下载
    ✓ kagglehub.notebook_output_download()              → Notebook 输出下载

核心功能：
    1. 竞赛信息获取（含元数据、排行榜）
    2. Notebook 源码获取与算法提取（AST/正则）
    3. 转换到 CASH 知识库 Schema

使用示例：
    # 快速 Demo
    python fetch_kaggle_data.py

    # 获取竞赛列表
    python fetch_kaggle_data.py --mode list-competitions

    # 获取排行榜
    python fetch_kaggle_data.py --mode leaderboard --competition titanic

    # 搜索 Notebook
    python fetch_kaggle_data.py --mode notebooks --competition titanic --max-results 20

    # 提取算法+参数
    python fetch_kaggle_data.py --mode extract --ref author/slug

    # 获取竞赛完整信息（元数据+排行榜+Notebook）
    python fetch_kaggle_data.py --mode competition-info --competition titanic
"""
