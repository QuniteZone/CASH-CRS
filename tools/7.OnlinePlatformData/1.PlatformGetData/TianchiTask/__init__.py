"""
tools/7.OnlinePlatformData/1.PlatformGetData/TianchiTask

从阿里云天池平台获取真实竞赛数据，补充 CASH 知识库。

数据获取方式（天池无公开 REST API）：
    1. GitHub 搜索：在天池竞赛相关 GitHub 仓库中提取算法+参数
    2. 网页搜索：通过 web search 获取竞赛元数据（名称、评价指标）
    3. 手动录入：支持结构化 JSON 输入已知竞赛数据

模块结构：
    fetch_tianchi_data.py        → 竞赛发现 + GitHub 解决方案挖掘
    convert_to_cash_schema.py    → 转换到 CASH 知识库 Schema

使用示例：
    # 搜索天池竞赛
    python fetch_tianchi_data.py --mode search --query "天池大赛 2024 表格数据"

    # GitHub 搜索竞赛解决方案
    python fetch_tianchi_data.py --mode github --query "tianchi competition"

    # 从已知仓库提取算法
    python fetch_tianchi_data.py --mode extract --repo "https://github.com/user/repo"

    # 获取竞赛完整信息
    python fetch_tianchi_data.py --mode competition --name "天池新人赛-金融风控"

    # 使用已知数据文件构建
    python fetch_tianchi_data.py --mode from-file --input tianchi_data.json
"""
