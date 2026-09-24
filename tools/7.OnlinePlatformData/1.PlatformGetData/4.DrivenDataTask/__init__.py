"""
tools/7.OnlinePlatformData/1.PlatformGetData/DrivenDataTask

从 DrivenData 平台获取真实竞赛数据，补充 CASH 知识库。

数据获取方式（DrivenData 无公开 REST API）：
    1. GitHub competition-winners 仓库：56+ 竞赛的子模块仓库，包含获奖者代码
    2. 网页爬取：从竞赛页面获取元数据（名称、评价指标）
    3. 代码提取：从 1st-place/2nd-place/3rd-place 目录提取算法+参数

模块结构：
    fetch_drivendata_data.py       → 竞赛发现 + GitHub 解决方案挖掘
    convert_to_cash_schema.py      → 转换到 CASH 知识库 Schema

数据来源：
    - https://github.com/drivendataorg/competition-winners
    - https://www.drivendata.org/competitions/

使用示例：
    # 列出所有已知竞赛
    python fetch_drivendata_data.py --mode list

    # 获取指定竞赛的信息（README + 竞争页面）
    python fetch_drivendata_data.py --mode info --competition "box-plots-for-education"

    # 从竞赛解决方案中提取算法
    python fetch_drivendata_data.py --mode extract --competition "cloud-cover"

    # 批量提取所有竞赛
    python fetch_drivendata_data.py --mode batch --limit 5

    # 扫描所有竞赛并输出汇总
    python fetch_drivendata_data.py --mode scan
"""
