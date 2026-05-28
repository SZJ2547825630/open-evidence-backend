"""
数据库初始化脚本
用于创建所有数据库表
"""
from app.db.base import Base, engine
from app.models import user  # 导入所有模型以确保它们被注册
from app.models import rag_data
from app.models import evidence_entity  # 导入偏倚评估模型
from app.models import guideline_question  # 指南预设问题

if __name__ == "__main__":
    # 测试阶段如果需要重置数据库,取消注释下面这行
    # Base.metadata.drop_all(bind=engine)
    # 创建所有表
    Base.metadata.create_all(bind=engine)
    print("✅ 数据库表创建成功！")
    print("已创建表：")
    # 打印出所有生成的表名，确认是否包含 rag_data 中的表
    for table in Base.metadata.tables:
        print(f" - {table}")

