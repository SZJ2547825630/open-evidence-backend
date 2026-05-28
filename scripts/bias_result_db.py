"""
将 bias_assessment_results.json 文件数据导入数据库
按照 PaperEntity 和 PaperBiasDetailEntity 类插入数据条目
"""
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).resolve().parents[1]))

from sqlalchemy.orm import Session
from app.db.base import SessionLocal
from app.models.evidence_entity import (
    PaperEntity,
    PaperBiasDetailEntity,
    StudyDesign,
    RCTRisk
)

# JSON文件路径
JSON_FILE_PATH = Path(__file__).resolve().parent / "data" / "bias_assessment_results.json"


def load_json_data(file_path: Path) -> list:
    """加载JSON文件数据"""
    if not file_path.exists():
        print(f"❌ 文件未找到: {file_path}")
        return []

    print(f"📖 正在读取文件: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        print("❌ JSON文件格式错误: 期望是一个数组")
        return []

    print(f"✅ 成功读取 {len(data)} 条记录")
    return data


def convert_study_design(study_design_str: str) -> StudyDesign:
    """将字符串转换为 StudyDesign 枚举"""
    study_design_str = study_design_str.strip()
    for design in StudyDesign:
        if design.value == study_design_str:
            return design
    # 如果找不到匹配的，尝试使用默认值或抛出异常
    raise ValueError(f"无法将字符串 '{study_design_str}' 转换为 StudyDesign 枚举")


def convert_overall_risk(overall_risk_str: Optional[str]) -> Optional[RCTRisk]:
    """将字符串转换为 RCTRisk 枚举"""
    if overall_risk_str is None:
        return None

    overall_risk_str = overall_risk_str.strip()
    for risk in RCTRisk:
        if risk.value == overall_risk_str:
            return risk
    # 如果找不到匹配的，返回None
    print(f"⚠️  警告: 无法识别 overall_risk '{overall_risk_str}'，将设置为 None")
    return None


def create_paper_entity(db: Session, item: Dict[str, Any]) -> Optional[PaperEntity]:
    """创建 PaperEntity 对象"""
    paper_id = item.get("paper_id")
    if not paper_id:
        print("⚠️  警告: 跳过缺少 paper_id 的记录")
        return None

    # 检查是否已存在
    existing = db.query(PaperEntity).filter_by(paper_id=paper_id).first()
    if existing:
        print(f"⏭️  跳过已存在的记录: {paper_id}")
        return existing

    try:
        # 转换 study_design
        study_design_str = item.get("study_design")
        if not study_design_str:
            print(f"⚠️  警告: 记录 {paper_id} 缺少 study_design，跳过")
            return None
        study_design = convert_study_design(study_design_str)

        # 获取其他字段
        grade_initial_level = item.get("grade_initial_level")
        grade_final_level = item.get("grade_final_level")

        # 指南与 Study Protocol 不参与 GRADE，JSON 常为 null；papers_bias_assessment 列 NOT NULL，用 N/A 占位
        _no_grade_designs = (
            StudyDesign.Clinical_Practice_Guideline,
            StudyDesign.Study_Protocol,
        )
        if study_design in _no_grade_designs:
            if not grade_initial_level or (
                isinstance(grade_initial_level, str) and not grade_initial_level.strip()
            ):
                grade_initial_level = "N/A"
            if not grade_final_level or (
                isinstance(grade_final_level, str) and not grade_final_level.strip()
            ):
                grade_final_level = "N/A"

        if not grade_initial_level or not grade_final_level:
            print(f"⚠️  警告: 记录 {paper_id} 缺少 grade_initial_level 或 grade_final_level，跳过")
            return None

        # 转换 overall_risk
        overall_risk = convert_overall_risk(item.get("overall_risk"))

        # 获取 overall_risk_reasoning
        overall_risk_reasoning = item.get("overall_risk_reasoning")

        # 创建 PaperEntity
        paper = PaperEntity(
            paper_id=paper_id,
            study_design=study_design,
            grade_initial_level=grade_initial_level,
            grade_final_level=grade_final_level,
            overall_risk=overall_risk,
            overall_risk_reasoning=overall_risk_reasoning
        )

        db.add(paper)
        db.flush()  # 获取生成的ID，但不提交

        return paper

    except Exception as e:
        print(f"❌ 创建 PaperEntity 失败 (paper_id: {paper_id}): {str(e)}")
        return None


def create_bias_detail_entity(db: Session, paper: PaperEntity, bias_detail_result: Dict[str, Any]) -> Optional[PaperBiasDetailEntity]:
    """创建 PaperBiasDetailEntity 对象"""
    if not bias_detail_result:
        return None

    # 检查是否已存在
    existing = db.query(PaperBiasDetailEntity).filter_by(paper_id=paper.id).first()
    if existing:
        print(f"⏭️  跳过已存在的详细记录: paper_id={paper.id}")
        return existing

    # 映射domain名称到数据库字段
    domain_mapping = {
        "randomization_process_question": {
            "judgement": "randomization_process_question_judgement",
            "reasoning": "randomization_process_question_judgement_reasoning"
        },
        "intended_intervention": {
            "judgement": "intended_intervention_judgement",
            "reasoning": "intended_intervention_judgement_reasoning"
        },
        "missing_outcome": {
            "judgement": "missing_outcome_judgement",
            "reasoning": "missing_outcome_judgement_reasoning"
        },
        "measurement_of_the_outcome": {
            "judgement": "measurement_of_the_outcome_judgement",
            "reasoning": "measurement_of_the_outcome_judgement_reasoning"
        },
        "selection_of_the_reported_result": {
            "judgement": "selection_of_the_reported_result_judgement",
            "reasoning": "selection_of_the_reported_result_judgement_reasoning"
        }
    }

    # 创建 PaperBiasDetailEntity
    bias_detail = PaperBiasDetailEntity(paper_id=paper.id)

    # 填充各个domain的数据
    for domain, domain_data in bias_detail_result.items():
        if domain not in domain_mapping:
            continue

        if not isinstance(domain_data, dict):
            continue

        judgement = domain_data.get("judgement")
        judgement_reasoning = domain_data.get("judgement_reasoning", "")

        # 设置对应的字段
        setattr(bias_detail, domain_mapping[domain]["judgement"], judgement)
        setattr(bias_detail, domain_mapping[domain]["reasoning"], judgement_reasoning)

    db.add(bias_detail)
    return bias_detail


def import_bias_results(db: Session, data: list):
    """导入偏倚评估结果数据"""
    print(f"\n🔄 开始导入数据，共 {len(data)} 条记录...")

    success_count = 0
    skipped_count = 0
    error_count = 0

    # 获取已存在的 paper_id 集合，避免重复查询
    existing_paper_ids = {
        res[0] for res in db.query(PaperEntity.paper_id).all()
    }

    for idx, item in enumerate(data, 1):
        paper_id = item.get("paper_id")

        if not paper_id:
            error_count += 1
            print(f"❌ [{idx}/{len(data)}] 缺少 paper_id，跳过")
            continue

        # 检查是否已存在
        if paper_id in existing_paper_ids:
            skipped_count += 1
            if idx % 100 == 0:
                print(f"⏭️  [{idx}/{len(data)}] 跳过已存在的记录: {paper_id}")
            continue

        try:
            # 创建 PaperEntity
            paper = create_paper_entity(db, item)
            if not paper:
                error_count += 1
                continue

            # 更新已存在的集合
            existing_paper_ids.add(paper_id)

            # 创建 PaperBiasDetailEntity（如果存在 bias_detail_result）
            bias_detail_result = item.get("bias_detail_result")
            if bias_detail_result:
                create_bias_detail_entity(db, paper, bias_detail_result)

            success_count += 1

            # 批量提交，每100条提交一次
            if success_count % 100 == 0:
                db.commit()
                print(f"✅ [{idx}/{len(data)}] 已处理 {success_count} 条 (跳过 {skipped_count} 条，错误 {error_count} 条)...")

        except Exception as e:
            error_count += 1
            db.rollback()
            print(f"❌ [{idx}/{len(data)}] 处理记录失败 (paper_id: {paper_id}): {str(e)}")
            continue

    # 提交剩余的数据
    try:
        db.commit()
        print(f"\n✅ 导入完成!")
        print(f"   - 成功: {success_count} 条")
        print(f"   - 跳过: {skipped_count} 条")
        print(f"   - 错误: {error_count} 条")
    except Exception as e:
        db.rollback()
        print(f"\n❌ 提交失败: {str(e)}")


def main():
    """主函数"""
    print("=" * 60)
    print("开始导入偏倚评估结果数据")
    print("=" * 60)

    # 加载JSON数据
    data = load_json_data(JSON_FILE_PATH)
    if not data:
        print("❌ 没有数据可导入")
        return

    # 创建数据库会话
    db = SessionLocal()
    try:
        # 导入数据
        import_bias_results(db, data)
    except Exception as e:
        db.rollback()
        print(f"\n❌ 导入过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()
        print("\n数据库连接已关闭")


if __name__ == "__main__":
    main()
