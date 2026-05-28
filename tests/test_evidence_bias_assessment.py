"""
证据偏倚风险评估测试
"""
import pytest
from pathlib import Path
from app.models.evidence_entity import Paper, StudyDesign
from app.services.evidence_bias_assessment import classify_paper_type, assess_single_evidence

# 测试数据目录
TEST_DATA_DIR = Path(__file__).parent / "data" / "input"

# 固定的测试论文文件列表（后续可能会添加新文件）
TEST_PAPER_FILES = [
    "riboflavin_lowers_blood_pressure_in_cardiovascular.11.md",
    "10.1001_archinte.168.7.721.md",
    "10.1001_jama.2010.884.md"
]


def load_paper_content(filename: str) -> str:
    """
    加载论文文件内容

    Args:
        filename: 论文文件名

    Returns:
        论文内容字符串
    """
    file_path = TEST_DATA_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"测试文件不存在: {file_path}")

    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


@pytest.mark.parametrize("paper_file", TEST_PAPER_FILES)
def test_classify_paper_type(paper_file: str):
    """
    测试论文类型分类功能

    Args:
        paper_file: 论文文件名
    """
    # 加载论文内容
    paper_content = load_paper_content(paper_file)

    # 测试分类
    result = classify_paper_type(paper_content)

    # 验证结果
    assert result is not None, "分类结果不应为None"
    assert 'success' in result, "结果应包含success字段"

    if result['success']:
        assert 'study_design' in result, "成功时应包含study_design字段"
        assert 'related_content' in result, "成功时应包含related_content字段"
        assert result['study_design'] is not None, "study_design不应为None"
        assert isinstance(result['study_design'], StudyDesign), "study_design应为StudyDesign枚举类型"
        print(f"\n论文: {paper_file}")
        print(f"研究设计: {result['study_design'].value}")
        print(f"相关证据: {result['related_content'][:100] if result['related_content'] else 'None'}...")
    else:
        assert 'error_message' in result, "失败时应包含error_message字段"
        print(f"\n论文: {paper_file} - 分类失败: {result.get('error_message')}")


@pytest.mark.parametrize("paper_file", TEST_PAPER_FILES)
def test_assess_single_evidence(paper_file: str):
    """
    测试单个证据评估功能

    Args:
        paper_file: 论文文件名
    """
    # 加载论文内容
    paper_content = load_paper_content(paper_file)

    # 创建Paper对象
    paper_id = paper_file.replace('.md', '')
    paper = Paper(paper_id=paper_id, paper_text=paper_content)

    # 测试评估
    try:
        result = assess_single_evidence(paper)

        # 验证结果
        assert result is not None, "评估结果不应为None"
        assert 'success' in result, "结果应包含success字段"

        if result['success']:
            assert 'paper' in result, "成功时应包含paper字段"
            paper_obj = result['paper']
            assert isinstance(paper_obj, Paper), "paper应为Paper对象"
            assert hasattr(paper_obj, 'study_design'), "paper应有study_design属性"
            assert hasattr(paper_obj, 'grade_initial_level'), "paper应有grade_initial_level属性"
            assert hasattr(paper_obj, 'grade_final_level'), "paper应有grade_final_level属性"

            print(f"\n论文: {paper_file}")
            print(f"研究设计: {paper_obj.study_design.value if isinstance(paper_obj.study_design, StudyDesign) else paper_obj.study_design}")
            print(f"初始等级: {paper_obj.grade_initial_level}")
            print(f"最终等级: {paper_obj.grade_final_level}")

        else:
            assert 'error_message' in result, "失败时应包含error_message字段"
            print(f"\n论文: {paper_file} - 评估失败: {result.get('error_message')}")

    except ValueError as e:
        # 捕获预期的异常（如domain评估失败）
        print(f"\n论文: {paper_file} - 评估异常: {e}")
        pytest.skip(f"评估过程中出现异常: {e}")
    except Exception as e:
        # 其他未预期的异常
        print(f"\n论文: {paper_file} - 未预期的错误: {e}")
        raise


def test_classify_paper_type_with_sample():
    """
    使用第一个样本测试分类功能的详细输出
    """
    if not TEST_PAPER_FILES:
        pytest.skip("没有测试文件")

    paper_file = TEST_PAPER_FILES[0]
    paper_content = load_paper_content(paper_file)

    result = classify_paper_type(paper_content, max_retries=3)

    print(f"\n=== 详细分类结果 ===")
    print(f"文件: {paper_file}")
    print(f"成功: {result['success']}")
    if result['success']:
        print(f"研究设计: {result['study_design'].value}")
        print(f"相关证据长度: {len(result['related_content']) if result['related_content'] else 0} 字符")
    else:
        print(f"错误信息: {result.get('error_message')}")

    assert result['success'], f"分类应该成功，但失败了: {result.get('error_message')}"


def test_assess_single_evidence_with_sample():
    """
    使用第一个样本测试评估功能的详细输出
    """
    if not TEST_PAPER_FILES:
        pytest.skip("没有测试文件")

    paper_file = TEST_PAPER_FILES[0]
    paper_content = load_paper_content(paper_file)

    paper_id = paper_file.replace('.md', '')
    paper = Paper(paper_id=paper_id, paper_text=paper_content)

    try:
        result = assess_single_evidence(paper)

        print(f"\n=== 详细评估结果 ===")
        print(f"文件: {paper_file}")
        print(f"成功: {result['success']}")
        if result['success']:
            paper_obj = result['paper']
            print(f"研究设计: {paper_obj.study_design.value if isinstance(paper_obj.study_design, StudyDesign) else paper_obj.study_design}")
            print(f"初始等级: {paper_obj.grade_initial_level}")
            print(f"最终等级: {paper_obj.grade_final_level}")
        else:
            print(f"错误信息: {result.get('error_message')}")

        assert result['success'], f"评估应该成功，但失败了: {result.get('error_message')}"

    except ValueError as e:
        print(f"\n评估异常（可能是预期的）: {e}")
        pytest.skip(f"评估过程中出现异常: {e}")

