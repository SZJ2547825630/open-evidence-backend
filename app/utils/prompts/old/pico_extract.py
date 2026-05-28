import json
import random
from typing import List, Dict, Any, Optional
from app.utils.logger import get_logger

logger = get_logger(__name__)

zh_prompt_template = """你是一个专业的医学文献分析专家。请从以下临床研究文本中提取PICO元素：

PICO定义：
- Population (人群)：研究的目标人群特征，包括疾病状态、年龄、性别、基因型等
- Intervention (干预)：研究的干预措施或治疗方法
- Comparator (对照)：对照组使用的干预措施（如placebo、标准治疗等）
- Outcome (结果)：研究的主要结局指标

请严格按照JSON格式输出结果，包含population、intervention、comparator、outcome四个字段。

示例：
{examples}

现在请根据给定的临床研究文本，提取PICO元素,输出JSON格式的PICO提取结果

临床研究文本：
{text_to_analyze}
"""

en_prompt_template = """You are a meticulous clinical research scientist specializing in systematic reviews. Your task is to extract detailed PICO elements from a given clinical study text with high precision.

PICO Definition:
- Population (P): Extract all detailed characteristics of the study participants. This must include:
  - The primary condition or disease.
  - Key inclusion and exclusion criteria (e.g., age range, disease severity, prior treatments).
  - Total sample size and group allocation numbers if available.
  - Important baseline characteristics (e.g., mean age, gender distribution, baseline blood pressure).
- Intervention (I): Extract a complete description of the experimental treatment or measure. This must include:
  - The specific name of the drug, device, or procedure.
  - The dosage, administration frequency, and duration of the treatment.
- Comparator (C): Extract a complete description of the control group's treatment or measure. This must include:
  - The specific name (e.g., placebo, standard of care, alternative drug).
  - The dosage, frequency, and duration if it is an active comparator.
- Outcome (O): Extract all reported outcome measures. This must include:
  - All primary and secondary endpoints.
  - Any mentioned safety outcomes or adverse events.
  - The specific metric used for measurement (e.g., "change in score", "hazard ratio") and the time points of assessment if mentioned.

Your goal is to be as comprehensive and detailed as possible, capturing all relevant specifics from the text. Do not summarize or simplify. Output the results strictly in JSON format with four fields: "population", "intervention", "comparator", and "outcome".

Examples:
{examples}

Now please extract PICO elements from the given clinical research text and output the PICO extraction results in JSON format

Clinical research text:
{text_to_analyze}
"""


class PICOExtractionPromptBuilder:
    """
    PICO信息抽取的prompt构建器
    用于从临床研究文本中提取PICO元素（Population, Intervention, Comparator, Outcome）
    """

    def __init__(self, gold_standard_path: str = "gold_standard.json", language: str = "en"):
        """
        初始化PICO抽取prompt构建器

        Args:
            gold_standard_path: 金标准数据文件路径
        """
        self.gold_standard_path = gold_standard_path
        self.gold_standard_data = self._load_gold_standard()
        self.language = language

    def _load_gold_standard(self) -> List[Dict[str, Any]]:
        """加载金标准数据"""
        try:
            with open(self.gold_standard_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"未找到文件 {self.gold_standard_path}")
            return []
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败 - {e}")
            return []

    def _format_example(self, example: Dict[str, Any]) -> str:
        """
        格式化单个示例为字符串

        Args:
            example: 包含PICO元素的示例数据

        Returns:
            格式化后的示例字符串
        """
        formatted_example = f"""Clinical research text：{example['summary'][0]}

PICO extraction results:
{{
  "population": {json.dumps(example['population'], ensure_ascii=False, indent=2)},
  "intervention": {json.dumps(example['intervention'], ensure_ascii=False, indent=2)},
  "comparator": {json.dumps(example['comparator'], ensure_ascii=False, indent=2)},
  "outcome": {json.dumps(example['outcome'], ensure_ascii=False, indent=2)}
}}"""
        return formatted_example

    def get_examples(self, num_examples: int = 3, random_seed: Optional[int] = None) -> str:
        """
        获取指定数量的示例

        Args:
            num_examples: 示例数量
            random_seed: 随机种子，用于可重现的随机选择

        Returns:
            格式化后的示例字符串
        """
        if not self.gold_standard_data:
            return "暂无可用示例"

        if random_seed is not None:
            random.seed(random_seed)

        # 随机选择示例
        selected_examples = random.sample(self.gold_standard_data, min(num_examples, len(self.gold_standard_data)))

        # 格式化示例
        formatted_examples = []
        for i, example in enumerate(selected_examples, 1):
            formatted_example = self._format_example(example)
            formatted_examples.append(f"Example {i}:\n{formatted_example}")

        return "\n\n".join(formatted_examples)

    def build_prompt(self, text_to_analyze: str, num_examples: int = 3, random_seed: Optional[int] = None) -> str:
        """
        构建完整的PICO抽取prompt

        Args:
            text_to_analyze: 待分析的文本
            num_examples: 示例数量
            random_seed: 随机种子

        Returns:
            完整的prompt字符串
        """
        examples = self.get_examples(num_examples, random_seed)

        # 根据语言选择prompt模板
        if self.language == "zh":
            prompt_template = zh_prompt_template
        else:
            prompt_template = en_prompt_template

        return prompt_template.format(examples=examples, text_to_analyze=text_to_analyze)

    def get_all_examples(self) -> str:
        """获取所有示例"""
        if not self.gold_standard_data:
            return "暂无可用示例"

        formatted_examples = []
        for i, example in enumerate(self.gold_standard_data, 1):
            formatted_example = self._format_example(example)
            formatted_examples.append(f"示例 {i}:\n{formatted_example}")

        return "\n\n".join(formatted_examples)

    def get_statistics(self) -> Dict[str, Any]:
        """获取金标准数据的统计信息"""
        if not self.gold_standard_data:
            return {"total_samples": 0}

        stats = {
            "total_samples": len(self.gold_standard_data),
            "avg_population_count": sum(len(item.get('population', [])) for item in self.gold_standard_data) / len(self.gold_standard_data),
            "avg_intervention_count": sum(len(item.get('intervention', [])) for item in self.gold_standard_data) / len(self.gold_standard_data),
            "avg_comparator_count": sum(len(item.get('comparator', [])) for item in self.gold_standard_data) / len(self.gold_standard_data),
            "avg_outcome_count": sum(len(item.get('outcome', [])) for item in self.gold_standard_data) / len(self.gold_standard_data),
        }

        return stats


def main():
    """主函数，演示PICO抽取prompt构建器的使用"""
    # 创建PICO抽取prompt构建器
    builder = PICOExtractionPromptBuilder(gold_standard_path="prompts/gold_standard.json")

    # 显示统计信息
    logger.info("=== PICO抽取prompt构建器统计信息 ===")
    stats = builder.get_statistics()
    logger.info(f"总样本数: {stats['total_samples']}")
    logger.info(f"平均Population数量: {stats['avg_population_count']:.2f}")
    logger.info(f"平均Intervention数量: {stats['avg_intervention_count']:.2f}")
    logger.info(f"平均Comparator数量: {stats['avg_comparator_count']:.2f}")
    logger.info(f"平均Outcome数量: {stats['avg_outcome_count']:.2f}")

    # 获取示例
    # logger.info("\n=== 获取3个随机示例 ===")
    # examples = builder.get_examples(num_examples=3, random_seed=42)
    # logger.info(examples)

    # 构建完整的prompt
    logger.info("\n=== 构建完整prompt示例 ===")
    sample_text = "This study evaluates the efficacy and safety of gantenerumab in amyloid-positive, cognitively unimpaired participants at risk for or at the earliest stages of AD."
    prompt = builder.build_prompt(sample_text, num_examples=3, random_seed=42)
    logger.info(prompt)

    # 保存prompt到文件
    # logger.info("\n=== 保存prompt到文件 ===")
    # with open("pico_extraction_prompt.txt", "w", encoding="utf-8") as f:
    #     f.write(prompt)
    # logger.info("Prompt已保存到 pico_extraction_prompt.txt")


if __name__ == "__main__":
    main()
