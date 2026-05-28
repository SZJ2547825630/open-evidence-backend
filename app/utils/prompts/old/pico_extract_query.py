# data_process/prompts/pico_extract_query.py

import json
from typing import List, Dict, Any

from app.utils.prompts.base_prompt_builder import BasePromptBuilder
from app.utils.logger import get_logger
logger = get_logger(__name__)


class PICDecompositionPromptBuilder(BasePromptBuilder):
    """
    临床问题PIC分解的prompt构建器
    用于构建针对特定疾病（如高血压）的few-shot prompt
    """

    def __init__(self, disease: str = "Hypertension", config_path: str = None):
        """
        初始化PIC分解prompt构建器

        Args:
            disease: 目标疾病领域，默认为高血压
            config_path: 配置文件路径，如果为 None 则使用默认路径
        """
        super().__init__("PICO", disease, config_path)

    def _load_examples(self) -> List[Dict[str, str]]:
        """
        加载硬编码的示例数据。
        """
        return [
            {
                "question": "What is the appropriate diagnostic standard for adult hypertension in China?",
                "p": "Chinese adults",
                "i": "Diagnostic threshold/standard for adult hypertension in China (blood pressure diagnostic criteria)",
                "c": ""
            },
            {
                "question": "How to perform simplified cardiovascular risk stratification for patients with prehypertension and hypertension?",
                "p": "Patients with prehypertension and hypertension",
                "i": "Simplified cardiovascular risk stratification approach (high-risk vs non-high-risk classification)",
                "c": ""
            },
            {
                "question": "What are the recommendations for blood pressure measurement methods and devices?",
                "p": "Adults requiring blood pressure measurement",
                "i": "Recommended blood pressure measurement methods and devices (validated measurement approach/device selection)",
                "c": ""
            },
            {
                "question": "In the diagnosis and management of hypertension, should it be based on office blood pressure, home blood pressure monitoring, or 24-hour ambulatory blood pressure monitoring?",
                "p": "Patients requiring diagnosis or management of hypertension",
                "i": "Choice of blood pressure measurement basis for diagnosis/management (office BP vs home BP monitoring vs 24-hour ambulatory BP monitoring)",
                "c": ""
            },
            {
                "question": "What are the recommended times and frequency for home blood pressure monitoring in hypertensive patients?",
                "p": "Hypertensive patients performing home blood pressure monitoring",
                "i": "Recommended schedule for home blood pressure monitoring (timing and frequency)",
                "c": ""
            },
            {
                "question": "What non-pharmacological interventions are recommended for hypertensive patients?",
                "p": "Hypertensive patients",
                "i": "Recommended non-pharmacological interventions for hypertension (lifestyle and behavioral interventions)",
                "c": ""
            },
            {
                "question": "Is it recommended for Chinese hypertensive patients to use potassium-enriched low-sodium salt substitute instead of regular salt?",
                "p": "Chinese hypertensive patients (without risk of severe renal insufficiency or hyperkalemia)",
                "i": "Potassium-enriched low-sodium salt substitute use for blood pressure management",
                "c": "Regular salt"
            },
            {
                "question": "What types of exercise (including form, duration, frequency) are recommended for hypertensive patients?",
                "p": "Hypertensive patients with blood pressure <160/100 mmHg and no severe target organ damage",
                "i": "Recommended exercise prescription for hypertension (type/form, duration, and frequency)",
                "c": ""
            },
            {
                "question": "For obese hypertensive patients with poor results from comprehensive lifestyle interventions, should drug or surgical weight loss be more actively recommended?",
                "p": "Obese hypertensive patients aged 18-65 with BMI >=28.0 kg/m^2 and poor weight control after lifestyle interventions",
                "i": "Weight-loss medication or metabolic surgery as an active weight loss strategy",
                "c": "Lifestyle interventions only"
            },
            {
                "question": "How to determine the timing for initiating antihypertensive therapy in hypertensive patients based on cardiovascular risk stratification?",
                "p": "Hypertensive patients stratified by cardiovascular risk (including non-high-risk groups as defined in the question)",
                "i": "Decision rule for timing of initiating antihypertensive drug therapy based on cardiovascular risk stratification",
                "c": ""
            }
        ]

    def _format_example(self, example: Dict[str, str], index: int) -> str:
        """
        格式化单个示例为字符串，严格遵循JSON输出格式。
        """
        json_output = {
            "P": example['p'],
            "I": example['i'],
            "C": example['c']
        }
        # 格式化示例字符串，使其包含问题和对应的JSON答案
        formatted_example = f"""Question {index}: {example['question']}
Answer:
```json
{json.dumps(json_output, indent=2)}
```"""
        return formatted_example


def main():
    """主函数，演示PIC分解prompt构建器的使用"""
    target_disease = "Hypertension"
    builder = PICDecompositionPromptBuilder(disease=target_disease)

    logger.info("=== PIC分解prompt构建器统计信息 ===")
    stats = builder.get_statistics()
    logger.info(f"目标疾病: {stats['target_disease']}")
    logger.info(f"内置示例数: {stats['total_samples']}")

    sample_text = "What is the blood pressure control target for hypertensive patients with atrial fibrillation?"

    logger.info("\n=== 构建完整prompt示例 ===")
    prompt = builder.build_prompt(question_to_analyze=sample_text, num_examples=4, random_seed=42)
    print(prompt)

if __name__ == "__main__":
    main()
