# data_process/prompts/pcc_extract_query.py

import json
from typing import List, Dict

from app.utils.prompts.base_prompt_builder import BasePromptBuilder
from app.utils.logger import get_logger
logger = get_logger(__name__)


class PCCDecompositionPromptBuilder(BasePromptBuilder):
    """
    临床问题PCC分解的prompt构建器
    用于构建针对特定疾病（如高血压）的few-shot prompt
    """

    def __init__(self, disease: str = "Hypertension", config_path: str = None):
        """
        初始化PCC分解prompt构建器

        Args:
            disease: 目标疾病领域，默认为高血压
            config_path: 配置文件路径，如果为 None 则使用默认路径
        """
        super().__init__("PCC", disease, config_path)

    def _load_examples(self) -> List[Dict[str, str]]:
        """
        加载硬编码的示例数据（已更新为PCC格式）。
        """
        return [
            {
                "question": "What is the appropriate diagnostic standard for adult hypertension in China?",
                "p": "Chinese adults",
                "concept": "The diagnostic standard for hypertension (e.g., specific blood pressure thresholds)",
                "context": "Healthcare guideline setting in China"
            },
            {
                "question": "How to perform simplified cardiovascular risk stratification for patients with prehypertension and hypertension?",
                "p": "Patients with prehypertension and hypertension",
                "concept": "Simplified methods for cardiovascular risk stratification",
                "context": "Clinical diagnosis and management settings"
            },
            {
                "question": "What are the recommendations for blood pressure measurement methods and devices?",
                "p": "Adults requiring blood pressure measurement",
                "concept": "Recommended methods and devices for blood pressure measurement",
                "context": "Clinical and home settings for blood pressure monitoring"
            },
            {
                "question": "In the diagnosis and management of hypertension, should it be based on office blood pressure, home blood pressure monitoring, or 24-hour ambulatory blood pressure monitoring?",
                "p": "Patients requiring diagnosis or management of hypertension",
                "concept": "The role and preference of different blood pressure monitoring methods (office, home, ambulatory)",
                "context": "Diagnosis and management of hypertension in clinical practice"
            },
            {
                "question": "What are the recommended times and frequency for home blood pressure monitoring in hypertensive patients?",
                "p": "Hypertensive patients performing home blood pressure monitoring",
                "concept": "Recommendations for the timing and frequency of blood pressure monitoring",
                "context": "Home care environment"
            },
            {
                "question": "What non-pharmacological interventions are recommended for hypertensive patients?",
                "p": "Hypertensive patients",
                "concept": "Experiences with and perceptions of non-pharmacological interventions (lifestyle changes)",
                "context": "Community or home-based management of hypertension"
            },
            {
                "question": "Is it recommended for Chinese hypertensive patients to use potassium-enriched low-sodium salt substitute instead of regular salt?",
                "p": "Chinese hypertensive patients (without risk of severe renal insufficiency or hyperkalemia)",
                "concept": "The phenomenon of dietary salt substitution, including barriers and facilitators",
                "context": "Dietary management within the Chinese population"
            },
            {
                "question": "What types of exercise (including form, duration, frequency) are recommended for hypertensive patients?",
                "p": "Hypertensive patients with blood pressure <160/100 mmHg and no severe target organ damage",
                "concept": "Perspectives on and adherence to different types of exercise recommendations (form, duration, frequency)",
                "context": "Lifestyle management for hypertension"
            },
            {
                "question": "For obese hypertensive patients with poor results from comprehensive lifestyle interventions, should drug or surgical weight loss be more actively recommended?",
                "p": "Obese hypertensive patients aged 18-65 with BMI >=28.0 kg/m^2 and poor weight control after lifestyle interventions",
                "concept": "Decision-making processes and patient/clinician perspectives on escalating to pharmacological or surgical weight loss",
                "context": "Advanced management settings for treatment-resistant obesity in hypertension"
            },
            {
                "question": "How to determine the timing for initiating antihypertensive therapy in hypertensive patients based on cardiovascular risk stratification?",
                "p": "Non-high-risk hypertensive patients",
                "concept": "The decision-making process and criteria for timing the initiation of antihypertensive drug therapy",
                "context": "Clinical practice in the initial management phase of hypertension"
            }
        ]

    def _format_example(self, example: Dict[str, str], index: int) -> str:
        """
        格式化单个示例为字符串，严格遵循JSON输出格式。
        """
        json_output = {
            "P": example['p'],
            "Concept": example['concept'],
            "Context": example['context']
        }
        # 格式化示例字符串，使其包含问题和对应的JSON答案
        formatted_example = f"""Question {index}: {example['question']}
Answer:
```json
{json.dumps(json_output, indent=2)}
```"""
        return formatted_example


def main():
    """主函数，演示PCC分解prompt构建器的使用"""
    target_disease = "Hypertension"
    builder = PCCDecompositionPromptBuilder(disease=target_disease)

    logger.info("=== PCC Decomposition Prompt Builder Statistics ===")
    stats = builder.get_statistics()
    logger.info(f"Target Disease: {stats['target_disease']}")
    logger.info(f"Built-in Examples: {stats['total_samples']}")

    sample_text = "What is the blood pressure control target for hypertensive patients with atrial fibrillation?"

    logger.info("\n=== Building Complete Prompt Example ===")
    prompt = builder.build_prompt(question_to_analyze=sample_text, num_examples=4, random_seed=42)
    print(prompt)

if __name__ == "__main__":
    main()
