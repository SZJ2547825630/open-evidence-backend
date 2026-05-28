import json
import logging
import re
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

# 引入所需的提示词构造器
from app.utils.prompts.old.pcc_extract_query import PCCDecompositionPromptBuilder
from app.utils.prompts.old.pico_extract_query import PICDecompositionPromptBuilder
from app.utils.prompts.old.pi_co_extract_query import PICoDecompositionPromptBuilder

from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client

# 设置日志记录
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    _ch.setFormatter(_formatter)
    logger.addHandler(_ch)


class QuestionParadigmExtractor:
    """
    面向医学问题的多范式（PICO / PI-Co / PCC）提取类。
    - 输入：一个医学问题、目标范式
    - 输出：根据范式提取的结构化JSON结果
    """

    def __init__(
        self,
        model_config_path: str = 'data_process/file_process/pdf_process/model_config.json',
        default_model_name: str = 'deepseek/deepseek-chat',
    ) -> None:
        """
        初始化提取器。

        Args:
            model_config_path: 指向模型配置文件的路径。
            default_model_name: 默认使用的模型名称（需在配置文件中定义）。
        """
        self.default_model_name = default_model_name
        self._model_config = self._load_json(model_config_path)

        # 初始化并存储所有支持的提示词构造器
        self._prompt_builders = {
            "PICO": PICDecompositionPromptBuilder(disease="Hypertension"),
            "PI-Co": PICoDecompositionPromptBuilder(disease="Hypertension"),
            "PCC": PCCDecompositionPromptBuilder(disease="Hypertension"),
        }
        logger.info(f"成功初始化 {list(self._prompt_builders.keys())} 范式的提取器。")

    def _load_json(self, file_path: str) -> Any:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"模型配置文件未找到: {file_path}")
            logger.error("请确保 'data_process/file_process/pdf_process/model_config.json' 文件存在且配置正确。")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"模型配置文件JSON解析失败: {file_path} - {e}")
            raise

    def _create_client(self, model_name: Optional[str] = None) -> OpenAICompatibleClient:
        """根据模型名称创建LLM客户端。"""
        models = self._model_config.get('models', {})
        use_model = model_name or self.default_model_name
        if use_model not in models:
            raise ValueError(f"未在 model_config.json 中找到模型配置: {use_model}")
        
        cfg = models[use_model]
        client = create_client(api_key=cfg['api_key'], base_url=cfg['base_url'], model=cfg['model'])
        return client

    def _extract_json(self, response_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """
        从LLM的响应文本中稳健地提取JSON对象。
        """
        # 优先匹配Markdown格式的JSON代码块
        block = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if block:
            json_str = block.group(1)
            try:
                return json.loads(json_str), None
            except json.JSONDecodeError as e:
                return None, f"Markdown中的JSON解析失败: {e}"

        # 如果没有找到Markdown块，尝试直接解析第一个有效的JSON对象
        try:
            start_index = response_text.find('{')
            end_index = response_text.rfind('}')
            if start_index != -1 and end_index != -1 and end_index > start_index:
                json_str = response_text[start_index : end_index + 1]
                return json.loads(json_str), None
        except json.JSONDecodeError as e:
            return None, f"直接解析JSON对象失败: {e}"

        return None, "在响应中未找到有效的JSON对象"

    def extract(
        self,
        question: str,
        paradigm: str,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """
        对单个问题执行指定范式的提取。

        Args:
            question: 要分析的医学问题。
            paradigm: 要使用的范式 ("PICO", "PI-Co", "PCC")。
            model_name: 要使用的模型名称（可选）。
            temperature: LLM的温度参数。
            max_tokens: LLM生成的最大token数。

        Returns:
            一个包含提取结果的字典。
        """
        # 1. 选择并获取对应的提示词构造器
        builder = self._prompt_builders.get(paradigm)
        if not builder:
            error_msg = f"不支持的范式: {paradigm}. 可用选项: {list(self._prompt_builders.keys())}"
            logger.error(error_msg)
            return {"error": error_msg}

        # 2. 使用构造器构建完整的提示词
        prompt = builder.build_prompt(question_to_analyze=question, num_examples=4, random_seed=42)

        # 3. 创建LLM客户端并发送请求
        try:
            client = self._create_client(model_name)
            response = client.simple_chat(message=prompt, temperature=temperature, max_tokens=max_tokens)
        except Exception as e:
            logger.error(f"调用LLM API时出错: {e}")
            return {"error": f"API call failed: {e}"}

        # 4. 从响应中解析JSON
        parsed_json, error = self._extract_json(response)
        if error:
            logger.warning(f"解析范式 '{paradigm}' 的JSON失败: {error}")
            logger.debug(f"原始响应内容:\n---\n{response}\n---")
            return {"error": error, "raw_response": response}

        return parsed_json


def main():

    PARADIGMS_TO_RUN = ["PICO", "PI-Co", "PCC"]
    OUTPUT_RESULTS_PATH = Path('question_extraction_results.json')

    MEDICAL_QUESTIONS = [
            "What is the blood pressure control target for hypertensive patients under 65 years old without clinical comorbidities?",
            "What is the blood pressure control target for hypertensive patients with atrial fibrillation?",
            # "What is the blood pressure control target for hypertensive patients with coronary heart disease?",
            # "What is the blood pressure control target for hypertensive patients with heart failure?",
            # "What is the blood pressure control target for hypertensive patients with diabetes?",   
            # "What is the blood pressure control target for elderly hypertensive patients?",
            # "What is the recommended blood pressure control target for hypertensive patients with acute hemorrhagic stroke?",
            # "At what blood pressure level should antihypertensive treatment be initiated in hypertensive patients with acute ischemic stroke?",
            # "What is the recommended blood pressure control target for hypertensive patients with a history of stable stroke (including hemorrhagic and ischemic stroke)?",
            "What is the blood pressure control target for non-dialysis patients with chronic kidney disease (CKD)?"
    ]

    logger.info("开始对医学问题进行范式提取实验...")

    try:
        # 初始化提取器
        extractor = QuestionParadigmExtractor()
    except Exception as e:
        logger.error(f"初始化QuestionParadigmExtractor失败: {e}")
        return

    all_results = []
    total_questions = len(MEDICAL_QUESTIONS)

    # 遍历每个问题
    for i, question in enumerate(MEDICAL_QUESTIONS):
        logger.info(f"正在处理问题 {i+1}/{total_questions}: \"{question[:80]}...\"")

        # 为当前问题创建一个结果容器
        question_results = {
            "question_id": i + 1,
            "question_text": question,
            "extractions": {}
        }

        # 对每一种范式进行提取
        for paradigm in PARADIGMS_TO_RUN:
            try:
                logger.info(f"  -> 正在应用范式: {paradigm}")
                extracted_data = extractor.extract(
                    question=question,
                    paradigm=paradigm,
                )
                question_results["extractions"][paradigm] = extracted_data
            except Exception as e:
                error_info = f"为问题ID {i+1} 提取范式 '{paradigm}' 时发生未知错误: {e}"
                logger.error(error_info)
                question_results["extractions"][paradigm] = {"error": error_info}
        
        all_results.append(question_results)

    # 将所有结果保存到JSON文件
    try:
        with open(OUTPUT_RESULTS_PATH, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=4, ensure_ascii=False)
        logger.info(f"实验完成！所有结果已成功保存到: {OUTPUT_RESULTS_PATH}")
    except Exception as e:
        logger.error(f"保存结果到文件失败: {e}")


if __name__ == '__main__':
    main()