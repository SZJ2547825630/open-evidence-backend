import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
from app.utils.llm_config import get_default_llm_model_name


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    _fh = logging.StreamHandler()
    _fh.setLevel(logging.INFO)
    _fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    _fh.setFormatter(_fmt)
    logger.addHandler(_fh)


class MedicalAbstractParadigmExtractor:
    """
    面向医学文档摘要的多问题范式抽取类（支持 PICO / PI-Co / PCC）
    - 输入：论文标题、论文摘要、目标范式（"PICO" / "PI-Co" / "PCC"）
    - 输出：抽取结果列表（一个摘要可能包含 1~3 个研究问题）
    - 大段提示词从同目录的 JSON 文件加载
    """

    def __init__(
        self,
        model_config_path: str = 'app/services/model_config.json',
        prompts_json_path: str = 'data_process/prompts/paradigm_prompts.json',
        default_model_name: Optional[str] = None,
    ) -> None:
        self.model_config_path = model_config_path
        self.prompts_json_path = prompts_json_path
        self.default_model_name = default_model_name or get_default_llm_model_name()
        self._prompts = self._load_prompts(prompts_json_path)
        self._model_config = self._load_json(model_config_path)

    # 读取 JSON 文件（模型配置/提示词）
    def _load_json(self, file_path: str) -> Any:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"未找到文件: {file_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {file_path} - {e}")
            raise

    def _load_prompts(self, file_path: str) -> Dict[str, Any]:
        data = self._load_json(file_path)
        if 'templates' not in data:
            raise ValueError('提示词 JSON 缺少 templates 字段')
        return data

    # 创建 LLM 客户端
    def _create_client(self, model_name: Optional[str] = None) -> OpenAICompatibleClient:
        models = self._model_config.get('models', {})
        use_model = model_name or self.default_model_name
        if use_model not in models:
            raise ValueError(f"未在 model_config.json 中找到模型配置: {use_model}")
        cfg = models[use_model]
        client = create_client(api_key=cfg['api_key'], base_url=cfg['base_url'], model=cfg['model'])
        return client

    def _build_prompt(self, paradigm: str, title: str, abstract: str, use_title: bool) -> str:
        p = self._prompts
        paradigm_key = paradigm.strip()
        if paradigm_key not in p['templates']:
            raise ValueError(f"不支持的范式: {paradigm}")
        tpl = p['templates'][paradigm_key]

        # 根据 use_title 参数动态构建待抽取的内容
        content_parts = []
        if use_title and title and title != 'N/A':
            content_parts.append(f"Title: {title}")
        content_parts.append(f"Abstract:\n{abstract}")
        content_to_extract = "\n\n".join(content_parts)

        parts = [
            p['base'],
            p['bias_notice'],
            tpl['guidelines'],
            tpl['instruction'],
            p['output_instructions'],
            content_to_extract, # 使用新构建的内容
        ]
        return "\n\n".join(parts)

    # 从响应中稳健提取 JSON（支持数组）
    def _extract_json(self, response_text: str) -> Tuple[Optional[Any], Optional[str]]:
        block = re.search(r'```json\s*(\[.*?\]|\{.*?\})\s*```', response_text, re.DOTALL)
        if block:
            js = block.group(1)
            try:
                return json.loads(js), None
            except json.JSONDecodeError as e:
                return None, f"Markdown JSON 解析失败: {e}"
        # 尝试直接提取数组
        try:
            start = response_text.find('[')
            end = response_text.rfind(']')
            if start != -1 and end != -1 and end > start:
                js = response_text[start:end+1]
                return json.loads(js), None
        except json.JSONDecodeError as e:
            return None, f"数组解析失败: {e}"
        # 回退：单对象
        try:
            start = response_text.find('{')
            end = response_text.rfind('}')
            if start != -1 and end != -1 and end > start:
                js = response_text[start:end+1]
                return json.loads(js), None
        except json.JSONDecodeError as e:
            return None, f"对象解析失败: {e}"
        return None, "未找到有效的 JSON"

    # 抽取主函数，增加 use_title 参数，并设置默认值为 False
    def extract(
        self,
        title: str,
        abstract: str,
        paradigm: str,
        use_title: bool = True,  # 默认使用标题
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> List[Dict[str, Any]]:
        prompt = self._build_prompt(paradigm, title, abstract, use_title)
        client = self._create_client(model_name)
        resp = client.simple_chat(message=prompt, temperature=temperature, max_tokens=max_tokens)
        parsed, err = self._extract_json(resp)
        if parsed is None:
            logger.warning(f"解析失败: {err}")
            return []
        if isinstance(parsed, list):
            return parsed
        return [parsed]


if __name__ == '__main__':
    use_title_for_extraction = True

    PARADIGMS_TO_RUN = ["PICO", "PI-Co", "PCC"]
    INPUT_ABSTRACTS_PATH = Path('data_process/prompts/abstract.json')
    OUTPUT_RESULTS_PATH = Path('extraction_results_with_title.json')

    logger.info(f"开始批量范式提取实验... (使用标题进行抽取: {use_title_for_extraction})")
    
    try:
        extractor = MedicalAbstractParadigmExtractor()
        with open(INPUT_ABSTRACTS_PATH, 'r', encoding='utf-8') as f:
            abstracts_data = json.load(f)
        logger.info(f"成功加载 {len(abstracts_data)} 篇摘要，来自: {INPUT_ABSTRACTS_PATH}")
    except Exception as e:
        logger.error(f"初始化或加载数据失败: {e}")
        exit()

    all_results = []
    total_abstracts = len(abstracts_data)

    for i, item in enumerate(abstracts_data):
        title = item.get('title', 'N/A') 
        abstract = item.get('abstract', '')
        
        logger.info(f"正在处理摘要 {i+1}/{total_abstracts}: {title[:60]}...")
        
        # 为当前论文创建一个结果容器
        paper_results = {
            "title": title, 
            "abstract": abstract,
            "extractions": {}
        }

        # 对每一种范式进行提取
        for paradigm in PARADIGMS_TO_RUN:
            try:
                logger.info(f"  -> 正在应用范式: {paradigm}")
                extracted_data = extractor.extract(
                    title=title,
                    abstract=abstract,
                    paradigm=paradigm,
                    use_title=use_title_for_extraction,  # [修改] 传递控制参数
                )
                paper_results["extractions"][paradigm] = extracted_data
            except Exception as e:
                logger.error(f"为摘要 '{title[:30]}...' 提取范式 '{paradigm}' 时出错: {e}")
                paper_results["extractions"][paradigm] = [{"error": str(e)}]
        
        all_results.append(paper_results)

    try:
        with open(OUTPUT_RESULTS_PATH, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        logger.info(f"实验完成！所有结果已保存到: {OUTPUT_RESULTS_PATH}")
    except Exception as e:
        logger.error(f"保存结果到文件失败: {e}")
'''        
python -m data_process.prompts.paradigm_extractor
'''