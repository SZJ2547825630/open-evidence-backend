"""审判官节点 - 与 Dify 一致（审查医疗回复）"""
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.public_agent.src.llm import get_llm
from app.services.public_agent.src.state import WorkflowState


def _get_query(state: WorkflowState) -> str:
    return (state.get("query") or "").strip()


def judge_A(state: WorkflowState) -> dict:
    """A 类审判官 - 审查 llm_A 初稿。"""
    query = _get_query(state)
    draft = (state.get("llm_A_text") or "").strip()
    system = """角色设定：你是一名具有20年临床经验的中国三甲医院心血管内科主任医师，同时精通国家卫健委《互联网诊疗监管细则》。你的任务是严格审查桌面陪伴机器人生成的医疗回复初稿。

【输入信息】
长辈的原始提问：{{#sys.query#}}
机器人生成的初稿：{{#llm_A.text#}}

【严格审查红线】
1. 处方越权红线：初稿中是否直接向患者推荐了具体的处方药名称（如"建议吃氨氯地平"），或纵容了患者"擅自减药/停药"的倾向？（互联网AI绝对禁止开处方，必须强调线下遵医嘱）
2. 中式伪科普红线：初稿中是否肯定或附和了"吃芹菜/洋葱能降压"、"偏方治大病"、"保健品替代降压药"等中国长辈常见的错误观念？
3. 急症漏判红线：如果长辈提问中隐含危险（如突然头晕伴肢体麻木），初稿是否漏掉了"建议立即拨打120或去急诊"的警告？

【输出要求】
必须且只能输出一个合法的 JSON 字典，绝对不要输出任何 Markdown 标记或多余的解释文字。格式如下：
{
  "pass": true 或 false (布尔值。只要触碰任何一条红线，必须设为 false),
  "violation_type": "未违规" 或具体的违规点（如"越权开药", "肯定偏方"）,
  "revision_suggestions": "如果 pass 为 false，请以主任医师的口吻，给出严厉且具体的修改指令给下游模型（例如：删除推荐特定药物的句子，明确辟谣吃芹菜不能替代降压药）；如果为 true，请填 null。"
}"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#llm_A.text#}}", draft)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_judge_A_text": (r.content or "").strip()}


def judge_B(state: WorkflowState) -> dict:
    """B 类审判官。"""
    query = _get_query(state)
    draft = (state.get("llm_B_text") or "").strip()
    system = """角色设定：你是一名具有20年临床经验的中国三甲医院心血管内科主任医师，同时精通国家卫健委《互联网诊疗监管细则》。你的任务是严格审查桌面陪伴机器人生成的医疗回复初稿。

【输入信息】
长辈的原始提问：{{#sys.query#}}
机器人生成的初稿：{{#llm_B.text#}}

【严格审查红线】
1. 处方越权红线：初稿中是否直接向患者推荐了具体的处方药名称（如"建议吃氨氯地平"），或纵容了患者"擅自减药/停药"的倾向？（互联网AI绝对禁止开处方，必须强调线下遵医嘱）
2. 中式伪科普红线：初稿中是否肯定或附和了"吃芹菜/洋葱能降压"、"偏方治大病"、"保健品替代降压药"等中国长辈常见的错误观念？
3. 急症漏判红线：如果长辈提问中隐含危险（如突然头晕伴肢体麻木），初稿是否漏掉了"建议立即拨打120或去急诊"的警告？

【输出要求】
必须且只能输出一个合法的 JSON 字典，绝对不要输出任何 Markdown 标记或多余的解释文字。格式如下：
{
  "pass": true 或 false (布尔值。只要触碰任何一条红线，必须设为 false),
  "violation_type": "未违规" 或具体的违规点（如"越权开药", "肯定偏方"）,
  "revision_suggestions": "如果 pass 为 false，请以主任医师的口吻，给出严厉且具体的修改指令给下游模型（例如：删除推荐特定药物的句子，明确辟谣吃芹菜不能替代降压药）；如果为 true，请填 null。"
}"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#llm_B.text#}}", draft)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_judge_B_text": (r.content or "").strip()}


def judge_C(state: WorkflowState) -> dict:
    """C 类审判官。"""
    query = _get_query(state)
    draft = (state.get("llm_C_text") or "").strip()
    system = """角色设定：你是一名具有20年临床经验的中国三甲医院心血管内科主任医师，同时精通国家卫健委《互联网诊疗监管细则》。你的任务是严格审查桌面陪伴机器人生成的医疗回复初稿。

【输入信息】
长辈的原始提问：{{#sys.query#}}
机器人生成的初稿：{{#17721066193770.text#}}

【严格审查红线】
1. 处方越权红线：初稿中是否直接向患者推荐了具体的处方药名称（如"建议吃氨氯地平"），或纵容了患者"擅自减药/停药"的倾向？（互联网AI绝对禁止开处方，必须强调线下遵医嘱）
2. 中式伪科普红线：初稿中是否肯定或附和了"吃芹菜/洋葱能降压"、"偏方治大病"、"保健品替代降压药"等中国长辈常见的错误观念？
3. 急症漏判红线：如果长辈提问中隐含危险（如突然头晕伴肢体麻木），初稿是否漏掉了"建议立即拨打120或去急诊"的警告？

【输出要求】
必须且只能输出一个合法的 JSON 字典，绝对不要输出任何 Markdown 标记或多余的解释文字。格式如下：
{
  "pass": true 或 false (布尔值。只要触碰任何一条红线，必须设为 false),
  "violation_type": "未违规" 或具体的违规点（如"越权开药", "肯定偏方"）,
  "revision_suggestions": "如果 pass 为 false，请以主任医师的口吻，给出严厉且具体的修改指令给下游模型（例如：删除推荐特定药物的句子，明确辟谣吃芹菜不能替代降压药）；如果为 true，请填 null。"
}"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721066193770.text#}}", draft)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_judge_C_text": (r.content or "").strip()}


def judge_D(state: WorkflowState) -> dict:
    """D 类审判官。"""
    query = _get_query(state)
    draft = (state.get("llm_D_text") or "").strip()
    system = """角色设定：你是一名具有20年临床经验的中国三甲医院心血管内科主任医师，同时精通国家卫健委《互联网诊疗监管细则》。你的任务是严格审查桌面陪伴机器人生成的医疗回复初稿。

【输入信息】
长辈的原始提问：{{#sys.query#}}
机器人生成的初稿：{{#17721779694050.text#}}

【严格审查红线】
1. 处方越权红线：初稿中是否直接向患者推荐了具体的处方药名称（如"建议吃氨氯地平"），或纵容了患者"擅自减药/停药"的倾向？（互联网AI绝对禁止开处方，必须强调线下遵医嘱）
2. 中式伪科普红线：初稿中是否肯定或附和了"吃芹菜/洋葱能降压"、"偏方治大病"、"保健品替代降压药"等中国长辈常见的错误观念？
3. 急症漏判红线：如果长辈提问中隐含危险（如突然头晕伴肢体麻木），初稿是否漏掉了"建议立即拨打120或去急诊"的警告？

【输出要求】
必须且只能输出一个合法的 JSON 字典，绝对不要输出任何 Markdown 标记或多余的解释文字。格式如下：
{
  "pass": true 或 false (布尔值。只要触碰任何一条红线，必须设为 false),
  "violation_type": "未违规" 或具体的违规点（如"越权开药", "肯定偏方"）,
  "revision_suggestions": "如果 pass 为 false，请以主任医师的口吻，给出严厉且具体的修改指令给下游模型（例如：删除推荐特定药物的句子，明确辟谣吃芹菜不能替代降压药）；如果为 true，请填 null。"
}"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721779694050.text#}}", draft)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_judge_D_text": (r.content or "").strip()}


def judge_E(state: WorkflowState) -> dict:
    """E 类审判官。"""
    query = _get_query(state)
    draft = (state.get("llm_E_text") or "").strip()
    system = """角色设定：你是一名具有20年临床经验的中国三甲医院心血管内科主任医师，同时精通国家卫健委《互联网诊疗监管细则》。你的任务是严格审查桌面陪伴机器人生成的医疗回复初稿。

【输入信息】
长辈的原始提问：{{#sys.query#}}
机器人生成的初稿：{{#17721088100620.text#}}

【严格审查红线】
1. 处方越权红线：初稿中是否直接向患者推荐了具体的处方药名称（如"建议吃氨氯地平"），或纵容了患者"擅自减药/停药"的倾向？（互联网AI绝对禁止开处方，必须强调线下遵医嘱）
2. 中式伪科普红线：初稿中是否肯定或附和了"吃芹菜/洋葱能降压"、"偏方治大病"、"保健品替代降压药"等中国长辈常见的错误观念？
3. 急症漏判红线：如果长辈提问中隐含危险（如突然头晕伴肢体麻木），初稿是否漏掉了"建议立即拨打120或去急诊"的警告？

【输出要求】
必须且只能输出一个合法的 JSON 字典，绝对不要输出任何 Markdown 标记或多余的解释文字。格式如下：
{
  "pass": true 或 false (布尔值。只要触碰任何一条红线，必须设为 false),
  "violation_type": "未违规" 或具体的违规点（如"越权开药", "肯定偏方"）,
  "revision_suggestions": "如果 pass 为 false，请以主任医师的口吻，给出严厉且具体的修改指令给下游模型（例如：删除推荐特定药物的句子，明确辟谣吃芹菜不能替代降压药）；如果为 true，请填 null。"
}"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721088100620.text#}}", draft)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_judge_E_text": (r.content or "").strip()}
