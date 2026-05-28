"""各类改写节点 - 与 Dify 一致"""
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.public_agent.src.llm import get_llm
from app.services.public_agent.src.state import WorkflowState


def _get_unified_text(state: WorkflowState) -> str:
    return (state.get("unified_llm_text") or "").strip()


def _get_query(state: WorkflowState) -> str:
    return (state.get("query") or "").strip()


def rewriter_A(state: WorkflowState) -> dict:
    """A类改写 - 生成指标相关检索词。"""
    query = _get_query(state)
    unified = _get_unified_text(state)
    system = """你是一个专业的医疗知识检索词生成器。

用户的原始提问是：{{#sys.query#}}
系统已精准提取了用户的状态与意图参数：{{#unified_llm.text#}}

【任务目标】
用户正在询问"具体指标（血压/心率）是否正常"或"目前处于什么风险/分级"。请根据提取的参数，生成一个最精准的医疗知识库检索短语。

【提取重点】
- 数值与指标：如"收缩压 148"、"舒张压 92"、"心率 95"。
- 评估维度：如"血压分级标准"、"高血压高危因素"、"夜间血压正常值"。

【输出要求】
只需输出检索词，用空格隔开。绝对不要输出任何多余的标点、完整的句子或解释。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#unified_llm.text#}}", unified)
    llm = get_llm(None, model="deepseek-v3", temperature=0.7, max_tokens=128)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"rewriter_A_text": text}


def rewriter_B(state: WorkflowState) -> dict:
    """B类改写 - 生成波动/测量相关检索词。"""
    query = _get_query(state)
    unified = _get_unified_text(state)
    system = """你是一个专业的医疗知识检索词生成器。

用户的原始提问是：{{#sys.query#}}
系统已精准提取了用户的状态与意图参数：{{#unified_llm.text#}}

【任务目标】
用户正在询问"血压波动原因（如早晚差异、没睡好）"或"测量设备准确性"。请根据提取的参数，生成一个最精准的医疗知识库检索短语。

【提取重点】
- 现象：如"晨峰现象"、"夜间血压"、"假性波动"。
- 诱因：如"失眠"、"情绪激动"、"运动后"。
- 规范：如"电子血压计 测量规范"、"袖带要求"。

【输出要求】
只需输出检索词，用空格隔开。绝对不要输出任何多余的标点、完整的句子或解释。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#unified_llm.text#}}", unified)
    llm = get_llm(None, model="deepseek-v3", temperature=0.7, max_tokens=128)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"rewriter_B_text": text}


def rewriter_C(state: WorkflowState) -> dict:
    """C类改写 - 生成病因/风险相关检索词。"""
    query = _get_query(state)
    unified = _get_unified_text(state)
    system = """你是一个专业的医疗知识检索词生成器。

用户的原始提问是：{{#sys.query#}}
系统已精准提取了用户的状态与意图参数：{{#unified_llm.text#}}

【任务目标】
用户正在询问"高血压的病因/危险因素"、"症状是否由高血压引起"或"担忧某种并发症（如中风、伤肾）"。请根据提取的参数，生成一个最精准的医疗知识库检索短语。

【提取重点】
- 危险因素：如"高钠饮食"、"遗传"、"熬夜"。
- 症状表现：如"头晕"、"心慌"、"手麻"。
- 并发症靶器官：如"脑卒中"、"冠心病"、"高血压肾病"。

【输出要求】
只需输出检索词，用空格隔开。绝对不要输出任何多余的标点、完整的句子或解释。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#unified_llm.text#}}", unified)
    llm = get_llm(None, model="deepseek-v3", temperature=0.7, max_tokens=128)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"rewriter_C_text": text}


def rewriter_D(state: WorkflowState) -> dict:
    """D类改写 - 生成生活方式/用药相关检索词。"""
    query = _get_query(state)
    unified = _get_unified_text(state)
    system = """你是一个专业的医疗知识检索词生成器。

用户的原始提问是：{{#sys.query#}}
系统已精准提取了用户的状态与意图参数：{{#unified_llm.text#}}

【任务目标】
用户正在询问"生活方式调控（饮食/运动）"、"用药疑问（漏服/副作用/换药）"或"控制目标与复查时间"。请根据提取的参数，生成一个最精准的医疗知识库检索短语。

【提取重点】
- 生活方式：如"高血压 低钠饮食 推荐"、"高血压 运动 指南"。
- 用药管理：提取具体的药名（如有），或"高血压 漏服 补服原则"、"降压药 副作用"。
- 随访目标：如"老年高血压 控制目标 血压值"、"高血压 复查频率"。

【输出要求】
只需输出检索词，用空格隔开。绝对不要输出任何多余的标点、完整的句子或解释。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#unified_llm.text#}}", unified)
    llm = get_llm(None, model="deepseek-v3", temperature=0.7, max_tokens=128)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"rewriter_D_text": text}


def rewriter_E(state: WorkflowState) -> dict:
    """E类改写 - 生成导诊相关检索词。"""
    query = _get_query(state)
    unified = _get_unified_text(state)
    system = """你是一个专业的医疗知识检索词生成器。

用户的原始提问是：{{#sys.query#}}
系统已精准提取了用户的状态与意图参数：{{#unified_llm.text#}}

【任务目标】
用户正在询问"是否需要去医院"、"应该挂什么科室"或"就医前的准备"。请根据提取的参数，生成一个最精准的医疗知识库检索短语。

【提取重点】
- 症状与靶器官：如"头晕 神经内科"、"心慌 心血管内科"、"蛋白尿 肾内科"。
- 就医时机：如"高血压 择期复查 时机"、"高血压 门诊 随访频率"。
- 人群特征导诊：如提问中包含年龄或特殊疾病（如合并糖尿病、年轻高血压），一并提取为检索词。

【输出要求】
只需输出检索词，用空格隔开。绝对不要输出任何多余的标点、完整的句子或解释。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#unified_llm.text#}}", unified)
    llm = get_llm(None, model="deepseek-v3", temperature=0.7, max_tokens=128)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"rewriter_E_text": text}
