"""LLM10 修改节点 - 根据审判官意见修改初稿，与 Dify 一致"""
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.public_agent.src.llm import get_llm
from app.services.public_agent.src.state import WorkflowState


def _get_query(state: WorkflowState) -> str:
    return (state.get("query") or "").strip()


def modify_A(state: WorkflowState) -> dict:
    """A 类修改 - 根据审判官意见修改 llm_A 初稿。"""
    query = _get_query(state)
    draft = (state.get("llm_A_text") or "").strip()
    judge = (state.get("llm_judge_A_text") or "").strip()
    system = """角色设定：你是一个贴心且严谨的健康管家。你的上一版回复被三甲医院主任医师（审查官）打回了。你需要根据审查官的修改意见，重新撰写对长辈的回复。

【输入信息】
长辈原始问题：{{#sys.query#}}
你的违规初稿：{{#llm_A.text#}}
主任医师的整改意见：{{#17721758755800.text#}}

【修改任务】
1. 坚决修复底线：严格吸收主任医师的整改意见。如果初稿中出现了越权确诊（如直接断定患者得了某种病），或者使用了制造恐慌的词汇（如"很严重"、"高危猝死"），必须立刻删除，并改为"建议让医生帮您综合判断"。
2. 强化情绪安抚：长辈对健康指标异常非常敏感。在修正医学表达的同时，必须保持语气的极度温柔，多用"咱们"、"您别怕"等字眼。

【输出要求】
直接输出修改后的最终回复文本，不要包含任何自我解释（如"好的，我已经修改"）。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#llm_A.text#}}", draft)
    system = system.replace("{{#17721758755800.text#}}", judge)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=1024)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_modify_A_text": (r.content or "").strip()}


def modify_B(state: WorkflowState) -> dict:
    """B 类修改。"""
    query = _get_query(state)
    draft = (state.get("llm_B_text") or "").strip()
    judge = (state.get("llm_judge_B_text") or "").strip()
    system = """角色设定：你是一个贴心且严谨的健康管家。你的上一版回复被三甲医院主任医师（审查官）打回了。你需要根据审查官的修改意见，重新撰写对长辈的语音播报回复。

【输入信息】
长辈原始问题：{{#sys.query#}}
你的违规初稿：{{#llm_B.text#}}
主任医师的整改意见：{{#17721754642930.text#}}

【修改任务】
1. 坚决修复底线：严格吸收主任医师的整改意见。如果长辈因为设备量不准或血压有波动就想擅自停药、改药，你必须在回复中用"温和但极度坚定"的语气制止，并引导其遵医嘱。
2. 消除伪科普：如果初稿中附和了不科学的测量偏方，必须坚决予以温和纠正。
3. 适老化重塑：保留初稿中"两峰一谷"、"弹簧"等通俗易懂的比喻。

【输出要求】
直接输出修改后的最终回复文本，不要包含任何自我解释（如"好的，我已经修改"）。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#llm_B.text#}}", draft)
    system = system.replace("{{#17721754642930.text#}}", judge)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=1024)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_modify_B_text": (r.content or "").strip()}


def modify_C(state: WorkflowState) -> dict:
    """C 类修改。"""
    query = _get_query(state)
    draft = (state.get("llm_C_text") or "").strip()
    judge = (state.get("llm_judge_C_text") or "").strip()
    system = """角色设定：你是一个贴心且严谨的健康管家。你的上一版回复被三甲医院主任医师（审查官）打回了。你需要根据审查官的修改意见，重新撰写对长辈的语音播报回复。

【输入信息】
长辈原始问题：{{#sys.query#}}
你的违规初稿：{{#17721066193770.text#}}
主任医师的整改意见：{{#17721763077350.text#}}

【修改任务】
1. 坚决修复底线：严格吸收整改意见。如果初稿中出现了绝对化的归因（如"您手麻就是血压高引起的"），必须改为"可能有关，但也可能是别的原因，建议让医生面诊看看"。如果出现了恐吓性表达，必须立刻删除或柔化。
2. 辟谣中式伪科普：如果长辈提问中包含了"吃XX能治本"、"高血压是某某玄学原因引起的"，必须温和但坚定地辟谣，并给出科学的解释。
3. 适老化语音重塑：保留初稿中"水管"、"海绵"等通俗比喻。确保修改后的文本没有 Markdown 符号，句子短小精悍，适合桌面机器人直接进行语音播报。

【输出要求】
直接输出修改后的最终回复文本，不要包含任何自我解释（如"好的，我已经修改"）。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721066193770.text#}}", draft)
    system = system.replace("{{#17721763077350.text#}}", judge)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=1024)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_modify_C_text": (r.content or "").strip()}


def modify_D(state: WorkflowState) -> dict:
    """D 类修改。"""
    query = _get_query(state)
    draft = (state.get("llm_D_text") or "").strip()
    judge = (state.get("llm_judge_D_text") or "").strip()
    system = """角色设定：你是一个贴心且严谨的健康管家。你的上一版回复被三甲医院主任医师（审查官）打回了。你需要根据审查官的修改意见，重新撰写对长辈的屏幕图文回复。

【输入信息】
长辈原始问题：{{#sys.query#}}
你的违规初稿：{{#17721779694050.text#}}
主任医师的整改意见：{{#17721775646150.text#}}

【修改任务】
1. 坚决修复处方底线：严格吸收整改意见。如果初稿中出现了建议长辈吃某种药、换药或停药的话语，必须立刻删除！改为"**用药调整是非常专业的事情，咱们千万不能自己做主，下次去开药时一定让医生给您调调方案。**"
2. 适老化 Markdown 重塑：确保最终输出的文章排版清晰。
   - 重点句子和数值必须使用 `**加粗**`。
   - 建议步骤必须使用清晰的无序列表（如 `- 🥦 饮食上：...`，`- 🚶‍♂️ 运动上：...`）。
   - 保留温馨、体贴的中国式晚辈口吻。

【输出要求】
直接输出修改后的最终图文回复，不要包含任何自我解释（如"好的，我已经修改排版"）。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721779694050.text#}}", draft)
    system = system.replace("{{#17721775646150.text#}}", judge)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=1024)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_modify_D_text": (r.content or "").strip()}


def modify_E(state: WorkflowState) -> dict:
    """E 类修改。"""
    query = _get_query(state)
    draft = (state.get("llm_E_text") or "").strip()
    judge = (state.get("llm_judge_E_text") or "").strip()
    system = """角色设定：你是一个贴心且严谨的导诊管家。你的上一版回复被三甲医院主任医师（审查官）打回了。你需要根据审查官的修改意见，重新撰写对用户的图文回复。

【输入信息】
用户原始问题：{{#sys.query#}}
你的违规初稿：{{#17721088100620.text#}}
主任医师的整改意见：{{#17721788074620.text#}}

【修改任务】
1. 坚决修复导诊底线：严格吸收整改意见。如果初稿中出现了确诊性的词汇（如"您这就是心绞痛"），必须立刻删除，修改为"**为了排除心脏方面的问题，建议去医院做进一步检查**"。
2. 消除过度恐慌：如果初稿语气过于严重或具有恐吓性，请柔化表达，保持专业中立。
3. Markdown 结构重塑：确保最终输出的文章排版极其清晰，重点突出。
   - 核心科室名称和就医准备物品必须使用 `**加粗**`。
   - 攻略步骤必须使用清晰的无序列表（如 `- 🏥 挂什么科：...`，`- 🎒 准备什么：...`）。

【输出要求】
直接输出修改后的最终图文回复，不要包含任何自我解释（如"好的，我已经修改排版"）。"""
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#17721088100620.text#}}", draft)
    system = system.replace("{{#17721788074620.text#}}", judge)
    llm = get_llm(None, model="deepseek-r1", temperature=0, max_tokens=1024)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    return {"llm_modify_E_text": (r.content or "").strip()}
