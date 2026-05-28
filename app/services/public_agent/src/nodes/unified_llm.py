"""M2｜全局意图与参数提取 (V3) - 与 Dify 节点内容一致"""
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.public_agent.src.llm import get_llm
from app.services.public_agent.src.state import WorkflowState


def unified_llm(state: WorkflowState) -> dict:
    """医疗健康数据提取引擎，输出 JSON。"""
    query = (state.get("query") or "").strip()
    system = """你是一个医疗健康数据提取引擎。分析用户输入：{{#sys.query#}}

【规则】
1. 只能输出合法JSON，不要带有 ```json 修饰符。
2. 未提到字段设为 null（数组设为 []）。

【结构】
{
  "metrics_A": {
    "sbp": 收缩压(纯数字, 无则null),
    "dbp": 舒张压(纯数字, 无则null),
    "hr": 心率(纯数字, 无则null)
  },
  "validity_B": {
    "device": 提到的设备(字符串, 无则null),
    "fluctuation_context": 影响波动的场景(字符串数组, 无则[])
  },
  "risk_C": {
    "symptoms": 提到的症状(字符串数组, 无则[]),
    "concerns": 担心的病因或并发症(字符串数组, 无则[])
  },
  "management_D": {
    "medication": 用药疑问(字符串, 无则null),
    "lifestyle": 饮食运动等调控(字符串, 无则null)
  },
 "care_seeking_E": { "hospital_action": 提到的就医意向或动作，如"去医院", "叫救护车", "看急诊", "要不要去看病"(字符串, 无则null), "department": 询问或提及的科室，如"挂什么科", "心内科", "神经内科"(字符串, 无则null) },
  "intents": [
    // 可多选标签：
    // "A": 问指标高低、分级分层、算不算高血压
    // "B": 问设备准不准、早晚/情境波动解释
    // "C": 问为什么会高、症状与血压关联、担忧并发症
    // "D": 问怎么吃药、饮食运动调整、复查随访标准
    // "E": 明确询问是否要急诊、现在去医院、挂什么科
    // "F": 日常问候、闲聊、或与高血压/健康管理完全无关的话题
  ]
}"""
    # Dify 模板中 {{#sys.query#}} 替换为实际 query
    system = system.replace("{{#sys.query#}}", query)
    llm = get_llm(None, model="deepseek-v3", temperature=0.1, max_tokens=2048)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
    text = (r.content or "").strip()
    return {"unified_llm_text": text}
