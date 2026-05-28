"""用户画像数据模型 - 用于 LLM 结构化输出与持久化"""
from typing import List, Optional

from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    """用户画像：动态演进，随对话补充"""

    user_id: str
    age: Optional[int] = None
    comorbidities: List[str] = Field(
        default_factory=list,
        description="共病史，如糖尿病、痛风等",
    )
    current_medications: List[str] = Field(
        default_factory=list,
        description="当前服用的降压药名称",
    )
    diet_tags: List[str] = Field(
        default_factory=list,
        description="饮食习惯标签",
    )
    lifestyle_tags: List[str] = Field(
        default_factory=list,
        description="作息与压力标签",
    )
    health_anxiety: str = Field(
        default="Medium",
        description="健康焦虑度：High/Medium/Low",
    )
    pseudoscience_prone: bool = Field(
        default=False,
        description="是否容易轻信偏方",
    )

    def to_context_str(self) -> str:
        """转为可注入 Prompt 的上下文描述"""
        parts = []
        if self.age:
            parts.append(f"约 {self.age} 岁")
        if self.comorbidities:
            parts.append(f"共病史：{', '.join(self.comorbidities)}")
        if self.current_medications:
            parts.append(f"当前用药：{', '.join(self.current_medications)}")
        if self.diet_tags:
            parts.append(f"饮食：{', '.join(self.diet_tags)}")
        if self.lifestyle_tags:
            parts.append(f"作息/压力：{', '.join(self.lifestyle_tags)}")
        if self.health_anxiety:
            anxiety_desc = {"High": "非常焦虑", "Medium": "中等焦虑", "Low": "焦虑较轻"}
            parts.append(f"健康焦虑度：{anxiety_desc.get(self.health_anxiety, self.health_anxiety)}")
        if self.pseudoscience_prone:
            parts.append("易轻信偏方，需温和辟谣")

        if not parts:
            return "暂无画像信息"
        return "；".join(parts)


class ProfileUpdate(BaseModel):
    """单轮对话提取的画像更新（仅包含有变化的字段）"""

    age: Optional[int] = None
    comorbidities: List[str] = Field(default_factory=list)
    current_medications: List[str] = Field(default_factory=list)
    diet_tags: List[str] = Field(default_factory=list)
    lifestyle_tags: List[str] = Field(default_factory=list)
    health_anxiety: Optional[str] = None
    pseudoscience_prone: Optional[bool] = None
