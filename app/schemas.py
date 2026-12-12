"""Pydantic 数据契约：结构化诊断结果 + API 请求/响应模型。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

RiskLevel = Literal["低", "中", "高", "紧急"]
Priority = Literal["立即", "24小时内", "计划内"]
Likelihood = Literal["高", "中", "低"]


# ============================================================
#  请求上下文（注入到 ToolRuntime.context）
# ============================================================
@dataclass(frozen=True)
class ExpertContext:
    """一次 Agent 调用的不可变上下文。

    注意：user_id 来自服务端调用方，而不是模型生成的工具参数，
    因此工单/长期记忆都绑定在可信身份上。
    """

    user_id: str
    thread_id: str


# ============================================================
#  结构化输出 Schema
# ============================================================
class ProbableCause(BaseModel):
    """一个可能的故障原因。"""

    cause: str = Field(description="故障原因，例如“联轴器对中不良”")
    likelihood: Likelihood = Field(description="可能性：高 / 中 / 低")
    rationale: str = Field(description="结合传感器数据或知识库给出的判断依据")


class EvidenceItem(BaseModel):
    """知识库证据，必须来自 search_knowledge_base 的检索结果。"""

    source: str = Field(description="来源文件名，例如 01_离心泵运维手册.md")
    quote: str = Field(description="原文摘录，不要改写关键阈值")


class RecommendedAction(BaseModel):
    """处置建议。"""

    action: str = Field(description="具体、可执行的处置动作")
    priority: Priority = Field(description="执行优先级：立即 / 24小时内 / 计划内")
    expected_effect: str = Field(description="执行后预期改善的指标或效果")


class DiagnosisReport(BaseModel):
    """设备诊断报告：Agent 最终必须返回的结构化结果。"""

    equipment_id: str | None = Field(
        default=None,
        description="设备编号，例如 P-101；无法确定时填 null",
    )
    summary: str = Field(description="一句话结论，包含风险等级和核心异常")
    risk_level: RiskLevel = Field(description="风险等级：低 / 中 / 高 / 紧急")
    probable_causes: list[ProbableCause] = Field(
        description="按可能性排序的故障原因，至少 1 条",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="知识库证据；没有检索到证据时返回空列表",
    )
    recommended_actions: list[RecommendedAction] = Field(
        description="按优先级排序的处置动作，至少 1 条",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="置信度 0-1；传感器或知识库信息不足时应降低",
    )
    need_human_review: bool = Field(
        description="是否需要工程师复核；高风险或证据冲突时必须为 true",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="需要补充的信息或现场确认项",
    )


# ============================================================
#  API 请求 / 响应
# ============================================================
class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000, description="用户输入")
    thread_id: str = Field(
        default_factory=lambda: uuid4().hex,
        description="会话 ID；同一 ID 共享短期记忆",
    )
    user_id: str = Field(default="demo-user", max_length=80, description="可信用户标识")


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["approve", "edit", "reject", "respond"] = Field(
        description="approve=批准执行；reject=拒绝；edit=修改参数；respond=人工直接回复"
    )
    message: str | None = Field(default=None, max_length=2000, description="拒绝/回复原因")
    edited_action: dict[str, Any] | None = Field(
        default=None,
        description="type=edit 时提供，例如 {'name': 'create_maintenance_ticket', 'args': {...}}",
    )


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str
    user_id: str = "demo-user"
    decisions: list[ApprovalDecision] = Field(min_length=1, max_length=8)


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=8)


class KnowledgeUploadRequest(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    content: str = Field(min_length=20, max_length=200_000)
    source: str | None = Field(default=None, max_length=160)


class TicketRecord(BaseModel):
    ticket_id: str
    equipment_id: str
    severity: Literal["P1", "P2", "P3", "P4"]
    summary: str
    actions: list[str]
    requested_by: str
    status: str = "待审批"
    created_at: datetime
