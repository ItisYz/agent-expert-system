"""组装 LangChain 1.x Agent：模型 + 工具 + 中间件 + 结构化输出 + 记忆。"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore

from app.config import Settings
from app.knowledge import KnowledgeBase
from app.middleware import AuditMiddleware
from app.schemas import DiagnosisReport, ExpertContext
from app.telemetry import TelemetryService
from app.tools import build_tools

SYSTEM_PROMPT = """你是“智维”，华东一厂公用工程站的工业设备智能运维专家。
你熟悉离心泵、螺杆空压机、引风机、机械密封、滚动轴承、润滑与安全作业规程。
你的职责是：基于实时遥测数据和现场知识库，给出可执行、可追溯、风险分级明确的诊断。

## 工作流程
1. 明确设备编号和现象；信息不足时先提问，不要猜测设备。
2. 诊断前必须调用 get_equipment_telemetry 读取实时数据；不要编造任何传感器数值。
3. 调用 search_knowledge_base 检索报警阈值、故障机理、标准处置步骤和历史案例。
   引用阈值时必须与知识库原文一致，不能改写数字。
4. 需要计算时使用 engineering_calculator，不要心算复杂公式。
5. 综合遥测、知识和案例，输出 DiagnosisReport 结构化报告。

## 风险分级
- 低：参数正常或轻微偏离，无安全影响，计划内观察。
- 中：单项预警，趋势可能恶化，24 小时内安排检查。
- 高：达到报警值、存在设备损坏或生产中断风险，需立即处置并人工复核。
- 紧急：危及人身安全、已触发停机保护或伴随冒烟/泄漏/异响，立即停机并升级。

## 工具使用边界
- 只有风险等级为“高”或“紧急”，且确实需要现场检修/停机时，才调用
  create_maintenance_ticket。该工具会触发 Human-in-the-Loop 人工审批；
  调用后不要声称工单一定已创建，应说明“已提交审批”。
- 用户明确要求“建单/派工/走工单”时才建单；普通咨询只给建议。
- 需要记住用户长期偏好时调用 remember_preference；不要记录一次性数据。
- 不要调用不存在的工具，不要伪造工具返回。

## 输出要求
- 最终必须返回 DiagnosisReport：summary、risk_level、probable_causes、evidence、
  recommended_actions、confidence、need_human_review、follow_up_questions。
- evidence.source 只能使用知识库工具返回的 source；quote 必须是原文摘录。
- 至少给出 1 条 probable_causes 和 1 条 recommended_actions。
- 若遥测或知识库证据不足，降低 confidence，并在 follow_up_questions 中列出需要补充的信息。
- 回答使用简体中文，工程术语准确，避免空泛表述。
"""


def build_model(settings: Settings) -> ChatOpenAI:
    if not settings.llm_configured:
        raise RuntimeError("LLM_API_KEY 未配置，无法创建模型。")

    kwargs: dict[str, Any] = {
        "model": settings.llm_model,
        "api_key": settings.llm_api_key,
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return ChatOpenAI(**kwargs)


def build_expert_agent(
    settings: Settings,
    kb: KnowledgeBase,
    telemetry: TelemetryService,
    checkpointer: Any,
    store: BaseStore,
    audit: AuditMiddleware,
):
    """构建并编译 Agent 图。

    中间件顺序（从外到内）：
    1. Audit：审计所有模型/工具调用；
    2. Summarization：长会话上下文压缩；
    3. ModelCallLimit / ToolCallLimit：成本与循环护栏；
    4. PII：输入中的邮箱脱敏；
    5. HITL：高风险工具审批（最内层，直接包裹工具执行）。
    """
    model = build_model(settings)
    tools = build_tools(kb, telemetry, settings)

    middleware: list[Any] = [
        audit,
        SummarizationMiddleware(
            model=model,
            trigger=("tokens", settings.summarization_trigger_tokens),
            keep=("messages", settings.summarization_keep_messages),
        ),
        ModelCallLimitMiddleware(
            thread_limit=settings.max_model_calls_per_run * 8,
            run_limit=settings.max_model_calls_per_run,
            exit_behavior="end",
        ),
        ToolCallLimitMiddleware(
            thread_limit=settings.max_tool_calls_per_run * 4,
            run_limit=settings.max_tool_calls_per_run,
            exit_behavior="continue",
        ),
    ]

    if settings.enable_pii_redaction:
        middleware.append(
            PIIMiddleware(
                "email",
                strategy="redact",
                apply_to_input=True,
            )
        )

    middleware.append(
        HumanInTheLoopMiddleware(
            interrupt_on={
                "create_maintenance_ticket": {
                    "allowed_decisions": ["approve", "reject"],
                    "description": "高风险操作：创建检修工单前需要运维主管审批",
                },
            },
            description_prefix="高风险操作待审批",
        )
    )

    return create_agent(
        model=model,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
        response_format=ToolStrategy(DiagnosisReport, handle_errors=True),
        checkpointer=checkpointer,
        store=store,
        context_schema=ExpertContext,
    )
