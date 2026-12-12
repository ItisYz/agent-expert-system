"""业务服务层：把 Agent、知识库、遥测、审批和会话历史组合成可被 API/CLI 调用的能力。"""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel

from app.agent import build_expert_agent
from app.config import Settings, get_settings
from app.knowledge import KnowledgeBase
from app.memory import build_checkpointer, build_store
from app.middleware import AuditMiddleware
from app.schemas import ApprovalDecision, ExpertContext
from app.telemetry import TelemetryService

_THREAD_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_USER_RE = re.compile(r"^[\w.@-]{1,80}$", re.UNICODE)


class LLMNotConfiguredError(RuntimeError):
    """未配置模型 Key 时抛出，由 API 转换为 503。"""


class ExpertService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_dirs()

        self.kb = KnowledgeBase(self.settings)
        self.telemetry = TelemetryService(self.settings)
        self.audit = AuditMiddleware()

        self._agent: Any | None = None
        self._checkpointer: Any | None = None
        self._store: Any | None = None
        self._agent_lock = threading.Lock()
        self._bootstrap_lock = threading.Lock()
        self._bootstrapped = False

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def bootstrap(self) -> None:
        """启动时准备 Chroma 索引；模型则在第一次对话时懒加载。"""
        if self._bootstrapped:
            return
        with self._bootstrap_lock:
            if self._bootstrapped:
                return
            self.kb.ensure_ready()
            self._bootstrapped = True

    def ensure_agent(self):
        if self._agent is not None:
            return self._agent
        if not self.settings.llm_configured:
            raise LLMNotConfiguredError(
                "未配置 LLM_API_KEY。请复制 .env.example 为 .env，填入 DeepSeek/OpenAI Key，"
                "或使用本地 Ollama 的 OpenAI 兼容地址。"
            )

        with self._agent_lock:
            if self._agent is not None:
                return self._agent
            self.bootstrap()
            self._checkpointer = build_checkpointer(self.settings)
            self._store = build_store()
            self._agent = build_expert_agent(
                settings=self.settings,
                kb=self.kb,
                telemetry=self.telemetry,
                checkpointer=self._checkpointer,
                store=self._store,
                audit=self.audit,
            )
            return self._agent

    # ------------------------------------------------------------------
    # 对话
    # ------------------------------------------------------------------
    def chat(self, message: str, thread_id: str, user_id: str = "demo-user") -> dict[str, Any]:
        agent = self.ensure_agent()
        message = message.strip()
        if not message:
            raise ValueError("消息不能为空")
        thread_id = self._validate_thread_id(thread_id)
        user_id = self._validate_user_id(user_id)

        config = self._config(thread_id)
        context = ExpertContext(user_id=user_id, thread_id=thread_id)
        result = agent.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
            context=context,
        )
        return self._serialize_result(result, thread_id)

    def resume(
        self,
        thread_id: str,
        decisions: list[ApprovalDecision | dict[str, Any]],
        user_id: str = "demo-user",
    ) -> dict[str, Any]:
        agent = self.ensure_agent()
        thread_id = self._validate_thread_id(thread_id)
        user_id = self._validate_user_id(user_id)
        if not decisions:
            raise ValueError("decisions 不能为空")

        normalized = [
            decision.model_dump(exclude_none=True)
            if isinstance(decision, BaseModel)
            else dict(decision)
            for decision in decisions
        ]
        config = self._config(thread_id)
        context = ExpertContext(user_id=user_id, thread_id=thread_id)
        result = agent.invoke(
            Command(resume={"decisions": normalized}),
            config=config,
            context=context,
        )
        return self._serialize_result(result, thread_id)

    # ------------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------------
    def _serialize_result(self, result: Any, thread_id: str) -> dict[str, Any]:
        values = self._values(result)
        messages = values.get("messages", []) or []
        current = self._current_turn_messages(messages)
        trace = self._trace(current)

        interrupts = self._interrupts(result)
        if interrupts:
            actions: list[dict[str, Any]] = []
            first_id: str | None = None
            for interrupt in interrupts:
                if first_id is None:
                    raw_id = getattr(interrupt, "id", None)
                    first_id = str(raw_id) if raw_id is not None else None
                payload = getattr(interrupt, "value", interrupt)
                if not isinstance(payload, dict):
                    continue
                requests = payload.get("action_requests", []) or []
                configs = payload.get("review_configs", []) or []
                by_index = {
                    str(item.get("action_name")): item
                    for item in configs
                    if isinstance(item, dict)
                }
                for request in requests:
                    if not isinstance(request, dict):
                        continue
                    name = str(request.get("name", "unknown"))
                    review = by_index.get(name, {})
                    actions.append(
                        {
                            "name": name,
                            "args": request.get("args", {}),
                            "description": request.get("description", ""),
                            "allowed_decisions": review.get(
                                "allowed_decisions", ["approve", "reject"]
                            ),
                        }
                    )
            return {
                "status": "awaiting_approval",
                "thread_id": thread_id,
                "answer": "已生成高风险操作草稿，等待人工审批后执行。",
                "report": None,
                "interrupt": {"id": first_id, "actions": actions},
                "trace": trace,
            }

        report = values.get("structured_response")
        report_data = self._dump_model(report)
        answer = self._last_ai_text(current)
        if not answer and report_data:
            answer = str(report_data.get("summary", ""))
        if not answer:
            answer = "本轮没有生成文本回复，请补充设备编号或现场现象后重试。"

        return {
            "status": "completed",
            "thread_id": thread_id,
            "answer": answer,
            "report": report_data,
            "interrupt": None,
            "trace": trace,
        }

    @staticmethod
    def _values(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            value = getattr(result, "value", None)
            if isinstance(value, dict):
                return value
        if isinstance(result, dict):
            return result
        return {}

    @staticmethod
    def _interrupts(result: Any) -> list[Any]:
        if not isinstance(result, dict):
            interrupts = getattr(result, "interrupts", None)
            if interrupts:
                return list(interrupts)
        if isinstance(result, dict):
            raw = result.get("__interrupt__") or result.get("interrupts")
            if raw:
                return list(raw)
        return []

    @staticmethod
    def _dump_model(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, BaseModel):
            return json.loads(value.model_dump_json())
        if isinstance(value, dict):
            return value
        return None

    @staticmethod
    def _content_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    text = block.get("text")
                    if text:
                        parts.append(str(text))
                else:
                    text = getattr(block, "text", None)
                    if text:
                        parts.append(str(text))
            return "\n".join(parts)
        return str(content or "")

    @classmethod
    def _last_ai_text(cls, messages: list[Any]) -> str:
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                text = cls._content_text(message.content).strip()
                if text:
                    return text
        return ""

    @staticmethod
    def _current_turn_messages(messages: list[Any]) -> list[Any]:
        last_human = -1
        for index, message in enumerate(messages):
            if isinstance(message, HumanMessage):
                last_human = index
        return messages[last_human:] if last_human >= 0 else messages

    @classmethod
    def _trace(cls, messages: list[Any]) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls or []:
                    name = str(call.get("name", "unknown"))
                    if name == "DiagnosisReport":
                        continue
                    trace.append(
                        {
                            "type": "tool_call",
                            "name": name,
                            "args": call.get("args", {}),
                        }
                    )
            elif isinstance(message, ToolMessage):
                content = cls._content_text(message.content)
                if len(content) > 1200:
                    content = content[:1200] + "\n...[已截断]"
                trace.append(
                    {
                        "type": "tool_result",
                        "name": message.name or "tool",
                        "content": content,
                        "status": "error" if message.status == "error" else "success",
                    }
                )
        return trace

    # ------------------------------------------------------------------
    # 历史 / 状态
    # ------------------------------------------------------------------
    def history(self, thread_id: str) -> dict[str, Any]:
        agent = self.ensure_agent()
        thread_id = self._validate_thread_id(thread_id)
        snapshot = agent.get_state(self._config(thread_id))
        values = getattr(snapshot, "values", {}) or {}
        messages = values.get("messages", []) or []

        rendered: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, HumanMessage):
                text = self._content_text(message.content).strip()
                if text:
                    rendered.append({"role": "user", "content": text})
            elif isinstance(message, AIMessage):
                text = self._content_text(message.content).strip()
                if text:
                    rendered.append({"role": "assistant", "content": text})

        report = self._dump_model(values.get("structured_response"))
        if report and rendered:
            for item in reversed(rendered):
                if item["role"] == "assistant":
                    item["report"] = report
                    break

        return {
            "thread_id": thread_id,
            "messages": rendered,
            "report": report,
        }

    def health(self) -> dict[str, Any]:
        try:
            stats = self.kb.stats()
        except Exception as exc:
            stats = {"chunks": 0, "documents": 0, "error": str(exc)}
        return {
            "status": "ok",
            "app": self.settings.app_name,
            "env": self.settings.app_env,
            "server_time": datetime.now(UTC).isoformat(),
            "llm": {
                "configured": self.settings.llm_configured,
                "model": self.settings.llm_model,
                "base_url": self.settings.llm_base_url,
                "temperature": self.settings.llm_temperature,
            },
            "knowledge": stats,
            "checkpointer": self.settings.checkpointer,
            "site": self.telemetry.site_info(),
            "features": {
                "structured_output": "ToolStrategy(DiagnosisReport)",
                "human_in_the_loop": True,
                "long_term_memory": True,
                "pii_redaction": self.settings.enable_pii_redaction,
            },
        }

    def stats(self) -> dict[str, Any]:
        return self.kb.stats()

    def search_knowledge(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        return [hit.as_dict() for hit in self.kb.search(query, top_k=top_k)]

    def add_knowledge(self, title: str, content: str, source: str | None = None) -> dict[str, Any]:
        return self.kb.add_text(title=title, content=content, source=source)

    def list_equipment(self) -> list[dict[str, Any]]:
        return self.telemetry.list_equipment()

    def get_equipment(self, equipment_id: str) -> dict[str, Any]:
        return self.telemetry.get(equipment_id)

    def recent_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.audit.recent(limit=limit)

    # ------------------------------------------------------------------
    # 校验 / 工具
    # ------------------------------------------------------------------
    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 40,
        }

    @staticmethod
    def _validate_thread_id(thread_id: str) -> str:
        thread_id = (thread_id or "").strip()
        if not _THREAD_RE.fullmatch(thread_id):
            raise ValueError("thread_id 只能包含字母、数字、下划线、点、短横线，最长 80 字符")
        return thread_id

    @staticmethod
    def _validate_user_id(user_id: str) -> str:
        user_id = (user_id or "").strip()
        if not _USER_RE.fullmatch(user_id):
            raise ValueError("user_id 格式不合法")
        return user_id


# 供 CLI / 脚本直接使用
def create_service() -> ExpertService:
    service = ExpertService()
    service.bootstrap()
    return service
