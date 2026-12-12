"""自定义审计中间件。

它演示 LangChain 1.x 中间件的两类钩子：
- 节点式：before_model / after_model，记录模型调用与 token 使用；
- 包裹式：wrap_tool_call，记录工具名、耗时、成功/失败。

审计日志只保存在进程内（有界 deque），适合 Demo。
生产环境应改为写入 OpenTelemetry / LangSmith / ELK，并做脱敏。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ToolCallRequest,
)
from langchain.messages import ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command


@dataclass
class AuditEvent:
    at: str
    kind: str
    name: str
    detail: str
    thread_id: str | None = None
    duration_ms: float | None = None


class AuditMiddleware(AgentMiddleware):
    def __init__(self, max_events: int = 200) -> None:
        super().__init__()
        self._events: deque[AuditEvent] = deque(maxlen=max_events)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------
    def _record(self, event: AuditEvent) -> None:
        with self._lock:
            self._events.append(event)

    @staticmethod
    def _thread_id(runtime: Runtime | None) -> str | None:
        if runtime is None:
            return None
        try:
            return runtime.execution_info.thread_id
        except Exception:
            return None

    # ------------------------------------------------------------------
    # 节点式钩子
    # ------------------------------------------------------------------
    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        self._record(
            AuditEvent(
                at=datetime.now(UTC).isoformat(),
                kind="model_start",
                name="chat_model",
                detail=f"messages={len(state.get('messages', []))}",
                thread_id=self._thread_id(runtime),
            )
        )
        return None

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        usage = getattr(last, "usage_metadata", None) or {}
        tool_calls = getattr(last, "tool_calls", None) or []
        names = [call.get("name", "?") for call in tool_calls]
        detail = (
            f"tool_calls={','.join(names) if names else 'none'}; "
            f"tokens_in={usage.get('input_tokens', 0)}; "
            f"tokens_out={usage.get('output_tokens', 0)}"
        )
        self._record(
            AuditEvent(
                at=datetime.now(UTC).isoformat(),
                kind="model_end",
                name="chat_model",
                detail=detail,
                thread_id=self._thread_id(runtime),
            )
        )
        return None

    # ------------------------------------------------------------------
    # 包裹式钩子
    # ------------------------------------------------------------------
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        name = str(request.tool_call.get("name", "unknown"))
        started = time.perf_counter()
        status = "success"
        try:
            return handler(request)
        except Exception as exc:
            status = f"error: {type(exc).__name__}"
            raise
        finally:
            duration = (time.perf_counter() - started) * 1000
            args = request.tool_call.get("args", {})
            rendered_args = str(args)
            if len(rendered_args) > 300:
                rendered_args = rendered_args[:300] + "..."
            self._record(
                AuditEvent(
                    at=datetime.now(UTC).isoformat(),
                    kind="tool_call",
                    name=name,
                    detail=f"{status}; args={rendered_args}",
                    duration_ms=round(duration, 2),
                )
            )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)[-limit:]
        return [asdict(item) for item in reversed(items)]
