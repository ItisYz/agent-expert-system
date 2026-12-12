"""Agent 可调用的工具集合。

工具设计原则：
1. 读工具（遥测 / 知识库 / 计算）直接执行；
2. 写工具（创建工单）只允许通过可信的 runtime.context 记录操作人，
   并由 HumanInTheLoopMiddleware 在调用前强制人工审批；
3. 所有工具返回 JSON 字符串，便于模型稳定解析，也便于前端展示 trace。
"""

from __future__ import annotations

import ast
import json
import math
import operator
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from langchain.tools import ToolRuntime, tool

from app.config import Settings
from app.knowledge import KnowledgeBase
from app.schemas import ExpertContext
from app.telemetry import TelemetryService

_TICKET_LOCK = threading.Lock()


# ============================================================
#  安全计算器
# ============================================================
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
}


def safe_eval(expression: str) -> float:
    """只允许数字、四则运算、幂运算和少量数学函数，禁止变量/属性/下标。"""
    expression = expression.strip()
    if not expression:
        raise ValueError("表达式不能为空")
    if len(expression) > 200:
        raise ValueError("表达式过长（最多 200 字符）")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"表达式语法错误：{exc.msg}") from exc

    def _eval(node: ast.AST, depth: int = 0) -> float:
        if depth > 20:
            raise ValueError("表达式嵌套过深")
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("只允许数字常量")
            try:
                return float(node.value)
            except OverflowError as exc:
                raise ValueError("数字常量过大") from exc
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left = _eval(node.left, depth + 1)
            right = _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("幂指数绝对值不能超过 12")
            try:
                return float(_ALLOWED_BINOPS[type(node.op)](left, right))
            except ZeroDivisionError as exc:
                raise ValueError("除数不能为 0") from exc
            except OverflowError as exc:
                raise ValueError("计算结果溢出") from exc
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = _eval(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if name not in _ALLOWED_FUNCS or node.keywords:
                raise ValueError(f"不允许的函数或关键字参数：{name}")
            args = [_eval(arg, depth + 1) for arg in node.args]
            try:
                return float(_ALLOWED_FUNCS[name](*args))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"函数 {name} 计算失败：{exc}") from exc
        raise ValueError(f"不支持的表达式节点：{type(node).__name__}")

    result = _eval(tree)
    if not math.isfinite(result):
        raise ValueError("计算结果不是有限数值")
    return result


# ============================================================
#  工具工厂
# ============================================================
def build_tools(kb: KnowledgeBase, telemetry: TelemetryService, settings: Settings):
    """把依赖注入到工具闭包中，并返回工具列表。"""

    @tool
    def search_knowledge_base(query: str, top_k: int = 4) -> str:
        """检索工业设备运维知识库（离心泵、空压机、安全规程、历史案例、备件规范）。

        当需要确认报警阈值、故障机理、标准处置步骤或历史案例时调用。
        返回内容包含 source、title、score、content；最终报告的 evidence.source
        必须使用这里返回的 source，quote 必须来自 content 原文。

        Args:
            query: 检索关键词或自然语言问题，例如“离心泵振动 7.8 轴承温度 86”。
            top_k: 返回条数，1-8，默认 4。
        """
        k = max(1, min(int(top_k), 8))
        return kb.export_hits(query, top_k=k)

    @tool
    def get_equipment_telemetry(equipment_id: str) -> str:
        """读取指定设备的实时传感器数据、阈值判定、维护历史。

        在给出诊断前应先调用此工具，不要凭空假设温度、振动、压力等数值。

        Args:
            equipment_id: 设备编号，例如 P-101、C-201、F-301。
        """
        try:
            return telemetry.to_json(equipment_id)
        except ValueError as exc:
            return json.dumps(
                {"error": str(exc), "available": telemetry.list_equipment()},
                ensure_ascii=False,
                indent=2,
            )

    @tool
    def list_available_equipment() -> str:
        """列出当前接入遥测系统的所有设备及其总体健康等级。"""
        return json.dumps(telemetry.list_equipment(), ensure_ascii=False, indent=2)

    @tool
    def engineering_calculator(expression: str) -> str:
        """执行安全的工程计算，例如温升、功率、流量换算、轴承寿命系数。

        支持 + - * / // % **、sqrt/log/log10/exp/abs/min/max/round。
        不允许变量、赋值或任意 Python 代码。

        Args:
            expression: 数学表达式，例如 "sqrt(7.8**2 + 86**2)" 或 "120*0.85"。
        """
        try:
            value = safe_eval(expression)
            if value.is_integer() and abs(value) < 1e15:
                rendered = str(int(value))
            else:
                rendered = f"{value:.6g}"
            return json.dumps(
                {"expression": expression, "result": value, "rendered": rendered},
                ensure_ascii=False,
            )
        except ValueError as exc:
            return json.dumps(
                {"expression": expression, "error": str(exc)},
                ensure_ascii=False,
            )

    @tool
    def create_maintenance_ticket(
        equipment_id: str,
        severity: Literal["P1", "P2", "P3", "P4"],
        summary: str,
        actions: list[str],
        runtime: ToolRuntime[ExpertContext],
    ) -> str:
        """创建检修工单（高风险写操作，执行前会暂停并等待人工审批）。

        仅当风险等级为“高/紧急”、需要现场处置或停机时调用。
        P1=立即停机/抢修，P2=24小时内，P3=计划检修，P4=观察项。
        调用后系统会向审批人展示参数；不要假设工单一定已创建。

        Args:
            equipment_id: 设备编号。
            severity: 工单等级 P1/P2/P3/P4。
            summary: 一句话故障描述与风险结论。
            actions: 建议的现场处置动作列表。
        """
        user_id = runtime.context.user_id if runtime.context else "unknown"
        if not actions:
            raise ValueError("工单至少需要一条处置动作")

        now = datetime.now(UTC)
        ticket_id = f"WO-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"
        record = {
            "ticket_id": ticket_id,
            "equipment_id": equipment_id.strip().upper(),
            "severity": severity,
            "summary": summary.strip(),
            "actions": [item.strip() for item in actions if item.strip()],
            "requested_by": user_id,
            "status": "已受理",
            "created_at": now.isoformat(),
            "approval": "human_approved",
        }

        ticket_path: Path = settings.ticket_file
        ticket_path.parent.mkdir(parents=True, exist_ok=True)
        with _TICKET_LOCK:
            with ticket_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        return json.dumps(
            {
                "ok": True,
                "message": "工单已创建并进入检修队列",
                "ticket": record,
            },
            ensure_ascii=False,
            indent=2,
        )

    @tool
    def remember_preference(
        key: str,
        value: str,
        runtime: ToolRuntime[ExpertContext],
    ) -> str:
        """把用户长期偏好写入长期记忆（跨会话保留，需配置持久化 Store）。

        适合记录“关注振动指标”“报告用表格”“只通知 P1”等稳定偏好，
        不要记录一次性传感器读数或工单内容。

        Args:
            key: 偏好键，例如 report_style、focus_metric。
            value: 偏好值，例如 concise、vibration。
        """
        if runtime.store is None:
            return "长期记忆 Store 未启用。"
        user_id = runtime.context.user_id if runtime.context else "anonymous"
        runtime.store.put(
            ("preferences", user_id),
            key,
            {"value": value, "updated_at": datetime.now(UTC).isoformat()},
        )
        return f"已记住偏好：{key} = {value}"

    @tool
    def recall_preferences(runtime: ToolRuntime[ExpertContext]) -> str:
        """读取当前用户的长期偏好，用于调整报告风格或关注指标。"""
        if runtime.store is None:
            return "长期记忆 Store 未启用。"
        user_id = runtime.context.user_id if runtime.context else "anonymous"
        items = runtime.store.search(("preferences", user_id), limit=20)
        preferences = {
            item.key: (item.value or {}).get("value", item.value)
            for item in items
        }
        return json.dumps(preferences, ensure_ascii=False, indent=2)

    return [
        search_knowledge_base,
        get_equipment_telemetry,
        list_available_equipment,
        engineering_calculator,
        create_maintenance_ticket,
        remember_preference,
        recall_preferences,
    ]
