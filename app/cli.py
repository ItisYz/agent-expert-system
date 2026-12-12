"""命令行入口：适合没有前端时快速验证 Agent。

示例：
    python -m app.cli ingest --reset
    python -m app.cli ask "P-101 振动 7.8，轴承温度 86℃，怎么处理？"
    python -m app.cli chat
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any
from uuid import uuid4

from app.service import ExpertService


def _configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def _print_result(result: dict[str, Any]) -> None:
    print("\n" + "=" * 68)
    if result.get("status") == "awaiting_approval":
        print("⚠️  高风险操作待审批")
        interrupt = result.get("interrupt") or {}
        print(json.dumps(interrupt.get("actions", []), ensure_ascii=False, indent=2))
        print("=" * 68)
        return

    print(result.get("answer", ""))
    if result.get("report"):
        print("\n--- DiagnosisReport ---")
        print(json.dumps(result["report"], ensure_ascii=False, indent=2))
    if result.get("trace"):
        print("\n--- 工具调用轨迹 ---")
        for item in result["trace"]:
            if item["type"] == "tool_call":
                print(f"→ {item['name']} {json.dumps(item['args'], ensure_ascii=False)}")
            else:
                print(f"← {item['name']} [{item.get('status')}]")
    print("=" * 68)


def _resolve_interrupt(service: ExpertService, result: dict[str, Any], thread_id: str, user_id: str):
    """在 CLI 中询问是否批准，然后恢复执行。"""
    if result.get("status") != "awaiting_approval":
        return result

    answer = input("批准执行该高风险操作？[y/N] ").strip().lower()
    if answer in {"y", "yes", "是"}:
        decisions = [{"type": "approve"}]
    else:
        reason = input("拒绝原因（可留空）：").strip() or "用户拒绝执行该高风险操作"
        decisions = [{"type": "reject", "message": reason}]
    return service.resume(thread_id=thread_id, decisions=decisions, user_id=user_id)


def cmd_ingest(args: argparse.Namespace) -> int:
    service = ExpertService()
    stats = service.kb.ensure_ready(force_reingest=args.reset)
    print("知识库已就绪：")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    service = ExpertService()
    service.bootstrap()
    thread_id = args.thread or uuid4().hex
    message = " ".join(args.message).strip()
    if not message:
        print("消息不能为空", file=sys.stderr)
        return 2

    result = service.chat(message=message, thread_id=thread_id, user_id=args.user)
    _print_result(result)
    if result.get("status") == "awaiting_approval":
        result = _resolve_interrupt(service, result, thread_id, args.user)
        _print_result(result)
    print(f"\nthread_id = {thread_id}（下次可用 --thread 继续）")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    service = ExpertService()
    service.bootstrap()
    thread_id = args.thread or uuid4().hex
    user_id = args.user
    print(f"智维 AI 已就绪。thread_id={thread_id}")
    print("输入 /new 新建会话，/exit 退出。\n")

    while True:
        try:
            message = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not message:
            continue
        if message in {"/exit", "/quit"}:
            return 0
        if message == "/new":
            thread_id = uuid4().hex
            print(f"已新建会话：{thread_id}\n")
            continue

        try:
            result = service.chat(message=message, thread_id=thread_id, user_id=user_id)
            _print_result(result)
            if result.get("status") == "awaiting_approval":
                result = _resolve_interrupt(service, result, thread_id, user_id)
                _print_result(result)
        except Exception as exc:  # CLI 不隐藏错误，方便排查
            print(f"❌ 出错：{exc}", file=sys.stderr)


def cmd_stats(_: argparse.Namespace) -> int:
    service = ExpertService()
    service.bootstrap()
    print(json.dumps(service.health(), ensure_ascii=False, indent=2))
    return 0


def cmd_equipment(_: argparse.Namespace) -> int:
    service = ExpertService()
    print(json.dumps(service.list_equipment(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="智维 AI 工业设备智能运维专家",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="导入/重建 Chroma 知识库")
    ingest.add_argument("--reset", action="store_true", help="删除旧索引后重建")
    ingest.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask", help="单轮提问")
    ask.add_argument("message", nargs="+", help="问题内容")
    ask.add_argument("--thread", default=None, help="复用已有会话 ID")
    ask.add_argument("--user", default="cli-user", help="用户标识")
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="交互式多轮对话（带审批）")
    chat.add_argument("--thread", default=None, help="复用已有会话 ID")
    chat.add_argument("--user", default="cli-user", help="用户标识")
    chat.set_defaults(func=cmd_chat)

    stats = sub.add_parser("stats", help="查看服务与知识库状态")
    stats.set_defaults(func=cmd_stats)

    equipment = sub.add_parser("equipment", help="列出设备")
    equipment.set_defaults(func=cmd_equipment)

    return parser


def main() -> int:
    _configure_stdout()
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
