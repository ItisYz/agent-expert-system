"""短期记忆（LangGraph checkpointer）与长期记忆（Store）的构建。"""

from __future__ import annotations

import sqlite3
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.config import Settings


def build_checkpointer(settings: Settings) -> Any:
    """按配置创建 checkpointer。

    - sqlite: 消息历史写入 data/checkpoints.sqlite3，服务重启后可继续同一 thread；
    - memory: 进程内保存，适合测试。
    """
    if settings.checkpointer == "memory":
        return InMemorySaver()

    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(settings.checkpoint_db),
        check_same_thread=False,
        timeout=30,
    )
    saver = SqliteSaver(connection)
    # 显式建表，避免首次 invoke 时因并发初始化报错。
    if hasattr(saver, "setup"):
        saver.setup()
    return saver


def build_store() -> InMemoryStore:
    """长期记忆 Store。

    生产环境可替换为 PostgresStore / RedisStore / MongoDBStore：
    只需让 create_agent(store=...) 接收同一个 BaseStore 实现即可。
    """
    return InMemoryStore()
