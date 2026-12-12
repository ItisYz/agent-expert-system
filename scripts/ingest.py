"""独立重建知识库索引。

用法：
    python scripts/ingest.py --reset
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 允许从项目根目录之外执行
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.knowledge import KnowledgeBase  # noqa: E402


def main() -> int:
    settings = get_settings()
    settings.ensure_dirs()
    kb = KnowledgeBase(settings)
    stats = kb.ensure_ready(force_reingest="--reset" in sys.argv)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
