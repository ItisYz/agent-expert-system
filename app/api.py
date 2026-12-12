"""FastAPI 接口层：对话、审批恢复、知识库、设备与审计。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.schemas import (
    ChatRequest,
    KnowledgeSearchRequest,
    KnowledgeUploadRequest,
    ResumeRequest,
)
from app.service import ExpertService, LLMNotConfiguredError

settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agent-expert-system")

service = ExpertService(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Chroma 首次索引可能耗时，放在启动阶段完成，避免首个请求超时。
    service.bootstrap()
    logger.info("知识库就绪：%s", service.stats())
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "基于 LangChain 1.x、Chroma RAG、LangGraph 记忆与 Human-in-the-Loop "
        "的工业设备智能运维专家系统 Demo。"
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
#  异常处理
# ============================================================
@app.exception_handler(LLMNotConfiguredError)
async def llm_not_configured_handler(_: Request, exc: LLMNotConfiguredError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.error("未处理异常: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务内部错误，请查看服务端日志。"},
    )


# ============================================================
#  健康检查 / 元数据
# ============================================================
@app.get("/api/health", tags=["system"])
def health() -> dict[str, Any]:
    return service.health()


@app.get("/api/equipment", tags=["equipment"])
def list_equipment() -> dict[str, Any]:
    return {"items": service.list_equipment(), "site": service.telemetry.site_info()}


@app.get("/api/equipment/{equipment_id}", tags=["equipment"])
def get_equipment(equipment_id: str) -> dict[str, Any]:
    try:
        return service.get_equipment(equipment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ============================================================
#  对话
# ============================================================
@app.post("/api/chat", tags=["chat"])
def chat(request: ChatRequest) -> dict[str, Any]:
    return service.chat(
        message=request.message,
        thread_id=request.thread_id,
        user_id=request.user_id,
    )


@app.post("/api/chat/resume", tags=["chat"])
def resume_chat(request: ResumeRequest) -> dict[str, Any]:
    return service.resume(
        thread_id=request.thread_id,
        decisions=request.decisions,
        user_id=request.user_id,
    )


@app.get("/api/threads/{thread_id}", tags=["chat"])
def get_thread(thread_id: str) -> dict[str, Any]:
    try:
        return service.history(thread_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================
#  知识库
# ============================================================
@app.get("/api/knowledge/stats", tags=["knowledge"])
def knowledge_stats() -> dict[str, Any]:
    return service.stats()


@app.post("/api/knowledge/search", tags=["knowledge"])
def knowledge_search(request: KnowledgeSearchRequest) -> dict[str, Any]:
    hits = service.search_knowledge(request.query, top_k=request.top_k)
    return {"query": request.query, "hits": hits}


@app.post("/api/knowledge/upload", tags=["knowledge"])
def knowledge_upload(request: KnowledgeUploadRequest) -> dict[str, Any]:
    result = service.add_knowledge(
        title=request.title,
        content=request.content,
        source=request.source,
    )
    return {"ok": True, "result": result}


# ============================================================
#  审计（自定义中间件示例）
# ============================================================
@app.get("/api/audit", tags=["system"])
def audit(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {"items": service.recent_audit(limit=limit)}


# ============================================================
#  静态前端
# ============================================================
STATIC_DIR: Path = settings.static_dir
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)
