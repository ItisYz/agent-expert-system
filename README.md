# 智维 AI · 工业设备智能运维专家系统

> 一个可直接运行的 Agent Demo：**LangChain 1.x + Chroma RAG + 工具调用 + 结构化输出 + 短期/长期记忆 + Middleware + Human-in-the-Loop**。
>
> 场景：工厂公用工程站的离心泵、螺杆空压机、引风机出现异常参数时，Agent 读取实时遥测、检索检修手册与历史案例，输出带证据链的风险分级诊断报告；高风险检修工单会暂停，等待人工审批后执行。

---

## 1. 这个 Demo 能做什么

- **会查数据**：读取设备实时遥测（振动、轴承温度、排气温度、油压、流量、电流等），并按阈值判定正常 / 预警 / 报警。
- **会查资料**：基于 Chroma 的 RAG，检索离心泵手册、空压机手册、安全规程、历史案例、备件规范、工单流程。
- **会算**：安全工程计算器（四则运算、幂、平方根、对数等），用于温升、流量、比例等计算。
- **会分级**：最终输出 Pydantic 定义的 `DiagnosisReport`，包含风险等级、可能原因、知识库证据、处置动作、置信度、是否需人工复核。
- **会记忆**：同一 `thread_id` 的多轮对话通过 LangGraph checkpointer 持久化；用户偏好写入长期 Store。
- **会踩刹车**：`create_maintenance_ticket` 是高风险写工具，调用前触发 Human-in-the-Loop 中断，必须 `approve` 才会写工单。
- **有护栏**：模型调用上限、工具调用上限、长上下文自动摘要、邮箱 PII 脱敏、自定义审计中间件。
- **有界面**：FastAPI + 原生 HTML/CSS/JS，深色工业风工作台，支持审批卡片、结构化报告、工具执行轨迹、知识库上传。

---

## 2. 技术栈对照

| 要求 | 本项目实现 |
| --- | --- |
| Python | Python 3.11–3.13，FastAPI 后端 |
| LangChain | `langchain==1.6.x`，`create_agent` 构建 Agent |
| 工具 | `@tool` + `ToolRuntime`，7 个工具，含读工具和写工具 |
| 结构化输出 | `ToolStrategy(DiagnosisReport)`，返回 `structured_response` |
| 记忆 | 短期：`InMemorySaver` / `SqliteSaver` checkpointer；长期：`InMemoryStore` + 偏好工具 |
| 中间件 | 摘要、模型调用限制、工具调用限制、PII、HITL + 自定义审计中间件 |
| RAG | `RecursiveCharacterTextSplitter` + Chroma 向量库 + 相似度检索 |
| Chroma | `langchain-chroma`，持久化到 `data/chroma/` |
| 前端 | FastAPI 静态页面，无前端构建步骤 |
| 可观测 | 自定义 `AuditMiddleware` + `/api/audit`，控制台日志 |
| 部署 | `run.py` / uvicorn / Docker Compose |

> LangChain 1.x 与 0.x 的 API 不兼容。本项目使用 `create_agent`、`AgentMiddleware`、`ToolRuntime` 等 1.x API，请勿把 `langchain` 降级到 0.x。

---

## 3. 系统架构

```mermaid
flowchart LR
    U["浏览器工作台<br/>或 CLI"] --> API["FastAPI<br/>/api/chat · /api/chat/resume"]
    API --> S["ExpertService"]
    S --> A["LangChain Agent<br/>create_agent"]

    A --> M["ChatOpenAI<br/>DeepSeek / OpenAI / Ollama"]
    A --> T["Tools"]
    T --> KB["Chroma RAG<br/>知识库"]
    T --> TEL["Telemetry<br/>equipment.json"]
    T --> CALC["Safe Calculator"]
    T --> WO["create_maintenance_ticket<br/>（高风险写工具）"]

    A --> MW["Middleware 链"]
    MW --> SUM["Summarization"]
    MW --> LIM["Model / Tool Call Limit"]
    MW --> PII["PII Redaction"]
    MW --> HITL["Human-in-the-Loop"]
    MW --> AUD["Audit（自定义）"]

    A --> MEM["Memory"]
    MEM --> CP["Checkpointer<br/>SQLite / Memory"]
    MEM --> ST["Long-term Store<br/>用户偏好"]

    HITL -->|"interrupt"| API
    API -->|"approve / reject"| HITL
```

### Human-in-the-Loop 时序

```mermaid
sequenceDiagram
    participant User as 用户
    participant API as FastAPI
    participant Agent as Agent
    participant HITL as HITL Middleware
    participant Tool as 工单工具

    User->>API: POST /api/chat（要求建单）
    API->>Agent: invoke
    Agent->>HITL: 模型发起 create_maintenance_ticket
    HITL-->>API: interrupt（等待审批）
    API-->>User: status=awaiting_approval + 参数
    User->>API: POST /api/chat/resume（approve）
    API->>Agent: Command(resume={"decisions":[...]})
    Agent->>HITL: 恢复
    HITL->>Tool: 执行
    Tool-->>Agent: 工单号
    Agent-->>API: 最终回复 + DiagnosisReport
    API-->>User: status=completed
```

---

## 4. 快速开始

### 4.1 环境要求

- Python **3.11 / 3.12 / 3.13**（推荐 3.12）
- 可访问 LLM API 的网络，或本地 Ollama
- 不需要单独的向量数据库服务：Chroma 以嵌入式模式持久化到本地目录

> 如果你的机器只有 Python 3.14，且 `chromadb` / `onnxruntime` 暂无对应轮子，建议用 3.12 虚拟环境。项目默认的 Hash Embedding 不依赖 onnxruntime，但 Chroma 本身仍建议使用稳定版本 Python。

### 4.2 安装

```bash
cd agent-expert-system

# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

复制环境变量文件：

```bash
# Windows
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

### 4.3 配置模型

编辑 `.env`，最少填一项：

```dotenv
LLM_API_KEY=sk-你的DeepSeek或OpenAIKey
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

也兼容：

```dotenv
DEEPSEEK_API_KEY=sk-xxx
# 或
OPENAI_API_KEY=sk-xxx
```

**使用本地 Ollama（无需云端 Key）**：

```dotenv
LLM_API_KEY=ollama
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
```

### 4.4 建立知识库索引

首次启动会自动索引 `data/knowledge/*.md`。也可以手动执行：

```bash
python -m app.cli ingest
# 重建（修改了 embedding 配置时使用）
python -m app.cli ingest --reset
```

### 4.5 启动

```bash
python run.py
```

打开：

- Web 工作台：<http://127.0.0.1:8000>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/api/health>

也可以直接：

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 4.6 命令行方式

```bash
python -m app.cli ask "P-101 振动 7.8 mm/s，轴承温度 86℃，怎么处理？"
python -m app.cli chat
python -m app.cli equipment
python -m app.cli stats
```

`chat` 模式遇到高风险工单会暂停并询问 `[y/N]`；`ask` 模式会自动进入审批提示。

---

## 5. 推荐演示脚本

### 场景 A：泵振动 + 轴承高温（读工具 + RAG + 结构化报告）

在输入框发送：

```text
P-101 振动 7.8 mm/s、轴承温度 86℃，请诊断原因并给出处置建议。
```

预期 Agent 行为：

1. `get_equipment_telemetry("P-101")`：确认振动、轴承温度、流量、密封泄漏；
2. `search_knowledge_base`：命中 `01_离心泵运维手册.md`、`04_历史故障案例库.md`；
3. 可能调用 `engineering_calculator`；
4. 返回 `DiagnosisReport`：风险“高”，原因包含“联轴器对中不良 / 轴承磨损”，证据引用手册中的 4.5 / 7.1 mm/s、85 ℃ 阈值。

### 场景 B：空压机高温（相似案例检索）

```text
C-201 空压机排气温度 108℃，油压 0.31 MPa，冷却水回水温度偏低，可能是什么原因？
```

预期：Agent 会先读取 C-201 遥测，再检索空压机手册中的“排气温度过高”诊断顺序，优先判断冷却器结垢 / 冷却水不足，而不是直接建议换油。

### 场景 C：高风险工单审批（HITL）

```text
请为 P-101 创建一张 P1 检修工单，安排立即停机检查对中和轴承。
```

预期：Agent 调用 `create_maintenance_ticket`，前端出现黄色审批卡；点击“批准执行”后工单写入 `data/tickets.jsonl`，Agent 继续输出最终报告；点击“拒绝并说明”则不执行写操作，拒绝原因会反馈给模型。

### 场景 D：多轮记忆

同一会话继续问：

```text
刚才提到的对中偏差标准是多少？
```

Agent 会从同一 thread 的短期记忆中理解“刚才提到的”上下文。刷新页面后，历史从 SQLite checkpointer 恢复（`CHECKPOINTER=sqlite`）。

### 场景 E：长期偏好

```text
以后给我出报告时，重点看振动趋势，风格尽量简洁。
```

Agent 可调用 `remember_preference` 写入长期 Store；后续同一 `user_id` 的会话可 `recall_preferences` 读取。该 Store 默认是进程内 `InMemoryStore`，重启后清空；生产环境替换为 Postgres/Redis Store 即可。

---

## 6. 项目结构

```text
agent-expert-system/
├── app/
│   ├── __init__.py
│   ├── config.py              # pydantic-settings 配置
│   ├── schemas.py             # DiagnosisReport / API 请求模型 / ExpertContext
│   ├── embeddings.py          # 默认 Hash Embedding + OpenAI Embedding
│   ├── knowledge.py           # Chroma 加载、切分、检索、统计
│   ├── telemetry.py           # 设备遥测与阈值判定
│   ├── tools.py               # 7 个 LangChain 工具 + 安全计算器
│   ├── middleware.py          # 自定义审计中间件
│   ├── memory.py              # SQLite / InMemory checkpointer + Store
│   ├── agent.py               # create_agent 组装、系统提示词、中间件顺序
│   ├── service.py             # 业务编排、结果解析、审批恢复、历史
│   ├── api.py                 # FastAPI 路由
│   ├── main.py                # ASGI 入口
│   └── cli.py                 # 命令行入口
├── data/
│   ├── equipment.json         # 模拟设备遥测
│   ├── knowledge/             # 6 篇运维知识库 Markdown
│   ├── chroma/                # 运行时生成，Chroma 持久化
│   ├── checkpoints.sqlite3    # 运行时生成，会话记忆
│   └── tickets.jsonl          # 运行时生成，审批通过后的工单
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── scripts/ingest.py
├── tests/test_core.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── run.py
└── README.md
```

---

## 7. 核心实现说明

### 7.1 Agent 组装

`app/agent.py` 使用 LangChain 1.x 的 `create_agent`：

```python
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
```

`ExpertContext` 通过 `agent.invoke(..., context=...)` 注入，工具里用 `runtime.context.user_id` 获取可信身份，避免让模型传入“操作人”。

### 7.2 工具清单

| 工具 | 类型 | 作用 | 是否审批 |
| --- | --- | --- | --- |
| `search_knowledge_base` | 读 | Chroma RAG 检索，返回 source / title / score / content | 否 |
| `get_equipment_telemetry` | 读 | 读取单台设备遥测、阈值判定、维修历史 | 否 |
| `list_available_equipment` | 读 | 列出所有设备及健康等级 | 否 |
| `engineering_calculator` | 读 | AST 白名单安全计算 | 否 |
| `create_maintenance_ticket` | 写 | 写入 `tickets.jsonl`，生成工单号 | **是** |
| `remember_preference` | 写 | 写入用户长期偏好 Store | 否 |
| `recall_preferences` | 读 | 读取用户长期偏好 | 否 |

写工具的权限边界：

- `create_maintenance_ticket` 通过 `HumanInTheLoopMiddleware` 强制审批；
- 工单的 `requested_by` 来自 `runtime.context.user_id`，不来自模型参数；
- 工单落盘使用线程锁，避免并发写坏 JSONL。

### 7.3 结构化输出

`app/schemas.py` 定义 `DiagnosisReport`：

```python
class DiagnosisReport(BaseModel):
    equipment_id: str | None
    summary: str
    risk_level: Literal["低", "中", "高", "紧急"]
    probable_causes: list[ProbableCause]
    evidence: list[EvidenceItem]
    recommended_actions: list[RecommendedAction]
    confidence: float
    need_human_review: bool
    follow_up_questions: list[str]
```

Agent 最终把结果写入 LangGraph state 的 `structured_response`；`ExpertService` 读取后转成 JSON 返回前端。使用 `ToolStrategy` 而不是 Provider 原生结构化输出，兼容性更好（DeepSeek、Ollama 等都能用工具调用完成）。

### 7.4 中间件

| 中间件 | 作用 |
| --- | --- |
| `SummarizationMiddleware` | 会话接近 token 阈值时压缩历史，保留最近消息 |
| `ModelCallLimitMiddleware` | 单轮最多 8 次模型调用，线程最多 64 次 |
| `ToolCallLimitMiddleware` | 单轮最多 16 次工具调用，防止死循环 |
| `PIIMiddleware` | 输入中的邮箱地址自动脱敏 |
| `HumanInTheLoopMiddleware` | 拦截 `create_maintenance_ticket`，只允许 approve / reject |
| `AuditMiddleware`（自定义） | `before_model` / `after_model` / `wrap_tool_call` 记录耗时、token、工具参数 |

`AuditMiddleware` 是自定义中间件的示例，日志可通过 `GET /api/audit` 查看。它只保存在进程内有界队列中，生产应接入 OpenTelemetry / LangSmith / ELK。

### 7.5 记忆

**短期记忆**：

- `thread_id` 标识一段会话；
- `CHECKPOINTER=sqlite` 时使用 `SqliteSaver` 持久化到 `data/checkpoints.sqlite3`；
- 服务重启后，同一 `thread_id` 仍可继续对话；
- `SummarizationMiddleware` 负责长上下文压缩。

**长期记忆**：

- `InMemoryStore` 按 `("preferences", user_id)` 命名空间保存偏好；
- 工具通过 `runtime.store` 读写；
- 重启会清空；生产替换 `build_store()` 为 `PostgresStore` / `RedisStore` 即可。

### 7.6 RAG 流程

```text
data/knowledge/*.md
  → 读取标题与正文
  → RecursiveCharacterTextSplitter（chunk 520 / overlap 80）
  → Embedding
  → Chroma（collection: industrial_expert_kb，cosine）
  → similarity_search_with_relevance_scores
  → JSON（source/title/score/content）
  → 模型生成 evidence
```

**关于默认 Embedding**：

`EMBEDDING_PROVIDER=hash` 使用字符 n-gram 哈希 + L2 归一化，优势是零依赖、零费用、开箱即用；它不是语义模型，适合 Demo 和中文词面检索。生产建议：

```dotenv
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_DIMENSIONS=1536
```

或把 `app/embeddings.py` 中的 `build_embeddings` 替换为 `HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")` 等本地模型。更换 Embedding 后必须 `python -m app.cli ingest --reset` 重建索引，否则维度不一致。

---

## 8. API 说明

### 8.1 对话

`POST /api/chat`

```json
{
  "message": "P-101 振动 7.8，轴承温度 86℃，怎么处理？",
  "thread_id": "demo-thread-1",
  "user_id": "engineer-01"
}
```

正常完成响应：

```json
{
  "status": "completed",
  "thread_id": "demo-thread-1",
  "answer": "……",
  "report": {
    "equipment_id": "P-101",
    "summary": "振动与轴承温度双超报警，存在轴承失效风险",
    "risk_level": "高",
    "probable_causes": [],
    "evidence": [],
    "recommended_actions": [],
    "confidence": 0.86,
    "need_human_review": true,
    "follow_up_questions": []
  },
  "interrupt": null,
  "trace": []
}
```

需要审批时：

```json
{
  "status": "awaiting_approval",
  "thread_id": "demo-thread-1",
  "answer": "已生成高风险操作草稿，等待人工审批后执行。",
  "report": null,
  "interrupt": {
    "id": "...",
    "actions": [
      {
        "name": "create_maintenance_ticket",
        "args": { "equipment_id": "P-101", "severity": "P1" },
        "allowed_decisions": ["approve", "reject"]
      }
    ]
  },
  "trace": []
}
```

### 8.2 审批恢复

`POST /api/chat/resume`

```json
{
  "thread_id": "demo-thread-1",
  "user_id": "engineer-01",
  "decisions": [
    { "type": "approve" }
  ]
}
```

拒绝：

```json
{
  "thread_id": "demo-thread-1",
  "decisions": [
    { "type": "reject", "message": "先做红外测温，暂不建单" }
  ]
}
```

### 8.3 其他接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务、模型、知识库、checkpointer 状态 |
| GET | `/api/equipment` | 设备列表与健康等级 |
| GET | `/api/equipment/{id}` | 单台设备遥测与阈值判定 |
| GET | `/api/threads/{thread_id}` | 会话历史（来自 checkpointer） |
| GET | `/api/knowledge/stats` | Chroma 分块、文档、来源 |
| POST | `/api/knowledge/search` | 直接检索知识库 |
| POST | `/api/knowledge/upload` | 运行时追加 Markdown 文本 |
| GET | `/api/audit?limit=50` | 最近审计事件 |

### 8.4 curl 示例

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"P-101 振动 7.8，轴承温度 86℃，怎么处理？\",\"thread_id\":\"demo-1\",\"user_id\":\"u1\"}"
```

Windows PowerShell 中 `curl` 可能是 `Invoke-WebRequest` 的别名，请用 `curl.exe`。

---

## 9. 配置项

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | 空 | 必填；也支持 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` |
| `LLM_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容地址 |
| `LLM_MODEL` | `deepseek-chat` | 模型名 |
| `LLM_TEMPERATURE` | `0.1` | 诊断场景建议低温度 |
| `LLM_TIMEOUT_SECONDS` | `90` | 请求超时 |
| `EMBEDDING_PROVIDER` | `hash` | `hash` 或 `openai` |
| `EMBEDDING_DIMENSIONS` | `384` | 仅 `text-embedding-3-*` 或 hash 使用 |
| `CHECKPOINTER` | `sqlite` | `sqlite` 或 `memory` |
| `CHROMA_DIR` | `./data/chroma` | Chroma 持久化目录 |
| `CHECKPOINT_DB` | `./data/checkpoints.sqlite3` | 会话 SQLite |
| `TICKET_FILE` | `./data/tickets.jsonl` | 工单落盘文件 |
| `TOP_K` | `4` | 默认检索条数 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `520` / `80` | 切分参数 |
| `MAX_MODEL_CALLS_PER_RUN` | `8` | 单轮模型调用上限 |
| `MAX_TOOL_CALLS_PER_RUN` | `16` | 单轮工具调用上限 |
| `SUMMARIZATION_TRIGGER_TOKENS` | `6000` | 摘要触发阈值 |
| `ENABLE_PII_REDACTION` | `true` | 邮箱脱敏开关 |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | 监听地址 |
| `CORS_ORIGINS` | 本地两个地址 | 逗号分隔 |

---

## 10. 测试

```bash
pip install -r requirements-dev.txt
pytest
```

当前测试不依赖 LLM Key 和网络，覆盖：

- Hash Embedding 维度与相似度；
- 计算器白名单与危险表达式拦截；
- P-101 遥测阈值（含“越低越差”的流量方向）；
- `DiagnosisReport` 模型校验。

运行 `pytest` 前无需索引 Chroma；测试只使用纯 Python 模块和 `data/equipment.json`。

---

## 11. Docker

```bash
cp .env.example .env
# 编辑 .env 填入 Key
docker compose up --build
```

访问 <http://127.0.0.1:8000>。`./data` 挂载到容器内，Chroma、SQLite 和工单会持久化。

---

## 12. 生产化清单

这个仓库定位是**可运行的教学/验证 Demo**，上生产前至少补齐：

1. **认证与授权**：把 `user_id` 从请求体改为 JWT / SSO 解析结果，不要信任客户端传入。
2. **真正的语义 Embedding**：BGE / M3E / OpenAI embedding，并做召回评估。
3. **持久化 Store**：`PostgresStore` / `RedisStore`，不要用 `InMemoryStore` 存长期偏好。
4. **数据库工单**：把 JSONL 换成工单系统 API 或事务数据库，增加幂等键。
5. **可观测性**：LangSmith / OpenTelemetry，记录模型、工具、审批链路和成本。
6. **限流与配额**：按用户/IP/线程限流，设置 token 预算。
7. **审批审计**：审批人身份、时间、意见、工单版本全部留痕；支持多人会签。
8. **RAG 安全**：文档上传鉴权、病毒扫描、Prompt Injection 检测、来源权限隔离。
9. **工具沙箱**：工单工具接入真实系统前做幂等、重试、熔断和权限校验。
10. **多租户**：Chroma collection / Store namespace 按租户隔离。

---

## 13. 常见问题

### Q1：启动后对话返回 503 “未配置 LLM_API_KEY”

检查项目根目录是否存在 `.env`，并确认 `LLM_API_KEY` 非空。修改 `.env` 后需要重启服务。`GET /api/health` 的 `llm.configured` 应为 `true`。

### Q2：知识库为空或检索不到

```bash
python -m app.cli ingest --reset
```

确认 `data/knowledge/*.md` 存在，且 `CHROMA_DIR` 没有指向错误位置。更换 Embedding 模型后必须重建。

### Q3：审批卡没有出现

只有模型实际调用 `create_maintenance_ticket` 才会触发中断。可以明确说“请创建 P1 工单”。普通咨询只给建议，不会建单。

### Q4：如何继续上次会话？

前端会把 `thread_id` 存在 localStorage；刷新页面后自动加载。CLI 使用：

```bash
python -m app.cli ask "继续" --thread <thread_id>
```

### Q5：SQLite 报 `database is locked`

Demo 单进程使用足够；多 worker / 高并发请换 Postgres checkpointer，或把 `CHECKPOINTER=memory` 仅用于测试。

### Q6：Hash Embedding 检索效果一般

它是词面哈希，不是语义模型。把 `EMBEDDING_PROVIDER` 改为 `openai`，或替换为 BGE 中文向量模型，然后 `python -m app.cli ingest --reset`。

### Q7：Chroma 首次启动很慢 / 有遥测日志

首次需要创建 HNSW 索引。可在 `.env` 设置 `ANONYMIZED_TELEMETRY=False` 关闭匿名遥测。

### Q8：能否接 Ollama？

可以。Ollama 提供 OpenAI 兼容接口：

```dotenv
LLM_API_KEY=ollama
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen2.5:7b
```

模型需要支持 tool calling；结构化输出使用 `ToolStrategy`，因此只要模型能稳定调用工具即可。

---

## 14. 设计取舍

- **为什么用 Hash Embedding 做默认？** 让项目克隆后不配置任何 Embedding Key 也能跑通 RAG；README 明确标注其局限，并给出生产替换路径。
- **为什么用 `ToolStrategy` 而不是 Provider 原生结构化输出？** DeepSeek、Ollama 等 OpenAI 兼容端点的原生 `response_format` 支持不一致；工具调用方式更通用。
- **为什么 HITL 只允许 approve / reject？** 前端审批卡只实现两种决策，避免“编辑参数”带来额外的参数校验风险。需要 edit 时可在 `allowed_decisions` 中开启，并在前端补充编辑表单。
- **为什么工单写 JSONL 而不是数据库？** Demo 无外部依赖，便于观察审批通过后确实发生了写操作；生产应替换为工单系统 API。

---

## 15. 许可证

MIT License，仅用于学习、演示和二次开发。设备阈值、案例和工单流程均为虚构示例，不可直接用于真实工业生产。
