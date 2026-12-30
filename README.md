# 课脉 Kemai Tutor

面向《Python 程序设计》课程的 AI 助教 Agent。教师上传讲义后，学生可以得到带课程出处的回答；想练习时，Agent 会结合学习记录出题、评分并更新知识点掌握度。

项目围绕教育场景的真实工作流设计，覆盖岗位要求中的 Python、大模型工具调用、RAG、LangGraph、SQL、FastAPI、评测与 Docker。

## 已实现的能力

- **课程知识库**：支持 Markdown、TXT 和文本型 PDF；按章节切片并保留原文位置；相同内容重复上传不会重复入库。
- **有依据的 RAG 答疑**：回答前必须调用课程检索工具；返回资料标题、章节、片段和相似度；资料不足时明确拒答。
- **LangGraph 工具型助教**：模型决定调用哪个工具，工具节点执行检索、读取画像、出题或评分，再回到模型生成最终回答；工具循环有严格上限。
- **实训陪练闭环**：读取薄弱知识点 → 检索出题依据 → 生成单选题 → 保存待作答练习 → 评分 → 更新掌握度 → 下一次练习参考新画像。
- **会话记忆与长期学习记录**：最近对话保存在 SQL 中并带入下一轮上下文；知识点掌握度和答题记录独立、可追溯。
- **服务与演示页面**：FastAPI REST 接口、Swagger 文档、统一错误格式、请求编号和耗时日志，以及可直接使用的 `/demo` 页面。
- **两种运行模式**：默认离线演示，不需要密钥；配置 OpenAI 兼容接口后使用真实模型和 Embedding。
- **双数据库适配**：本机默认 SQLite；PostgreSQL 模式把向量存为 `pgvector` 的 `vector(384)` 并用余弦距离运算符检索。

## 最快启动

环境要求：Python 3.12、uv，建议使用项目独立虚拟环境。

```powershell
uv sync
uv run uvicorn kemai_tutor.main:app --reload
```

启动后打开：

- 演示页面：<http://127.0.0.1:8000/demo>
- Swagger 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

首次启动会创建 `data/kemai.db` 并导入一份内置 Python 讲义。演示模式下可依次输入：

1. `列表和元组有什么区别？`：查看检索工具、带出处的回答。
2. `我想练循环，先出基础题`：查看根据课程资料生成的练习。
3. `答案是 B`：评分并更新掌握度。
4. `查看我的学习进度`：读取长期学习记录。
5. `我刚才问了什么`：观察会话记忆。

## 真实模型配置

复制 `.env.example` 为 `.env`。密钥只保存在本机 `.env`，该文件已被 Git 忽略。

```dotenv
KEMAI_LLM_PROVIDER=openai
KEMAI_LLM_API_KEY=你的_DEEPSEEK_API_KEY
KEMAI_LLM_BASE_URL=https://api.deepseek.com
KEMAI_LLM_MODEL=deepseek-v4-pro
KEMAI_LLM_DISABLE_THINKING=true
KEMAI_EMBEDDING_PROVIDER=hash
```

`openai` 表示兼容 Chat Completions 的协议，不限定特定供应商。真实模型和 Embedding 的密钥只配置在本机被 Git 忽略的 `.env` 文件中，不应提交到仓库。`KEMAI_LLM_DISABLE_THINKING=true` 使用非思考模式，工具结果可以稳定回传而无需保存隐藏推理内容。

DeepSeek 在此项目中负责回答、工具决策和练习生成，不负责 Embedding，所以当前检索仍使用 `local-hash-v1` 词法基线。它适合内置讲义中的直接问题；同义改写或更开放的语义检索需要另外接入真实 Embedding 并重新索引。

模型必须支持工具调用。练习生成要求返回包含 `question`、四个 `options`、`correct_index` 和 `explanation` 的合法 JSON。自动化测试使用离线演示模型；真实 DeepSeek 调用已另行做过在线验收。

## 主要接口

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 服务健康检查 |
| POST | `/api/v1/documents/upload` | 上传 Markdown、TXT 或文本型 PDF |
| POST | `/api/v1/documents/text` | 直接提交标题和正文入库 |
| GET | `/api/v1/documents` | 查看资料与索引状态 |
| DELETE | `/api/v1/documents/{id}` | 删除资料及其片段 |
| POST | `/api/v1/documents/reindex` | 使用当前 Embedding 重建索引 |
| POST | `/api/v1/chat` | 与学生助教对话并触发相应工具 |
| POST | `/api/v1/students` | 创建或读取学生画像 |
| GET | `/api/v1/students/{id}/progress` | 查询知识点掌握度和最近答题 |
| GET | `/api/v1/students/{id}/practices` | 查询练习历史 |

对话请求示例：

```json
{
  "student_id": "demo-student",
  "session_id": "practice-001",
  "message": "我想练循环，先出基础题"
}
```

回答中 `citations` 是可核对的课程出处，`tool_trace` 展示实际调用的工具、参数、成功状态和服务端耗时。错误统一为：

```json
{"error": {"code": "ERROR_CODE", "message": "用户能读懂的原因"}}
```

## 工作流

```mermaid
flowchart LR
    U[学生消息] --> A[FastAPI]
    A --> M[LangGraph 模型节点]
    M -->|有 tool_calls| T[工具节点]
    T --> M
    M -->|无 tool_calls| R[回答与出处]
    T --> S[检索课程资料]
    T --> P[读取学习画像]
    T --> Q[生成并保存练习]
    T --> G[评分并更新掌握度]
    S --> DB[(SQLite / PostgreSQL + pgvector)]
    P --> DB
    Q --> DB
    G --> DB
```

更完整的设计与取舍见 [架构说明](docs/架构说明.md)，接口与测试说明见 [接口与运行说明](docs/接口与运行说明.md)。

## PostgreSQL、pgvector 与 Docker

项目支持 SQLite 零配置演示，也已经在当前电脑的 Docker Desktop 中完成 PostgreSQL 16.16 + pgvector 1.0.0 的真实运行验收。在项目根目录执行：

```powershell
docker compose up --build
```

Compose 会启动 `pgvector/pgvector:pg16` 和应用容器。应用启动时执行 `CREATE EXTENSION vector`、建表、创建 HNSW 余弦索引；检索 SQL 使用 `<=>` 余弦距离并按距离排序。数据库数据保存在命名卷 `pgdata` 中。

2026-12-29 已在本机真实验收：`kemai-tutor-db-1` 与 `kemai-tutor-app-1` 均为 `healthy`；`embedding` 列实际类型为 `vector(384)`；存在 `ix_chunks_embedding_hnsw ... USING hnsw (embedding vector_cosine_ops)`；数据库直接执行 `<=>` 排序和容器中的完整 HTTP 流程均成功。验证记录见 [排障记录](docs/排障记录.md)。

## 测试与评测

```powershell
uv run pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run python scripts/evaluate.py
```

当前自动化结果：**20 项测试通过**。评测脚本使用独立临时数据库，不会污染演示数据。离线评测结果保存在 [评测报告](docs/评测报告.md) 与 `artifacts/evaluation.json`。

离线模式的 `hash` Embedding 是为无密钥演示准备的词法基线，不是生产级语义模型。它不能理解没有字面重叠的同义表达；真实部署建议开启 Embedding 服务并重新评测。

## 项目结构

```text
src/kemai_tutor/
├─ api/          请求/响应模型与 REST 路由
├─ agent/        LangGraph 图、工具定义、聊天编排
├─ knowledge/    Markdown 切片与文档解析
├─ retrieval/    入库、Embedding、向量检索
├─ learning/     出题、评分、掌握度、学习记录
├─ llm/          提示词、离线模型、OpenAI 兼容客户端、Embedding
├─ storage/      SQLAlchemy 模型与双数据库适配
├─ data/         随包分发的示例课程
├─ web/          轻量演示页面
├─ config.py     环境配置
├─ container.py  依赖装配
└─ main.py       应用工厂、生命周期、错误处理与日志
```

## 第一版的边界

- 这是单门课程、单选练习、文本资料的完整 MVP；不包含扫描 PDF OCR、主观题自动评分、微调模型和多 Agent 协作。
- 当前没有用户登录和权限系统，学生编号由调用方传入，适合本地演示和作品集；公网部署前应接入真实认证并限制资料访问。
- 评分记录和掌握度来自确定性单选题答案，不让模型凭印象给学生贴标签。
- 真实模型的回答质量取决于配置的模型，评测报告中的离线分数不能替代真实模型验收。

## 面试时重点讲什么

1. 为什么先切片和检索，再让模型回答；标题路径、重叠和出处分别解决什么问题。
2. 为什么用 LangGraph 的显式节点和循环上限约束工具调用，以及为什么学生编号由服务端注入。
3. 会话记忆与长期学习记录为什么分开保存，掌握度为什么由答题结果更新。
4. 怎样用 Hit Rate@K、MRR、引用命中、拒答和闭环任务证明改动有效。
5. SQLite 与 pgvector 的适配边界，以及 PostgreSQL `vector(384)`、HNSW 和 `<=>` 查询如何经过容器环境实测。
