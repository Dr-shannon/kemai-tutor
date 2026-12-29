# 课脉 Kemai Tutor

面向《Python 程序设计》课程的助教 Agent：根据教师资料回答有出处的问题，结合学习记录安排练习、评分并追踪薄弱知识点。

这个仓库同时是一个带练项目。学习路线见 [教学大纲](docs/教学大纲.md)，每次实际完成到哪一步见 [学习进度](docs/学习进度.md)。

## 当前阶段

L0 已完成：uv 与独立 Python 环境、FastAPI 骨架、健康检查、pytest 和 ruff。

L1 正在从「课程文本怎样切成可检索片段」开始。

## 运行与验收

在项目根目录的 PowerShell 中执行：

```powershell
uv sync
uv run uvicorn kemai_tutor.main:app --reload
```

浏览器打开 <http://127.0.0.1:8000/docs> 可以查看接口；访问 <http://127.0.0.1:8000/health> 应返回：

```json
{"status":"ok","service":"kemai-tutor"}
```

停止服务后在同一个终端执行：

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

依赖和 Python 版本分别由 `pyproject.toml`、`uv.lock` 与 `.python-version` 固定。密钥和本地配置写入 `.env`，该文件已被 Git 忽略。

