"""FastAPI 应用入口与应用工厂。"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib.resources import files

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from kemai_tutor import __version__
from kemai_tutor.api.routes import APIError, build_router
from kemai_tutor.config import Settings, get_settings
from kemai_tutor.container import AppServices
from kemai_tutor.learning.service import LearningError
from kemai_tutor.retrieval.service import KnowledgeError

logger = logging.getLogger("kemai_tutor")


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    logging.basicConfig(
        level=getattr(logging, resolved_settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        services = AppServices.build(resolved_settings)
        application.state.services = services
        logger.info(
            "课脉服务已启动，LLM=%s，Embedding=%s", services.llm.name, services.embeddings.name
        )
        try:
            yield
        finally:
            services.close()

    application = FastAPI(
        title=resolved_settings.app_name,
        version=__version__,
        description="面向《Python 程序设计》的课程助教 Agent：有出处的答疑、实训陪练与学习追踪。",
        lifespan=lifespan,
    )
    if resolved_settings.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    def error_response(status_code: int, code: str, message: str, details=None) -> JSONResponse:
        error = {"code": code, "message": message}
        if details is not None:
            error["details"] = details
        return JSONResponse(status_code=status_code, content={"error": error})

    @application.exception_handler(APIError)
    async def handle_api_error(_: Request, exc: APIError) -> JSONResponse:
        return error_response(exc.status_code, exc.code, exc.message)

    @application.exception_handler(KnowledgeError)
    async def handle_knowledge_error(_: Request, exc: KnowledgeError) -> JSONResponse:
        status_code = 404 if exc.code == "DOCUMENT_NOT_FOUND" else 400
        return error_response(status_code, exc.code, exc.message)

    @application.exception_handler(LearningError)
    async def handle_learning_error(_: Request, exc: LearningError) -> JSONResponse:
        return error_response(400, exc.code, exc.message)

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            {"location": ".".join(str(part) for part in error["loc"]), "message": error["msg"]}
            for error in exc.errors()
        ]
        return error_response(422, "VALIDATION_ERROR", "请求参数不合法", details)

    @application.exception_handler(HTTPException)
    async def handle_http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return error_response(exc.status_code, "HTTP_ERROR", str(exc.detail))

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未处理异常 path=%s", request.url.path, exc_info=exc)
        return error_response(500, "INTERNAL_ERROR", "服务暂时无法完成请求，请稍后重试")

    @application.get("/health", tags=["system"])
    def health_check() -> dict[str, str]:
        """告诉调用方：服务进程已经启动，可以接收请求。"""

        return {"status": "ok", "service": "kemai-tutor"}

    @application.get("/", tags=["system"])
    def home() -> dict[str, str]:
        return {
            "name": resolved_settings.app_name,
            "version": __version__,
            "docs": "/docs",
            "health": "/health",
            "demo": "/demo",
        }

    @application.get("/demo", response_class=HTMLResponse, include_in_schema=False)
    def demo_page() -> str:
        return files("kemai_tutor.web").joinpath("index.html").read_text(encoding="utf-8")

    application.include_router(build_router(resolved_settings.api_prefix))
    return application


app = create_app()
