"""FastAPI 应用入口。"""

from fastapi import FastAPI

from kemai_tutor import __version__
from kemai_tutor.config import get_settings

settings = get_settings()

app = FastAPI(title=settings.app_name, version=__version__)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """告诉调用方：服务进程已经启动，可以接收请求。"""

    return {"status": "ok", "service": "kemai-tutor"}
