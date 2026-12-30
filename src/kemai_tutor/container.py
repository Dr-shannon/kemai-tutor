"""组装应用依赖，保证真实服务、测试和评测使用同一套对象。"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from sqlalchemy.engine import make_url

from kemai_tutor.agent.service import TutorAgent
from kemai_tutor.config import Settings
from kemai_tutor.learning.service import LearningService
from kemai_tutor.llm.client import LLMClient, build_llm
from kemai_tutor.llm.embeddings import EmbeddingProvider, build_embedding_provider
from kemai_tutor.retrieval.service import KnowledgeService
from kemai_tutor.storage.database import Database


@dataclass(slots=True)
class AppServices:
    settings: Settings
    database: Database
    embeddings: EmbeddingProvider
    llm: LLMClient
    knowledge: KnowledgeService
    learning: LearningService
    agent: TutorAgent

    @classmethod
    def build(cls, settings: Settings) -> AppServices:
        _prepare_sqlite_directory(settings.database_url)
        database = Database(settings.database_url)
        database.init_schema()
        embeddings = build_embedding_provider(settings)
        llm = build_llm(settings)
        knowledge = KnowledgeService(database, embeddings, settings)
        learning = LearningService(database, knowledge, llm)
        agent = TutorAgent(
            database,
            learning,
            llm,
            max_tool_rounds=settings.max_tool_rounds,
            memory_window=settings.memory_window,
        )
        services = cls(settings, database, embeddings, llm, knowledge, learning, agent)
        if settings.seed_demo_data:
            services.seed_demo()
        return services

    def seed_demo(self) -> None:
        self.learning.ensure_student("demo-student", "演示学生")
        if self.knowledge.list_documents():
            return
        sample = files("kemai_tutor.data").joinpath("python_course.md").read_bytes()
        self.knowledge.ingest_file(
            "python_course.md",
            sample,
            title="《Python 程序设计》入门讲义",
        )

    def close(self) -> None:
        self.database.dispose()


def _prepare_sqlite_directory(database_url: str) -> None:
    url = make_url(database_url)
    if not url.drivername.startswith("sqlite"):
        return
    if not url.database or url.database == ":memory:":
        return
    path = Path(url.database)
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)
