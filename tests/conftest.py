from collections.abc import Iterator

import pytest

from kemai_tutor.config import Settings
from kemai_tutor.container import AppServices


@pytest.fixture
def settings(tmp_path) -> Settings:
    database_path = (tmp_path / "kemai-test.db").as_posix()
    return Settings(
        database_url=f"sqlite:///{database_path}",
        seed_demo_data=True,
        llm_provider="demo",
        embedding_provider="hash",
    )


@pytest.fixture
def services(settings: Settings) -> Iterator[AppServices]:
    app_services = AppServices.build(settings)
    try:
        yield app_services
    finally:
        app_services.close()
