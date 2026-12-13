"""Сборка HTTP-приложения; интеграции создаются только внутри lifespan."""

from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import psycopg
from threading import Lock

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from api.favorites import router as favorites_router
from api.routes import router
from api.saved_searches import router as saved_searches_router
from api.access import PublicAccessMiddleware
from api.auth import configure_auth, router as auth_router
from config.settings import load_settings
from external.embedder import Encoder, OllamaEncoder
from infrastructure.storage import IndexStorage, PostgresStorage
from services.search import BM25SearchService, SearchService


@dataclass(frozen=True)
class AppDependencies:
    encoder: Encoder
    storage: IndexStorage


def _initialize_service(
    app: FastAPI,
    dependency_factory: Callable[[], AppDependencies] | None,
) -> SearchService | BM25SearchService | None:
    settings = load_settings()
    app.state.admin_token = settings.admin_token
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().setLevel(settings.log_level)
    if dependency_factory is not None:
        dependencies = dependency_factory()
        service = SearchService(
            storage=dependencies.storage, encoder=dependencies.encoder, encode_lock=app.state.encode_lock,
        )
        app.state.storage = dependencies.storage
        app.state.encoder = dependencies.encoder
        return service
    storage = PostgresStorage(settings.database_url)
    # Lifespan owns the pool even if loading the model or corpus fails.
    app.state.storage = storage
    try:
        if settings.ollama_enabled:
            encoder = OllamaEncoder(settings.ollama_base_url, settings.ollama_timeout_seconds)
            app.state.encoder = encoder
            snapshot = storage.load_snapshot()
            return None if snapshot is None else SearchService.from_snapshot(
                snapshot, encoder=encoder, encode_lock=app.state.encode_lock,
            )
        cards = storage.load_cards(validate_snapshot=False)
        return None if cards is None else BM25SearchService.from_cards(cards)
    except (ValueError, psycopg.Error):
        raise RuntimeError(
            "Не удалось загрузить индекс PostgreSQL. Проверьте DATABASE_URL и миграции "
            "(python -m scripts.migrate). При несовместимой модели остановите API и "
            "переиндексируйте исходный JSON: python -m scripts.build_index --input corpus.json."
        ) from None


def create_app(
    *, dependency_factory: Callable[[], AppDependencies] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.search_service = await run_in_threadpool(_initialize_service, app, dependency_factory)
            yield
        finally:
            if dependency_factory is None and app.state.storage is not None:
                await run_in_threadpool(app.state.storage.close)
            app.state.search_service = None
            app.state.storage = None
            app.state.encoder = None
            app.state.admin_token = None

    app = FastAPI(
        title="Поиск выпускных квалификационных работ",
        description=(
            "Поиск по карточкам ВКР. Администратор загружает корпус через **PUT /theses**, затем используйте "
            "**POST /theses/search**. BM25 работает без Ollama, hybrid требует эмбеддера. "
            "**PUT /theses полностью заменяет корпус** в PostgreSQL."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.search_service = None
    app.state.storage = None
    app.state.encoder = None
    app.state.admin_token = None
    app.state.import_lock = Lock()
    app.state.encode_lock = Lock()
    app.add_middleware(PublicAccessMiddleware)
    configure_auth(app)
    static_dir = Path(__file__).resolve().parent / "static"

    @app.get("/", include_in_schema=False)
    def search_page():
        return FileResponse(static_dir / "index.html", headers={
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })

    app.mount("/static", StaticFiles(directory=static_dir), name="static")
    app.include_router(router)
    app.include_router(auth_router)
    app.include_router(favorites_router)
    app.include_router(saved_searches_router)
    return app


app = create_app()
