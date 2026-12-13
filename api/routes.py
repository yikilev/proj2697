"""Синхронные HTTP-обработчики выполняются FastAPI в пуле потоков."""

from typing import Annotated
from itertools import count
import logging
import psycopg
from time import perf_counter

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Request
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer

from api.schemas import (
    HealthResponse, NotReadyHealthResponse, ReplaceThesesRequest,
    ReplaceThesesResponse, SearchRequest, SearchResponse, StatsResponse, ThesisResponse,
)
from external.embedder import EncoderError
from services.indexing import prepare_index
from services.search import BM25SearchService, SearchService


router = APIRouter()
logger = logging.getLogger(__name__)
_import_ids = count(1)


def get_search_service(request: Request) -> SearchService | BM25SearchService:
    service = request.app.state.search_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Корпус не загружен. Загрузите карточки через PUT /theses",
        )
    return service


SearchDependency = Annotated[SearchService | BM25SearchService, Depends(get_search_service)]


@router.post(
    "/theses/search", response_model=SearchResponse,
    summary="Найти ВКР по теме",
    description=(
        "BM25 ищет совпадающие слова в названии, ключевых словах и описании, без лемматизации. "
        "Примеры рассчитаны на исходный демокорпус. `debug=true` добавляет оценки и позиции "
        "поисковых каналов. Итоговый score — относительная оценка, не вероятность."
    ),
    responses={503: {"description": "Корпус или эмбеддер недоступен"}},
)
def search_theses(
    body: Annotated[SearchRequest, Body(openapi_examples={
        "satellite": {
            "summary": "Спутниковые данные — одна работа",
            "description": "На демокорпусе возвращает hse-1162011207 с диагностикой BM25.",
            "value": {"query": "Rasdaman", "search_mode": "bm25", "top_k": 10, "debug": True},
        },
        "museums": {
            "summary": "Цифровые каналы музеев",
            "description": "На демокорпусе возвращает hse-1154627811 без диагностических полей.",
            "value": {"query": "UTAUT2", "search_mode": "bm25", "top_k": 5, "debug": False},
        },
        "no_matches": {
            "summary": "Нет совпадающих слов",
            "description": "На демокорпусе возвращает пустой results и count=0.",
            "value": {"query": "квантовая криптография", "search_mode": "bm25", "top_k": 10, "debug": False},
        },
    })],
    request: Request,
) -> SearchResponse:
    service = request.app.state.search_service
    if body.search_mode == "hybrid" and request.app.state.encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Гибридный поиск недоступен: эмбеддер не подключён",
        )
    if service is None:
        service = get_search_service(request)
    try:
        response = service.search(body)
    except EncoderError as error:
        raise HTTPException(status_code=503, detail="Энкодер временно недоступен") from error
    supervisors = request.app.state.storage.load_supervisors([hit.id for hit in response.results])
    for hit in response.results:
        hit.supervisors = supervisors.get(hit.id, [])
    return response


@router.get(
    "/theses/{thesis_id}", response_model=ThesisResponse,
    summary="Получить карточку ВКР по ID",
    description="Карточка и ссылка на оригинал без поисковых оценок. Пример ID взят из демокорпуса.",
    responses={404: {"description": "ID не найден"}, 503: {"description": "Корпус не загружен"}},
)
def get_thesis(
    thesis_id: Annotated[str, Path(description="ID из результатов поиска", examples=["hse-1162011207"])],
    service: SearchDependency,
    request: Request,
) -> ThesisResponse:
    card = service.get_thesis(thesis_id)
    if card is None:
        raise HTTPException(status_code=404, detail="Работа не найдена")
    supervisors = request.app.state.storage.load_supervisors([card.id])
    return ThesisResponse(**card.model_dump(), supervisors=supervisors.get(card.id, []))


@router.put(
    "/theses", response_model=ReplaceThesesResponse,
    dependencies=[Depends(HTTPBearer(auto_error=False))],
    summary="Полностью заменить корпус",
    description=(
        "Требует Authorization: Bearer <ADMIN_TOKEN>. Без ADMIN_TOKEN запись отключена. "
        "**Удаляет прежние карточки и заменяет их переданным массивом cards.** "
        "Пример оставит в корпусе только одну демонстрационную работу. "
        "Новый корпус сохраняется в PostgreSQL и используется после перезапуска."
    ),
    responses={401: {"description": "Требуется токен администратора"},
               403: {"description": "Административные операции отключены"},
               503: {"description": "Хранилище или энкодер недоступен; корпус не заменён"}},
)
def replace_theses(body: ReplaceThesesRequest, request: Request) -> ReplaceThesesResponse:
    state = request.app.state
    if state.storage is None:
        raise HTTPException(status_code=503, detail="Хранилище не инициализировано")
    cards = tuple(body.cards)
    with state.import_lock:
        import_id = next(_import_ids)
        mode = "bm25" if state.encoder is None else "hybrid"
        started = perf_counter()
        status, failure = "error", "internal_error"
        logger.info(
            "theses_import import_id=%s mode=%s documents=%s status=started",
            import_id, mode, len(cards),
        )
        try:
            if state.encoder is None:
                service = BM25SearchService.from_cards(cards)
                state.storage.replace_cards(cards)
            else:
                with state.encode_lock:
                    snapshot, _ = prepare_index(cards, encoder=state.encoder)
                service = SearchService.from_snapshot(
                    snapshot, encoder=state.encoder, encode_lock=state.encode_lock,
                )
                state.storage.replace_snapshot(snapshot)
            state.search_service = service
            status, failure = "saved", "none"
        except EncoderError as error:
            failure = "encoder_error"
            raise HTTPException(
                status_code=503, detail="Энкодер временно недоступен; корпус не заменён",
            ) from error
        except (OSError, psycopg.OperationalError, psycopg.IntegrityError) as error:
            failure = "storage_error"
            raise HTTPException(
                status_code=503, detail="Хранилище временно недоступно; корпус не заменён",
            ) from error
        finally:
            logger.log(
                logging.INFO if status == "saved" else logging.WARNING,
                "theses_import import_id=%s mode=%s documents=%s status=%s duration_ms=%.1f error=%s",
                import_id, mode, len(cards), status, (perf_counter() - started) * 1000, failure,
            )
    return ReplaceThesesResponse(documents_count=len(cards), search_mode=mode)


@router.get(
    "/stats", response_model=StatsResponse,
    summary="Получить число работ и научных руководителей в каталоге",
    responses={503: {"description": "Каталог недоступен"}},
)
def stats(request: Request) -> dict[str, int]:
    storage = request.app.state.storage
    if storage is None:
        raise HTTPException(status_code=503, detail="Хранилище не инициализировано")
    try:
        return storage.catalog_stats()
    except psycopg.OperationalError as error:
        raise HTTPException(status_code=503, detail="Каталог временно недоступен") from error


@router.get(
    "/health", response_model=HealthResponse,
    summary="Проверить готовность поиска",
    description=(
        "200 означает, что корпус загружен и поиск готов. До импорта — 503. "
        "Проверка не обращается к Ollama."
    ),
    responses={503: {"model": NotReadyHealthResponse, "description": "Корпус не загружен"}},
)
def health(request: Request) -> HealthResponse | JSONResponse:
    service = request.app.state.search_service
    if service is None:
        encoder = request.app.state.encoder
        body = NotReadyHealthResponse(
            search_mode="hybrid" if encoder is not None else "bm25",
            embedding_model=encoder.model.identifier if encoder is not None else None,
        )
        return JSONResponse(status_code=503, content=body.model_dump())
    return HealthResponse.model_validate(service.health())
