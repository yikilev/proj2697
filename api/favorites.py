"""Личное избранное пользователя OIDC."""

from fastapi import APIRouter, HTTPException, Request, Response

from api.auth import AUTH_HEADERS, Owner, WriteOwner
from api.schemas import FavoriteThesis
from domain.models import Supervisor


router = APIRouter(prefix="/me/favorites", tags=["favorites"])


@router.put("/theses/{thesis_id}", status_code=204)
def save_thesis(thesis_id: str, owner: WriteOwner, request: Request):
    if not request.app.state.storage.save_favorite_work(owner, thesis_id):
        raise HTTPException(404, "Работа не найдена")


@router.get("/theses", response_model=list[FavoriteThesis])
def favorite_theses(owner: Owner, request: Request, response: Response):
    response.headers.update(AUTH_HEADERS)
    rows = request.app.state.storage.favorite_theses(owner)
    service = request.app.state.search_service
    supervisors = request.app.state.storage.load_supervisors([row["id"] for row in rows])
    for row in rows:
        row["supervisors"] = supervisors.get(row["id"], [])
        if service is not None:
            card = service.get_thesis(row["id"])
            if card is not None:
                row.update(card.model_dump())
    return rows


@router.delete("/theses/{thesis_id}", status_code=204)
def remove_thesis(thesis_id: str, owner: WriteOwner, request: Request):
    request.app.state.storage.remove_favorite_work(owner, thesis_id)


@router.put("/supervisors/{id}", status_code=204)
def save_supervisor(id: int, owner: WriteOwner, request: Request):
    if not request.app.state.storage.save_favorite_supervisor(owner, id):
        raise HTTPException(404, "Преподаватель не найден")


@router.get("/supervisors", response_model=list[Supervisor])
def favorite_supervisors(owner: Owner, request: Request, response: Response):
    response.headers.update(AUTH_HEADERS)
    return request.app.state.storage.favorite_supervisors(owner)


@router.delete("/supervisors/{id}", status_code=204)
def remove_supervisor(id: int, owner: WriteOwner, request: Request):
    request.app.state.storage.remove_favorite_supervisor(owner, id)
