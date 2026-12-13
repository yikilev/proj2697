"""Поисковые запросы, сохранённые пользователем."""

from fastapi import APIRouter, Request, Response

from api.auth import AUTH_HEADERS, Owner, WriteOwner
from api.schemas import SavedSearch, SearchParameters


router = APIRouter(prefix="/me/saved-searches", tags=["saved-searches"])


@router.post("", response_model=SavedSearch, status_code=201)
def save_search(body: SearchParameters, owner: WriteOwner, request: Request, response: Response):
    response.headers.update(AUTH_HEADERS)
    return request.app.state.storage.save_search(owner, body.query, body.search_mode, body.top_k)


@router.get("", response_model=list[SavedSearch])
def saved_searches(owner: Owner, request: Request, response: Response):
    response.headers.update(AUTH_HEADERS)
    return request.app.state.storage.saved_searches(owner)


@router.delete("/{id}", status_code=204)
def remove_saved_search(id: int, owner: WriteOwner, request: Request):
    request.app.state.storage.remove_saved_search(owner, id)
