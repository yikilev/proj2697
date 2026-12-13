from datetime import datetime

from fastapi.testclient import TestClient

from tests.conftest import ADMIN_HEADERS, TEST_ADMIN_TOKEN
from tests.test_auth import auth_client, auth_settings, finish_login, signing_key
from tests.test_http_import import card
from tests.test_search_service import FakeEncoder


PATH = "/me/saved-searches"


def test_saved_searches_newest_first_and_replay(auth_client, postgres):
    client, provider = auth_client
    client.app.state.storage = postgres
    finish_login(client, provider)
    csrf = {"X-CSRF-Token": client.get("/auth/me").json()["csrf_token"]}

    response = client.post(PATH, json={"query": "  Поиск  "}, headers=csrf)
    assert response.status_code == 201
    first = response.json()
    assert set(first) == {"id", "query", "search_mode", "top_k", "created_at"}
    assert first["query"] == "Поиск"
    assert first["search_mode"] == "bm25"
    assert first["top_k"] == 10

    params = {"query": "Описание", "search_mode": "hybrid", "top_k": 1}
    response = client.post(PATH, json=params, headers=csrf)
    assert response.status_code == 201
    second = response.json()
    assert second == {**params, "id": second["id"], "created_at": second["created_at"]}
    assert first["id"] != second["id"]
    assert datetime.fromisoformat(first["created_at"]) <= datetime.fromisoformat(second["created_at"])

    client.app.state.admin_token = TEST_ADMIN_TOKEN
    client.app.state.encoder = FakeEncoder()
    assert client.put("/theses", json={"cards": [card("new")]}, headers=ADMIN_HEADERS).status_code == 200
    response = client.get(PATH)
    assert response.headers["cache-control"] == "no-store"
    saved = response.json()
    assert saved == [second, first]
    for item in saved:
        body = {key: item[key] for key in ("query", "search_mode", "top_k")}
        result = client.post("/theses/search", json=body)
        assert result.status_code == 200
        assert result.json()["results"][0]["id"] == "new"
    assert client.get(PATH).json() == saved


def test_search_does_not_save_automatically(auth_client, postgres):
    client, provider = auth_client
    client.app.state.storage = postgres
    finish_login(client, provider)
    response = client.post("/theses/search", json={"query": "Поиск", "debug": True})
    assert response.status_code == 200
    assert response.json()["results"]
    assert client.get(PATH).json() == []


def test_saved_searches_session_csrf_and_ownership(auth_client, postgres):
    first, provider = auth_client
    first.app.state.storage = postgres
    first.app.state.admin_token = TEST_ADMIN_TOKEN
    body = {"query": "Поиск"}
    assert first.get(PATH, headers=ADMIN_HEADERS).status_code == 401
    assert first.post(PATH, json=body, headers=ADMIN_HEADERS).status_code == 401
    assert first.delete(f"{PATH}/1", headers=ADMIN_HEADERS).status_code == 401

    finish_login(first, provider)
    csrf = {"X-CSRF-Token": first.get("/auth/me").json()["csrf_token"]}
    second = TestClient(first.app, base_url="https://testserver", follow_redirects=False)
    provider.claims["sub"] = "second-user"
    finish_login(second, provider)
    second_csrf = {"X-CSRF-Token": second.get("/auth/me").json()["csrf_token"]}
    assert first.post(PATH, json=body).status_code == 403
    assert first.post(PATH, json=body, headers=second_csrf).status_code == 403
    saved = first.post(PATH, json=body, headers=csrf).json()
    url = f"{PATH}/{saved['id']}"
    assert first.delete(url).status_code == 403
    assert first.delete(url, headers=second_csrf).status_code == 403
    assert second.get(PATH).json() == []
    assert second.delete(url, headers=second_csrf).status_code == 204
    other = second.post(PATH, json=body, headers=second_csrf).json()
    assert first.get(PATH).json() == [saved]
    assert first.delete(url, headers=csrf).status_code == 204
    assert first.get(PATH).json() == []
    assert second.get(PATH).json() == [other]
    second.close()


def test_saved_search_validation(auth_client):
    client, provider = auth_client
    finish_login(client, provider)
    csrf = {"X-CSRF-Token": client.get("/auth/me").json()["csrf_token"]}
    for invalid in (
        {"query": " ! "}, {"query": "а" * 4001}, {"search_mode": "auto"},
        {"top_k": 0}, {"top_k": 101}, {"top_k": "10"}, {"debug": True}, {"owner_sub": "other"},
    ):
        response = client.post(PATH, json={"query": "ВКР", **invalid}, headers=csrf)
        assert response.status_code == 422
