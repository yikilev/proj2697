from fastapi.testclient import TestClient

from tests.conftest import ADMIN_HEADERS, TEST_ADMIN_TOKEN
from tests.test_auth import auth_client, auth_settings, finish_login, signing_key
from tests.test_http_import import card


def test_personal_favorites(auth_client, postgres):
    first, provider = auth_client
    first.app.state.storage = postgres
    first.app.state.admin_token = TEST_ADMIN_TOKEN
    with postgres.pool.connection() as conn:
        university = conn.execute("""
            INSERT INTO universities (code, name) VALUES ('hse', 'Тестовый вуз') RETURNING id
        """).fetchone()["id"]
        work = conn.execute("""
            INSERT INTO works (university_id, source_work_id, title, defense_year, parser_version)
            VALUES (%s, '42', 'Работа из каталога', 2025, 'test') RETURNING id
        """, (university,)).fetchone()["id"]
        supervisor = conn.execute("""
            INSERT INTO supervisors (university_id, full_name, normalized_name, profile_url)
            VALUES (%s, 'Тестовый руководитель', 'тестовый руководитель', 'https://example.org/profile')
            RETURNING id, full_name, profile_url
        """, (university,)).fetchone()
        conn.execute("""
            INSERT INTO work_supervisors (work_id, supervisor_id, raw_name) VALUES (%s, %s, %s)
        """, (work, supervisor["id"], supervisor["full_name"]))

    index_card = card("hse-42")
    assert first.put("/theses", json={"cards": [index_card]}, headers=ADMIN_HEADERS).status_code == 200
    hit = first.post("/theses/search", json={"query": "Поиск"}).json()["results"][0]
    detail = first.get(f"/theses/{hit['id']}").json()
    assert detail == {**index_card, "supervisors": [supervisor]}
    paths = [
        ("/me/favorites/theses", hit["id"], detail),
        ("/me/favorites/supervisors", detail["supervisors"][0]["id"], supervisor),
    ]
    for path, obj_id, _ in paths:
        assert first.get(path, headers=ADMIN_HEADERS).status_code == 401
        for method in ("PUT", "DELETE"):
            assert first.request(method, f"{path}/{obj_id}", headers=ADMIN_HEADERS).status_code == 401

    finish_login(first, provider)
    csrf = {"X-CSRF-Token": first.get("/auth/me").json()["csrf_token"]}
    second = TestClient(first.app, base_url="https://testserver", follow_redirects=False)
    provider.claims["sub"] = "second-user"
    finish_login(second, provider)
    second_csrf = {"X-CSRF-Token": second.get("/auth/me").json()["csrf_token"]}
    assert first.put("/theses", json={"cards": [index_card]}, headers=csrf).status_code == 401
    first.app.state.admin_token = None
    for path, obj_id, item in paths:
        url = f"{path}/{obj_id}"
        assert first.put(url).status_code == 403
        assert first.put(url, headers=second_csrf).status_code == 403
        assert first.get(path).json() == []
        assert first.put(url, headers=csrf).status_code == 204
        assert first.put(url, headers=csrf).status_code == 204
        assert first.put(f"{path}/999999", headers=csrf).status_code == 404
        assert first.delete(url).status_code == 403
        assert second.get(path).json() == []
        assert second.delete(url, headers={**second_csrf, "X-User-Id": "user-123"}).status_code == 204
        assert second.put(url, headers=second_csrf).status_code == 204
        assert second.get(path).json() == [item]
        assert second.delete(url, headers=second_csrf).status_code == 204
        assert second.get(path).json() == []
        response = first.get(path)
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == [item]
    second.close()

    first.app.state.admin_token = TEST_ADMIN_TOKEN
    for replacement in (card("another"), card("hse-42", "Новое название")):
        assert first.put("/theses", json={"cards": [replacement]}, headers=ADMIN_HEADERS).status_code == 200
        saved, = first.get("/me/favorites/theses").json()
        assert saved["id"] == "hse-42" and saved["supervisors"] == [supervisor]
        if replacement["id"] == "another":
            assert saved["title"] == "Работа из каталога"
        else:
            assert saved == first.get("/theses/hse-42").json()
            assert saved["title"] == "Новое название"

    for path, obj_id, _ in paths:
        assert first.delete(f"{path}/{obj_id}", headers=csrf).status_code == 204
        assert first.get(path).json() == []
