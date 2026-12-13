from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient

from main import create_app
from tests.test_http_import import card


def test_search_and_detail_return_ordered_supervisors(postgres, admin_token):
    with postgres.pool.connection() as connection:
        connection.execute("""
            INSERT INTO universities (id, code, name) OVERRIDING SYSTEM VALUE
                VALUES (1, 'hse', 'ВШЭ'), (2, 'msu', 'МГУ');
            INSERT INTO works (id, university_id, source_work_id, title, defense_year, parser_version)
                OVERRIDING SYSTEM VALUE VALUES (31, 1, '42', 'Работа', 2026, '1'),
                                               (32, 2, '42', 'Работа', 2026, '1'),
                                               (33, 1, '43', 'Работа', 2026, '1');
            INSERT INTO supervisors (id, university_id, full_name, normalized_name, profile_url)
                OVERRIDING SYSTEM VALUE VALUES (7, 1, 'Анна Волкова', 'анна волкова', 'https://example.org/anna'),
                                               (9, 1, 'Олег Смирнов', 'олег смирнов', NULL),
                                               (8, 2, 'Анна Волкова', 'анна волкова', NULL);
            INSERT INTO work_supervisors (work_id, supervisor_id, supervisor_order, raw_name)
                VALUES (31, 7, 2, 'Волкова'), (31, 9, 1, 'Смирнов'), (32, 8, 1, 'Волкова');
        """)
    expected = {
        "hse-42": [
            {"id": 9, "full_name": "Олег Смирнов", "profile_url": None},
            {"id": 7, "full_name": "Анна Волкова", "profile_url": "https://example.org/anna"},
        ],
        "json-only": [],
        "hse-43": [],
        "msu-42": [{"id": 8, "full_name": "Анна Волкова", "profile_url": None}],
    }
    with TestClient(create_app()) as client:
        cards = [card("hse-43"), card("json-only"), card("msu-42", "Поиск радио"), card("hse-42")]
        assert client.put("/theses", json={"cards": cards}, headers=admin_token).status_code == 200
        query = {"query": "Поиск радио"}
        with patch.object(psycopg.Connection, "execute", autospec=True,
                          side_effect=psycopg.Connection.execute) as execute:
            response = client.post("/theses/search", json=query)
            assert response.status_code == 200
            execute.assert_called_once()
        plain = response.json()
        assert plain["count"] == 4
        assert [hit["id"] for hit in plain["results"]] == ["msu-42", "hse-42", "hse-43", "json-only"]
        debug_response = client.post("/theses/search", json={**query, "debug": True})
        assert debug_response.status_code == 200
        hits = zip(plain["results"], debug_response.json()["results"], strict=True)
        for rank, (hit, debug_hit) in enumerate(hits, 1):
            assert hit["score"] == 1 / (60 + rank)
            assert hit["supervisors"] == expected[hit["id"]]
            assert debug_hit["bm25_rank"] == rank
            assert debug_hit["bm25_score"] is not None
            assert debug_hit["semantic_rank"] is debug_hit["semantic_score"] is None
            assert {key: debug_hit[key] for key in hit} == hit
            detail = client.get(f"/theses/{hit['id']}")
            assert detail.status_code == 200
            assert detail.json() == {key: value for key, value in hit.items() if key != "score"}
