"""Согласованные снимки индекса и единственное рабочее хранилище PostgreSQL."""

import json
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from domain.annotation import split_annotation
from domain.models import RequiredText, Supervisor, Thesis
from external.embedder import ModelDescription, validate_vectors


CATALOG_THESIS_ID = "u.code || '-' || w.source_work_id"


class IndexMetadata(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    model: ModelDescription
    text_preparation_version: RequiredText


@dataclass(frozen=True)
class IndexSnapshot:
    cards: tuple[Thesis, ...]
    vector_ids: tuple[str, ...]
    vectors: NDArray[np.float32]
    metadata: IndexMetadata
    # vectors[i] принадлежит vector_ids[i], независимо от порядка cards.
    # Снимок передаётся целиком; его содержимое после передачи не изменяют.


class IndexStorage(Protocol):
    def catalog_stats(self) -> dict[str, int]:
        ...

    def load_supervisors(self, thesis_ids: list[str]) -> dict[str, list[Supervisor]]:
        ...

    def load_snapshot(self) -> IndexSnapshot | None:
        """Прочитать карточки, векторы и метаданные одной согласованной версии.

        None означает отсутствие индекса. Ошибки чтения не маскируются.
        """
        ...

    def replace_snapshot(self, snapshot: IndexSnapshot) -> None:
        """Атомарно заменить весь индекс, сохранив прежний при ошибке.

        Все части записываются одной транзакцией.
        """
        ...


class _Connection(psycopg.Connection):
    @classmethod
    def connect(cls, *args, **kwargs):
        # Pool logs connection failures in its worker threads. Never log DSN details.
        try:
            return super().connect(*args, **kwargs)
        except psycopg.Error:
            raise psycopg.OperationalError("PostgreSQL connection failed") from None


class PostgresStorage:
    """Пул на срок жизни приложения; float32 little-endian в BYTEA, поиск в памяти."""

    def __init__(self, database_url: str):
        self.pool = ConnectionPool(
            database_url, connection_class=_Connection,
            min_size=1, max_size=4, timeout=10, open=False,
            kwargs={"row_factory": dict_row, "connect_timeout": 5},
        )
        try:
            self.pool.open(wait=True, timeout=10)
        except Exception:
            self.pool.close()
            raise

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def _transaction(self, *, write: bool):
        with self.pool.connection() as connection:
            if write:
                # Serialize corpus replacements across connections.
                connection.execute("SELECT pg_advisory_xact_lock(2697, 2)")
            else:
                connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            from infrastructure.migrations import check_schema
            check_schema(connection)
            yield connection

    @staticmethod
    def _validate_cards(cards: tuple[Thesis, ...]) -> tuple[Thesis, ...]:
        cards = tuple(Thesis.model_validate(card.model_dump()) for card in cards)
        if not cards:
            raise ValueError("Corpus must not be empty")
        if len({card.id for card in cards}) != len(cards):
            raise ValueError("Card IDs must be unique")
        return cards

    def replace_cards(self, cards: tuple[Thesis, ...]) -> None:
        """Заменить непустой корпус, атомарно удалив векторы и метаданные."""
        self._replace(self._validate_cards(cards), None)

    def replace_snapshot(self, snapshot: IndexSnapshot) -> None:
        cards = self._validate_cards(snapshot.cards)
        metadata = IndexMetadata.model_validate(snapshot.metadata.model_dump())
        if metadata.model.normalization != "l2":
            raise ValueError("Index vectors must be L2-normalized")
        if len(set(snapshot.vector_ids)) != len(snapshot.vector_ids):
            raise ValueError("Vector IDs must be unique")
        if set(snapshot.vector_ids) != {card.id for card in cards}:
            raise ValueError("Card IDs and vector IDs must match")
        vectors = validate_vectors(
            snapshot.vectors, shape=(len(cards), metadata.model.dimension),
        )
        self._replace(cards, IndexSnapshot(cards, snapshot.vector_ids, vectors, metadata))

    def _replace(
        self, cards: tuple[Thesis, ...], snapshot: IndexSnapshot | None,
    ) -> None:
        with self._transaction(write=True) as connection, connection.cursor() as cursor:
            connection.execute("DELETE FROM vectors")
            connection.execute("DELETE FROM index_state")
            connection.execute("DELETE FROM cards")
            cursor.executemany(
                "INSERT INTO cards (id, title, abstract, url, keywords, author, year) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (card.id, card.title, card.abstract, str(card.url),
                     json.dumps(card.keywords, ensure_ascii=False), card.author, card.year)
                    for card in cards
                ],
            )
            if snapshot is not None:
                cursor.executemany(
                    "INSERT INTO vectors (card_id, vector) VALUES (%s, %s)",
                    [
                        (card_id, vector.astype("<f4").tobytes())
                        for card_id, vector in zip(snapshot.vector_ids, snapshot.vectors)
                    ],
                )
            connection.execute(
                "INSERT INTO index_state (id, kind, metadata) VALUES (1, %s, %s)",
                ("cards", None) if snapshot is None else
                ("snapshot", snapshot.metadata.model_dump_json()),
            )

    def read_catalog(self) -> tuple[Thesis, ...]:
        with self._transaction(write=False) as connection:
            rows = connection.execute(f"""
                SELECT {CATALOG_THESIS_ID} AS id, w.title,
                       w.annotation AS abstract, w.work_keywords AS keywords,
                       w.author_name AS author, w.defense_year AS year, w.source_url AS url
                FROM works AS w JOIN universities AS u ON u.id = w.university_id
                ORDER BY w.id
            """).fetchall()
        cards = []
        for row in rows:
            if row["keywords"] is None and row["abstract"] is not None:
                row["abstract"], row["keywords"] = split_annotation(row["abstract"])
            cards.append(Thesis.model_validate(row))
        return tuple(cards)

    def catalog_stats(self) -> dict[str, int]:
        with self.pool.connection() as connection:
            return connection.execute("""
                SELECT (SELECT COUNT(*) FROM works) AS works_count,
                       (SELECT COUNT(*) FROM supervisors) AS supervisors_count
            """).fetchone()

    def load_supervisors(self, thesis_ids: list[str]) -> dict[str, list[Supervisor]]:
        if not thesis_ids:
            return {}
        with self.pool.connection() as connection:
            rows = connection.execute(f"""
                SELECT {CATALOG_THESIS_ID} AS thesis_id, s.id, s.full_name, s.profile_url
                FROM works AS w
                JOIN universities AS u ON u.id = w.university_id
                JOIN work_supervisors AS ws ON ws.work_id = w.id
                JOIN supervisors AS s ON s.id = ws.supervisor_id
                WHERE ({CATALOG_THESIS_ID}) = ANY(%s)
                ORDER BY thesis_id, ws.supervisor_order, s.id
            """, (thesis_ids,)).fetchall()
        supervisors: dict[str, list[Supervisor]] = {}
        for row in rows:
            thesis_id = row.pop("thesis_id")
            supervisors.setdefault(thesis_id, []).append(Supervisor.model_validate(row))
        return supervisors

    def load_cards(self, *, validate_snapshot: bool = True) -> tuple[Thesis, ...] | None:
        with self._transaction(write=False) as connection:
            loaded = self._read(connection, validate_snapshot=validate_snapshot)
        return None if loaded is None else loaded[0]

    def load_snapshot(self) -> IndexSnapshot | None:
        with self._transaction(write=False) as connection:
            loaded = self._read(connection)
        return None if loaded is None else loaded[1]

    @staticmethod
    def _read(connection, *, validate_snapshot: bool = True):
        states = connection.execute("SELECT id, kind, metadata FROM index_state").fetchall()
        card_rows = connection.execute(
            'SELECT id, title, abstract, url, keywords, author, year FROM cards ORDER BY id COLLATE "C"'
        ).fetchall()
        if not states and not card_rows:
            if connection.execute("SELECT 1 FROM vectors LIMIT 1").fetchone():
                raise ValueError("Vectors without index state")
            return None
        rows = None if not validate_snapshot else connection.execute(
            'SELECT card_id, vector FROM vectors ORDER BY card_id COLLATE "C"'
        ).fetchall()
        if len(states) != 1 or states[0]["id"] != 1:
            raise ValueError("Invalid index state: expected one state record")
        state = states[0]
        cards = tuple(
            Thesis.model_validate({**dict(row), "keywords": json.loads(row["keywords"])})
            for row in card_rows
        )
        if not cards or len({card.id for card in cards}) != len(cards):
            raise ValueError("Stored corpus must be nonempty with unique IDs")
        if any(card.id != row["id"] for card, row in zip(cards, card_rows)):
            raise ValueError("Stored card IDs must be canonical")
        if state["kind"] == "cards":
            if state["metadata"] is not None:
                raise ValueError("Cards-only state contains model metadata")
        elif state["kind"] != "snapshot" or state["metadata"] is None:
            raise ValueError("Invalid full index state or missing metadata")
        if rows is None:
            return cards, None
        if state["kind"] == "cards":
            if rows:
                raise ValueError("Cards-only state contains vectors or model metadata")
            return cards, None
        metadata = IndexMetadata.model_validate_json(state["metadata"])
        if metadata.model.normalization != "l2":
            raise ValueError("Stored vectors must be L2-normalized")
        vector_ids = tuple(row["card_id"] for row in rows)
        if len(set(vector_ids)) != len(vector_ids) or set(vector_ids) != {card.id for card in cards}:
            raise ValueError("Stored card IDs and vector IDs must match uniquely")
        dimension = metadata.model.dimension
        # Сначала сверяем длины BYTEA: повреждённая размерность не должна
        # приводить к выделению произвольно большой матрицы.
        for row in rows:
            blob = row["vector"]
            if not isinstance(blob, bytes) or len(blob) != dimension * 4:
                raise ValueError(f"Invalid float32 BYTEA for card {row['card_id']!r}")
        vectors = np.empty((len(rows), dimension), dtype=np.float32)
        for i, row in enumerate(rows):
            vectors[i] = np.frombuffer(row["vector"], dtype="<f4")
        vectors = validate_vectors(vectors, shape=(len(rows), dimension))
        return cards, IndexSnapshot(cards, vector_ids, vectors, metadata)

    def save_favorite_work(self, owner: str, thesis_id: str) -> bool:
        with self.pool.connection() as conn:
            work = conn.execute(
                f"""SELECT w.id FROM works w JOIN universities u ON u.id = w.university_id
                    WHERE ({CATALOG_THESIS_ID}) = %s FOR KEY SHARE OF w""", (thesis_id,),
            ).fetchone()
            if work is None:
                return False
            conn.execute(
                "INSERT INTO favorite_works (owner_sub, work_id) VALUES (%s, %s) ON CONFLICT DO NOTHING",
                (owner, work["id"]),
            )
            return True

    def favorite_theses(self, owner: str) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute(f"""
                SELECT {CATALOG_THESIS_ID} AS id, w.title, w.annotation AS abstract, w.source_url AS url,
                       COALESCE(w.work_keywords, ARRAY[]::text[]) AS keywords, w.author_name AS author,
                       w.defense_year AS year
                FROM favorite_works f JOIN works w ON w.id = f.work_id
                JOIN universities u ON u.id = w.university_id
                WHERE f.owner_sub = %s
            """, (owner,)).fetchall()

    def remove_favorite_work(self, owner: str, thesis_id: str) -> None:
        with self.pool.connection() as conn:
            conn.execute(f"""
                DELETE FROM favorite_works f USING works w JOIN universities u ON u.id = w.university_id
                WHERE f.owner_sub = %s AND f.work_id = w.id AND ({CATALOG_THESIS_ID}) = %s
            """, (owner, thesis_id))

    def save_favorite_supervisor(self, owner: str, supervisor_id: int) -> bool:
        with self.pool.connection() as conn:
            supervisor = conn.execute(
                "SELECT id FROM supervisors WHERE id = %s FOR KEY SHARE", (supervisor_id,),
            ).fetchone()
            if supervisor is None:
                return False
            conn.execute("""
                INSERT INTO favorite_supervisors (owner_sub, supervisor_id)
                VALUES (%s, %s) ON CONFLICT DO NOTHING
            """, (owner, supervisor_id))
            return True

    def favorite_supervisors(self, owner: str) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute("""
                SELECT s.id, s.full_name, s.profile_url
                FROM favorite_supervisors f JOIN supervisors s ON s.id = f.supervisor_id
                WHERE f.owner_sub = %s
            """, (owner,)).fetchall()

    def remove_favorite_supervisor(self, owner: str, supervisor_id: int) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM favorite_supervisors WHERE owner_sub = %s AND supervisor_id = %s",
                         (owner, supervisor_id))

    def save_search(self, owner: str, query: str, search_mode: str, top_k: int) -> dict:
        with self.pool.connection() as conn:
            return conn.execute("""
                INSERT INTO saved_searches (owner_sub, query, search_mode, top_k)
                VALUES (%s, %s, %s, %s)
                RETURNING id, query, search_mode, top_k, created_at
            """, (owner, query, search_mode, top_k)).fetchone()

    def saved_searches(self, owner: str) -> list[dict]:
        with self.pool.connection() as conn:
            return conn.execute("""
                SELECT id, query, search_mode, top_k, created_at
                FROM saved_searches WHERE owner_sub = %s
                ORDER BY created_at DESC, id DESC
            """, (owner,)).fetchall()

    def remove_saved_search(self, owner: str, search_id: int) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM saved_searches WHERE owner_sub = %s AND id = %s", (owner, search_id))
