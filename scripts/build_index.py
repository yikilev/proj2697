"""Построение поискового индекса в PostgreSQL из JSON или каталога ВКР."""

import argparse
import psycopg
from collections.abc import Sequence
from pathlib import Path

from config.settings import load_settings
from external.embedder import Encoder, EncoderError, OllamaEncoder
from infrastructure.storage import PostgresStorage
from services.indexing import prepare_index, read_corpus


def main(
    argv: Sequence[str] | None = None,
    *,
    encoder: Encoder | None = None,
    storage: PostgresStorage | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path,
        help="UTF-8 JSON-массив карточек; относительный путь от корня проекта, не от текущего каталога",
    )
    source.add_argument("--from-catalog", choices=("bm25", "hybrid"),
                        help="Построить выбранный индекс из каталога works в той же БД")
    parser.add_argument("--batch-size", type=int, default=32, help="Число карточек в батче (по умолчанию 32)")
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size должен быть положительным")

    owned_storage = None
    try:
        if storage is None:
            storage = owned_storage = PostgresStorage(load_settings().database_url)
        if args.input is None:
            cards = storage.read_catalog()
        else:
            cards = read_corpus(Path(__file__).resolve().parents[1] / args.input)

        if args.from_catalog == "bm25":
            storage.replace_cards(cards)
            print(f"Проиндексировано карточек: {len(cards)}")
        else:
            if encoder is None:
                settings = load_settings()
                encoder = OllamaEncoder(settings.ollama_base_url, settings.ollama_timeout_seconds)
            snapshot, result = prepare_index(cards, encoder=encoder, batch_size=args.batch_size)
            storage.replace_snapshot(snapshot)
            print(f"Проиндексировано карточек: {result.cards_count}; обрезано текстов: {result.truncated_count}")
    except (OSError, ValueError, EncoderError, psycopg.Error):
        parser.exit(2, "Индексация не выполнена: проверьте входные данные, модель и PostgreSQL.\n")
    finally:
        if owned_storage is not None:
            owned_storage.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
