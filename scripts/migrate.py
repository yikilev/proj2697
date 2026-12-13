"""Применить миграции схемы к PostgreSQL из DATABASE_URL."""
import argparse
from contextlib import closing

import psycopg

from config.settings import load_settings
from infrastructure.migrations import migrate
from infrastructure.storage import PostgresStorage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        with closing(PostgresStorage(load_settings().database_url)) as storage:
            count = migrate(storage)
    except (psycopg.Error, ValueError):
        parser.exit(1, 'Миграция не выполнена: проверьте DATABASE_URL, доступ и историю схемы.\n')
    print(f'Применено миграций: {count}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
