"""Упорядоченные SQL-миграции: одна транзакция, блокировка, проверка истории."""

from hashlib import sha256
from pathlib import Path


MIGRATIONS = Path(__file__).with_suffix('')


def _scripts():
    return [(path.name, path.read_bytes()) for path in sorted(MIGRATIONS.glob('*.sql'))]


def _history(connection):
    if connection.execute("SELECT to_regclass('schema_migrations') AS table_name").fetchone()['table_name'] is None:
        return []
    return connection.execute('SELECT version, checksum FROM schema_migrations ORDER BY version').fetchall()


def _validate_history(history, scripts):
    expected = [(name, sha256(body).hexdigest()) for name, body in scripts]
    actual = [(row['version'], row['checksum']) for row in history]
    if actual != expected[:len(actual)]:
        raise ValueError('Unknown or modified schema migrations')


def check_schema(connection):
    scripts, history = _scripts(), _history(connection)
    _validate_history(history, scripts)
    if len(history) != len(scripts):
        raise ValueError('Schema migration required: python -m scripts.migrate')
    for table in ('cards', 'vectors', 'index_state', 'favorite_works', 'favorite_supervisors', 'saved_searches'):
        if connection.execute('SELECT to_regclass(%s) AS name', (table,)).fetchone()['name'] is None:
            raise ValueError('Incomplete PostgreSQL schema')


def migrate(storage):
    with storage.pool.connection() as connection:
        connection.execute('SELECT pg_advisory_xact_lock(2697, 1)')
        scripts, history = _scripts(), _history(connection)
        _validate_history(history, scripts)
        connection.execute('''CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY, checksum TEXT NOT NULL,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )''')
        for name, body in scripts[len(history):]:
            connection.execute(body.decode('utf-8'))
            connection.execute('INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s)',
                               (name, sha256(body).hexdigest()))
    return len(scripts) - len(history)
