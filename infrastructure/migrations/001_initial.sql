CREATE TABLE cards (
    id TEXT COLLATE "C" PRIMARY KEY,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    url TEXT NOT NULL,
    keywords TEXT NOT NULL,
    author TEXT,
    year INTEGER
);
CREATE TABLE vectors (
    card_id TEXT COLLATE "C" PRIMARY KEY REFERENCES cards(id),
    vector BYTEA NOT NULL
);
CREATE TABLE index_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    kind TEXT NOT NULL CHECK (kind IN ('cards', 'snapshot')),
    metadata TEXT,
    CHECK ((kind = 'cards' AND metadata IS NULL)
        OR (kind = 'snapshot' AND metadata IS NOT NULL))
);
