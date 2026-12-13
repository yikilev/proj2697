CREATE TABLE saved_searches (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    owner_sub text NOT NULL,
    query text NOT NULL CHECK (char_length(query) BETWEEN 1 AND 4000),
    search_mode text NOT NULL CHECK (search_mode IN ('bm25', 'hybrid')),
    top_k integer NOT NULL CHECK (top_k BETWEEN 1 AND 100),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX saved_searches_owner_created_idx ON saved_searches (owner_sub, created_at DESC, id DESC);
