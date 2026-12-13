-- Каталог может уже существовать после восстановления vkr_dump.sql.
CREATE TABLE IF NOT EXISTS universities (
    id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code text NOT NULL UNIQUE,
    name text NOT NULL
);

CREATE TABLE IF NOT EXISTS degree_levels (
    id smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code text NOT NULL UNIQUE,
    name text NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS works (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    university_id smallint NOT NULL REFERENCES universities(id),
    source_work_id text NOT NULL,
    title text NOT NULL,
    author_name text,
    defense_year smallint NOT NULL,
    degree_level_id smallint REFERENCES degree_levels(id),
    unit text,
    program text,
    program_code text,
    grade smallint,
    annotation text,
    work_keywords text[],
    source_url text,
    full_text_url text,
    parser_version text NOT NULL,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_works_univ_source_id UNIQUE (university_id, source_work_id)
);

CREATE TABLE IF NOT EXISTS supervisors (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    university_id smallint NOT NULL REFERENCES universities(id),
    source_supervisor_id text,
    full_name text NOT NULL,
    normalized_name text NOT NULL,
    academic_degree text,
    academic_title text,
    profile_url text,
    parser_version text,
    fetched_at timestamptz
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_supervisors_univ_source_id
    ON supervisors (university_id, source_supervisor_id) WHERE source_supervisor_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_supervisors_univ_unlinked_name
    ON supervisors (university_id, normalized_name) WHERE source_supervisor_id IS NULL;

CREATE TABLE IF NOT EXISTS work_supervisors (
    work_id bigint NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    supervisor_id bigint NOT NULL REFERENCES supervisors(id) ON DELETE RESTRICT,
    supervisor_order smallint NOT NULL DEFAULT 1,
    raw_name text NOT NULL,
    PRIMARY KEY (work_id, supervisor_id)
);
