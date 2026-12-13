CREATE TABLE favorite_works (
    owner_sub text NOT NULL,
    work_id bigint NOT NULL REFERENCES works(id) ON DELETE CASCADE,
    PRIMARY KEY (owner_sub, work_id)
);

CREATE TABLE favorite_supervisors (
    owner_sub text NOT NULL,
    supervisor_id bigint NOT NULL REFERENCES supervisors(id) ON DELETE CASCADE,
    PRIMARY KEY (owner_sub, supervisor_id)
);
