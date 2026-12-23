-- Server-side conversation sessions: one per user, at most 10 turns.
-- Apply as the table owner. Safe to run more than once.

BEGIN;

CREATE TABLE IF NOT EXISTS sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    -- Clerk user id. UNIQUE enforces one session per user.
    user_id text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS turns (
    session_id uuid NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    -- The range check and primary key together cap a session at 10 turns.
    turn_number smallint NOT NULL CHECK (turn_number BETWEEN 1 AND 10),
    question text NOT NULL CHECK (char_length(question) BETWEEN 1 AND 2000),
    answer text NOT NULL,
    answered boolean NOT NULL,
    -- Cited pages, so a reloaded session can show its links again.
    sources jsonb NOT NULL DEFAULT '[]',
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (session_id, turn_number)
);

DO $$
DECLARE
    other_role text;
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'rag_sessions') THEN
        -- No password here: set it separately with \password.
        CREATE ROLE rag_sessions LOGIN;
    END IF;

    -- Conversations are private: undo any default grants to the other roles.
    FOREACH other_role IN ARRAY ARRAY['rag_api', 'rag_loader'] LOOP
        IF EXISTS (SELECT FROM pg_roles WHERE rolname = other_role) THEN
            EXECUTE format('REVOKE ALL ON sessions, turns FROM %I', other_role);
        END IF;
    END LOOP;
END
$$;

GRANT SELECT, INSERT, DELETE ON sessions, turns TO rag_sessions;

DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO rag_sessions', current_database());
END
$$;
GRANT USAGE ON SCHEMA public TO rag_sessions;

COMMIT;