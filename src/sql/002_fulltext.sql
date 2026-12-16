-- Add Full-text search

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS search tsvector
    GENERATED ALWAYS AS (
        setweight(to_tsvector('english', breadcrumb), 'A')
        || setweight(to_tsvector('english', text), 'B')
        -- Unstemmed copy that keeps words such as the "no" in --no-owner.
        || setweight(to_tsvector('simple', text), 'D')
    ) STORED;

CREATE INDEX IF NOT EXISTS chunks_search_idx ON chunks USING gin (search);