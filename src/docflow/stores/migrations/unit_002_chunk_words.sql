-- The words of each passage, counted once when its version is stored: a keyword search reads these counts instead of
-- splitting every visible passage into words again at every query. A passage never changes, so neither do its counts.
-- `words` maps each word (as `search_index.words` splits breadcrumb + " " + content) to how often it occurs; `n_words` is their sum.
-- A row is added for a passage stored before this table existed the first time a search needs it (see `_PostgresIndex.search`).

CREATE TABLE {schema}.chunk_words (
  doc_id     text    NOT NULL,
  version    integer NOT NULL,
  seq        integer NOT NULL,
  n_words    integer NOT NULL CHECK (n_words >= 0),
  words      jsonb   NOT NULL,
  PRIMARY KEY (doc_id, version, seq),
  FOREIGN KEY (doc_id, version, seq) REFERENCES {schema}.chunks (doc_id, version, seq)
);

CREATE TRIGGER chunk_words_append_only BEFORE UPDATE OR DELETE ON {schema}.chunk_words
  FOR EACH ROW EXECUTE FUNCTION {ns}.forbid_change();
CREATE TRIGGER chunk_words_no_truncate BEFORE TRUNCATE ON {schema}.chunk_words
  FOR EACH STATEMENT EXECUTE FUNCTION {ns}.forbid_change();
