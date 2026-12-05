-- The inverted index of keyword search: one row per word of each passage, keyed by the version first, so a search looks up
-- only the query's words in only the versions the person may read. Derived from `chunk_words` (and filled from it here for
-- passages counted before this table existed); like it, it only grows.

CREATE TABLE {schema}.chunk_terms (
  doc_id   text    NOT NULL,
  version  integer NOT NULL,
  term     text    NOT NULL,
  row_no   bigint  NOT NULL,
  tf       integer NOT NULL CHECK (tf > 0),
  n_words  integer NOT NULL CHECK (n_words >= 0),
  PRIMARY KEY (doc_id, version, term, row_no)
);

INSERT INTO {schema}.chunk_terms (doc_id, version, term, row_no, tf, n_words)
  SELECT w.doc_id, w.version, e.key, c.row_no, e.value::int, w.n_words
  FROM {schema}.chunk_words w JOIN {schema}.chunks c USING (doc_id, version, seq), jsonb_each_text(w.words) e;

CREATE TRIGGER chunk_terms_append_only BEFORE UPDATE OR DELETE ON {schema}.chunk_terms
  FOR EACH ROW EXECUTE FUNCTION {ns}.forbid_change();
CREATE TRIGGER chunk_terms_no_truncate BEFORE TRUNCATE ON {schema}.chunk_terms
  FOR EACH STATEMENT EXECUTE FUNCTION {ns}.forbid_change();
