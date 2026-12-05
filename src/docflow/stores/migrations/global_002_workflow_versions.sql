-- Workflow versions and releases. `workflows` stays the released version of each workflow (the pointer: one row per name);
-- every version ever kept is in `workflow_versions`, append-only; every release attempt is in `workflow_releases`.
-- A repository from before this migration holds one row per name and no pointer: that row is the released version, and
-- the migration says so in the log (released_by "migration"), so a restart keeps the rules that were in force.

CREATE TABLE {ns}.workflow_versions (
  name      text NOT NULL,
  sha256    text NOT NULL CHECK (length(sha256) = 64),
  yaml      text NOT NULL,
  kept_at   timestamptz NOT NULL DEFAULT clock_timestamp(),
  seq       bigserial,
  PRIMARY KEY (name, sha256)
);

CREATE TABLE {ns}.workflow_releases (
  seq    bigserial PRIMARY KEY,
  entry  jsonb NOT NULL
);

INSERT INTO {ns}.workflow_versions (name, sha256, yaml, kept_at)
SELECT name, sha256, yaml, loaded_at FROM {ns}.workflows ORDER BY loaded_at, name;

INSERT INTO {ns}.workflow_releases (entry)
SELECT jsonb_build_object('at', to_char(loaded_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'), 'workflow', name, 'sha256', sha256,
                          'previous_sha256', NULL, 'released_by', 'migration', 'accepted', true, 'reasons', '[]'::jsonb, 'impact', NULL)
FROM {ns}.workflows ORDER BY loaded_at, name;

-- Both are append-only: a kept version and a log entry are never changed or removed (only `workflows`, the pointer, moves).
CREATE FUNCTION {ns}.append_only() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION '% is append-only: a row is never changed or removed', TG_TABLE_NAME;
END
$$;

CREATE TRIGGER workflow_versions_append_only BEFORE UPDATE OR DELETE ON {ns}.workflow_versions
  FOR EACH ROW EXECUTE FUNCTION {ns}.append_only();
CREATE TRIGGER workflow_releases_append_only BEFORE UPDATE OR DELETE ON {ns}.workflow_releases
  FOR EACH ROW EXECUTE FUNCTION {ns}.append_only();
CREATE TRIGGER workflow_versions_no_truncate BEFORE TRUNCATE ON {ns}.workflow_versions
  FOR EACH STATEMENT EXECUTE FUNCTION {ns}.append_only();
CREATE TRIGGER workflow_releases_no_truncate BEFORE TRUNCATE ON {ns}.workflow_releases
  FOR EACH STATEMENT EXECUTE FUNCTION {ns}.append_only();

-- The released pointer can only name a version that is kept; a log entry's number `n` is unique (an entry is never silently lost).
ALTER TABLE {ns}.workflows ADD FOREIGN KEY (name, sha256) REFERENCES {ns}.workflow_versions (name, sha256);
CREATE UNIQUE INDEX workflow_releases_n ON {ns}.workflow_releases (((entry->>'n')::int));
