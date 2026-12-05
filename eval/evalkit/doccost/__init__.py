"""Two timing tests of StateGate's access control in front of the PostgreSQL + pgvector search.

Cost against the number of documents: how the time of the access check, and what access control adds to a search request, grow with
the number of documents while the history length and the people stay fixed (x1, x10 snapshots; x100 by copies, `copies`).

Cost against the length of histories: the x1 collection with every document's history lengthened by loops of real workflow actions
(histories.py), the same pairs timed by stage; the x-axis is the measured mean number of history entries per document.

Both time, per (question, asker) pair, every read access point: the Document service's search (keyword, vector, hybrid), list, open
and open of a named version (each allowed and refused), and the agent's read tools called directly with no model, by stage (run.py, stages.py), on blocks of one fixed ordered pair list (pairs.py), and report a precision for every measure (stats.py);
the join merges the blocks of a size and reports the precision after each block (join.py).

What a snapshot is
------------------
A size's snapshot folder (for example union_snap_daef3c6_x1 and union_snap_daef3c6_x10) holds:

  snap.tar.zst          a whole PostgreSQL 18 data directory and the collection's version files, packed with `tar -C /` from the paths
                        named in where.json (data_directory, e.g. /data/pg/18; files, e.g. /data/unionfiles; in a combined snapshot also
                        latest_files) after a clean stop of the cluster (scripts/union_snapshot.sh, scripts/union_combined.sh: save);
  snap.sha256           the archive's sha256;
  where.json            those paths, the PostgreSQL major version and the cluster name;
  build.json or build_combined.json
                        the build record: the namespace of the collection (e.g. "union"), its size, documents, people, workspaces, the
                        digest of the World loaded from it (world_digest) and of every table and version file (db_digest);
  manifest.tgz          (from x2) the manifest of the generated documents; not needed here.

The collection inside is a repository namespace (docflow/stores/postgres_repository.py): the schema `<ns>` (people, workspaces,
workflows, release log, units, document_units) and one schema per unit `<ns>_u_<unit>_<hash>` (documents, versions, chunks with the
1536-number vectors, history, chunk_words, chunk_terms). A combined snapshot also holds `<ns>_latest`, which this test never searches.

How it is restored and loaded
-----------------------------
The archive is a physical copy of a cluster, not a dump: it cannot be loaded into a database of a cluster that is running. The
project's own scripts restore it by stopping the machine's cluster and replacing its data directory (scripts/union_snapshot.sh
restore SNAPDIR), which is right on a machine of its own and wrong on a shared one. This package's `restore` unpacks it under a
folder of its own and starts it as a private cluster on a port of its own, touching no other cluster:

    python -m evalkit.doccost size    --snapshot SNAPDIR                               # bytes it unpacks to; nothing written
    python -m evalkit.doccost restore --snapshot SNAPDIR --root DIR --port 5491 [--dry-run]
    DSN="host=DIR/sock port=5491 user=postgres dbname=<the database holding the namespace>"
    python -m evalkit.doccost load    --dsn "$DSN" --namespace union --files DIR/data/unionfiles --build SNAPDIR/build.json

`load` reads the World with the engine's loader (`docflow.stores.world_store.load_world`, release rights "anyone", as the union
studies load it) and checks its digest against the build record's world_digest.

Commands (one process each; `--help` on every one)
--------------------------------------------------
    size, restore      a snapshot (above)
    synth              a small synthetic collection from eval/data/documents, written by the engine's writer (development and tests)
    load               load and describe a collection
    copies             x100: factor-1 copies of every document of a restored collection, inside PostgreSQL (copies.py)
    check-copies       every person x every copy (or a sample): the copy is decided as its original
    pairs              choose the fixed (question, asker) pairs once (pairs.py); every size reads the same file
    references         build each asker's permitted-only reference, check one request per mode against it, drop it (sizing; not timed)
    run                the document test at one size on one block of pairs, one JSON (run.py)
    history-loops      the loop of every workflow and state, and the documents of a collection in each
    history-run        the history test at one multiplier on the x1 collection, one JSON (run.py, histories.py)
    serve              one engine server process on a loopback socket: the engine's HTTP application over a collection (httpserve.py)
    http-run           the test of one size over HTTP: starts the normal servers (timers on, off), the reference servers per asker, and
                       times every request as their client (httpclient.py); the way the timed requests are issued
    join               the per-size JSON files (blocks merged) into one table, precision by block and log-log slopes (join.py)
    precision          per size, whether every measure's interval half-width is within a target (default 5%), and the worst
    sizes              one process per size for a list of sizes given on the command line (documents: LABEL=DSN|NS|FILES; histories: LABEL=MULTIPLIER)
    drop               drop a namespace this package made

Modules: store (SQL helpers), collection (load, synthetic, snapshot restore), copies, pairs, reference (permitted-only reference), histories,
stages (the request timed by stage), run, stats, join, record (what every output records). No model is called anywhere: question
vectors are the stored ones (eval/data/questions/embeddings.f32).
"""
