"""The scaling studies of this package (PostgreSQL + pgvector; the article's cost numbers come from evalkit.doccost): how search, listing, read decisions and actions grow with the documents, their histories and the people.

    timing        keyword, semantic and hybrid search through the engine, 1/10/30/60 copies of one E5 world: StateGate against the
                  reference (every unit that holds a document the asker may read, searched whole), the filter's own cost, and
                  every stored version
    histories     longer histories at a fixed number of documents: cycles without (A) and with (B) a new version each time
    people        the visible set of every person as the number of people grows (in memory)
    actions       listing, search through the document service, refused and accepted actions with their writes, 1/10/30/60 copies
    parts         the parts of a study split over machines (timing, histories, actions), joined: per-pair timings pooled, the others per machine

Every module takes --out FILE.json to run and --show FILE.json to print the stored table.
"""
