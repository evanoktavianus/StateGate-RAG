-- Look up the inverted index by word first: keyword search asks for a few words among the versions a person may read, and the
-- primary key (doc_id, version, term, row_no) cannot be searched by word, so PostgreSQL read the whole table. With this index it
-- reads only the rows of the query's words. Nothing else changes; the table stays append-only.

CREATE INDEX chunk_terms_by_term ON {schema}.chunk_terms (term, doc_id, version) INCLUDE (row_no, tf, n_words);
