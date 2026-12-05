# Keys of the E5 retrieval-utility numbers

Every number about the retrieval utility of one condition is written under a stable dotted key. A run of `python -m evalkit.retrieval_utility --json FILE` writes the flat object `numbers` into the result (next to the existing
structure) and `<stem>_numbers.csv` (key,value) next to it; `python -m evalkit.retrieval_utility --numbers FILE [--condition NAME]` writes `<stem>_numbers.json` (`{"numbers": {...}}`) and `<stem>_numbers.csv` from a stored result without a run. The paired differences
with their intervals, the primary metric, the label sensitivity and the audit are in `E5_STATS_KEYS.md`. A value is a number, bool, string or null, never NaN; a null value has the key `<key>.reason` with the reason. `tests/test_e5_keys.py` builds a small input,
collects the key patterns that the code writes (each dimension value replaced by its placeholder) and fails when the set differs from the patterns in the table below, so a key that is added or removed must be added to or removed from this table.

Placeholders. `{condition}`: `access_control` (the service's search on the view of the asker), `every_version` (no access control, every version of every document: `--no-filter`), `newest_version` (no access control, only the newest version of every document of the corpus:
`--latest-only`; the readable-version variants of the metrics are in every condition). `{group}`: `working_documents` (the synthetic documents), `regulations`, `all` (both). `{form}`: `original` (the question as written), `paraphrase` (its three paraphrases, pooled).
`{mode}`: `keyword`, `semantic`, `hybrid`. `{metric}`: one of the sixteen means `doc_recall@5`, `doc_recall@10`, `doc_precision@5`, `doc_precision@10`, `doc_recall_readable@5`, `doc_recall_readable@10`, `doc_precision_readable@5`, `doc_precision_readable@10`,
`evidence_recall@5`, `evidence_recall@10`, `evidence_precision@5`, `evidence_precision@10`, `evidence_recall_readable@5`, `evidence_recall_readable@10`, `evidence_precision_readable@5`, `evidence_precision_readable@10`. Document recall@k is 1 if a passage of the target
document is among the top k; the readable-version variant counts only passages of the version the asker may read; evidence recall counts only passages that hold the expected answer text (rows where that text stands in a passage of the version the asker reads);
precision@k is the share of the k passages that are hits. `{asker}`: who asks, by relation to the owning unit (`same_unit`, `another_unit_of_the_same_organization`, `another_organization`, `outsider`, and for the regulations `outside_the_unit`). `{kind}`: `content`, `version`
(status questions are answered from the state table and are not scored here). `{stat}`: `k` (rows with the flag), `n` (rows that carry the flag), `share` (k over n). A row is one question, asker, query form and search mode.

| key pattern | meaning | unit | file |
|---|---|---|---|
| `<any key>.reason` | Why the key it is attached to is null; every null value has this key. | text | result json, `_numbers.csv` |
| `e5.{condition}.n_questions` | Questions in the question set the run was given. | count | result json, `_numbers.csv` |
| `e5.{condition}.n_status_questions_not_scored` | Status questions, answered from the state table and not scored by retrieval. | count | result json, `_numbers.csv` |
| `e5.{condition}.n_questions_scored` | Content and version questions that have at least one row. | count | result json, `_numbers.csv` |
| `e5.{condition}.n_rows` | Rows (question, asker, form, mode). | count | result json, `_numbers.csv` |
| `e5.{condition}.n_question_asker_pairs` | Different (question, asker) pairs: up to two askers who may read the target of each question. | count | result json, `_numbers.csv` |
| `e5.{condition}.askers.{asker}.n_question_asker_pairs` | Pairs per kind of asker. | count | result json, `_numbers.csv` |
| `e5.{condition}.kind.{kind}.n_questions` | Scored questions per kind. | count | result json, `_numbers.csv` |
| `e5.{condition}.scope.{group}.n_question_asker_pairs` | Pairs of the group. | count | result json, `_numbers.csv` |
| `e5.{condition}.scope.{group}.median_visible_passages` | Median over the pairs of the passages of the versions the asker may read. Null in files made before the counts were stored. | count | result json, `_numbers.csv` |
| `e5.{condition}.scope.{group}.median_scope_passages` | Median over the pairs of the passages the search of this condition scored (for access control the same as the visible ones). | count | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.n_rows` | Rows of the cell. | count | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.n_questions` | Different questions behind the rows. | count | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.n_evidence_rows` | Rows whose expected answer text stands in a passage of the version the asker reads (the rows evidence metrics are computed over). | count | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.{metric}` | Mean of the metric over the rows of the cell that carry it (recall@5 and @10, precision, the readable-version variants, the evidence variants). | share | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.hidden_in_top10.{stat}` | Rows in which a document or version that the asker may not read is in the top 10; only in the two conditions without access control. | count, share | result json, `_numbers.csv` |
| `e5.{condition}.cell.{group}.{form}.{mode}.stale_value_in_top10.{stat}` | Version-question rows in which a top-10 passage of another version holds a value that stands only in that version. | count, share | result json, `_numbers.csv` |
