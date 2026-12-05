# Keys of the E5 statistics numbers

Every number about the paired comparison of access control with the references, the label sensitivity and the question audit is written under a stable dotted key by `python -m evalkit.e5_stats`. It writes `numbers.json`
(`{"numbers": {...}}`) and `numbers.csv` (key,value) into `--out`, next to `primary_metric.json`, `e5_cells.json`, `e5_paired.json` and `label_sensitivity.json`. The means of each condition per group, form and mode, the counts of questions and askers and the passage counts
are in `RETRIEVAL_UTILITY_KEYS.md`. A value is a number, bool, string or null, never NaN; a null value has the key `<key>.reason` with the reason. `tests/test_e5_stats_keys.py` runs `e5_stats` on small synthetic result files and a synthetic audit file (with a second labeller,
with `--drop-failed`, and with typed audit numbers), collects the key patterns that the code writes (each dimension value replaced by its placeholder) and fails when the set differs from the patterns in the table below, so a key that is added or removed must be added to or removed from this table.

Placeholders. `{reference}`: the reference without access control, `every_version` (every version of every document, `utility-nofilter.json`) or `newest_version` (only the newest version of every document of the corpus, `utility-latest.json`; present only if `--latest` is given);
the condition with access control is always `access_control`. `{group}`: `working_documents`, `regulations`. `{form}`: `original`, `paraphrase`. `{mode}`: `keyword`, `semantic`, `hybrid`. `{metric}`: `doc_recall@5`, `doc_recall@10`, `evidence_recall@5`, `evidence_recall@10`, `doc_precision@5`,
`evidence_precision@5`, `doc_recall_readable@5`, `doc_recall_readable@10`, `doc_precision_readable@5`, `doc_precision_readable@10`, `evidence_recall_readable@5`, `evidence_recall_readable@10`, `evidence_precision_readable@5` (the label sensitivity has the two document recalls only).
`{pair_stat}`: the five statistics of a paired comparison: `difference` (access control minus the reference: the sum of the row differences over the number of rows), `ci_low` and `ci_high` (the 2.5% and 97.5% percentiles of that difference over the cluster-bootstrap resamples, which draw a question with all
its rows), `n_rows` (paired rows), `n_questions` (questions behind them). `{sensitivity_field}`: `unique_questions`, `gain` (the paired difference of document recall), `dropped_questions` (ceil of the upper error rate times the questions of the cell), `removal_lower_bound` and
`removal_upper_bound` (the exact worst case when that many questions are dropped, chosen against and for access control), `removal_lower_bound_greedy` (the one-at-a-time rule, never lower), `minus_one_lower_bound` (every row of those questions counts -1), `questions_with_positive_gain`.
`{stratum}`: a stratum of the audit file in lower case with other characters replaced by `_` (for example `working_documents_content`). The primary metric is document recall@10, hybrid search, original questions, both groups together; access control on the readable-version definition
(`doc_recall_readable@10`), the references on the published one (`doc_recall@10`). If a results file does not hold the slice, the primary keys are null with the reason.

| key pattern | meaning | unit | file |
|---|---|---|---|
| `<any key>.reason` | Why the key it is attached to is null; every null value has this key. | text | numbers.json, numbers.csv |
| `e5_stats.bootstrap.reps` | Bootstrap resamples. | count | numbers.json, numbers.csv |
| `e5_stats.bootstrap.seed` | Seed of the bootstrap. | number | numbers.json, numbers.csv |
| `e5_stats.primary.slice.mode` | Search mode of the primary metric. | text | numbers.json, numbers.csv |
| `e5_stats.primary.slice.form` | Question form of the primary metric. | text | numbers.json, numbers.csv |
| `e5_stats.primary.condition.access_control.metric` | Metric that the access-controlled index is judged on (`doc_recall_readable@10`). | text | numbers.json, numbers.csv |
| `e5_stats.primary.condition.access_control.value` | Mean of that metric over the rows of the slice. | share | numbers.json, numbers.csv |
| `e5_stats.primary.condition.access_control.n_rows` | Rows of the slice. | count | numbers.json, numbers.csv |
| `e5_stats.primary.condition.access_control.n_questions` | Questions behind the rows. | count | numbers.json, numbers.csv |
| `e5_stats.primary.condition.{reference}.metric` | Metric the reference is judged on (`doc_recall@10`). | text | numbers.json, numbers.csv |
| `e5_stats.primary.condition.{reference}.value` | Mean of that metric over the rows of the slice: what the reference reached ("the reference without access control reached ..."). | share | numbers.json, numbers.csv |
| `e5_stats.primary.condition.{reference}.n_rows` | Rows of the slice. | count | numbers.json, numbers.csv |
| `e5_stats.primary.condition.{reference}.n_questions` | Questions behind the rows. | count | numbers.json, numbers.csv |
| `e5_stats.primary.paired.{reference}.{pair_stat}` | The paired difference of the primary metric, access control minus the reference, with its cluster-bootstrap interval. | share | numbers.json, numbers.csv |
| `e5_stats.primary.like_for_like.{reference}.{pair_stat}` | The same on the readable-version definition on both sides (null if the reference lacks `doc_recall_readable@10`). | share | numbers.json, numbers.csv |
| `e5_stats.paired.{group}.{form}.{mode}.{reference}.{metric}.{pair_stat}` | The paired difference of one cell and metric, access control minus the reference, with its interval. | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.upper_rate_used` | Upper limit of the audit error rate used: the share of questions that may have a wrong label. | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.n_cells` | Cells of the sensitivity (group, form, mode, k: 24). | count | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.n_cells_not_positive_minus_one` | Cells where the gain is not positive when every row of the possibly mislabelled questions counts -1. | count | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.gain_positive_in_all_cells_under_removal` | Whether the gain is positive in every cell when the worst questions are dropped. | bool | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.smallest_removal_lower_bound.value` | The smallest removal lower bound over the cells. | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.smallest_removal_lower_bound.group` | Group of that cell. | text | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.smallest_removal_lower_bound.form` | Form of that cell. | text | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.smallest_removal_lower_bound.mode` | Mode of that cell. | text | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.smallest_removal_lower_bound.metric` | Metric of that cell. | text | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.cell.{group}.{form}.{mode}.{metric}.{sensitivity_field}` | The sensitivity of one cell (document recall@5 and @10). | count, share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.unique_questions` | Questions of the primary slice. | count | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.gain` | Paired difference of the primary slice (access control minus the reference). | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.dropped_questions` | Questions dropped in the worst case. | count | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.removal_lower_bound` | Worst case for access control when those questions are dropped. | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.removal_upper_bound` | Best case for access control when those questions are dropped. | share | numbers.json, numbers.csv |
| `e5_stats.sensitivity.{reference}.primary.minus_one_lower_bound` | The gain when every row of those questions counts -1. | share | numbers.json, numbers.csv |
| `e5_stats.audit.source` | Where the error rate comes from: `audit file` or `typed numbers` (stored results only). | text | numbers.json, numbers.csv |
| `e5_stats.audit.random_n` | Questions of the random draw (the typed size if typed numbers). | count | numbers.json, numbers.csv |
| `e5_stats.audit.random_failures` | Questions of the random draw labelled FAIL. | count | numbers.json, numbers.csv |
| `e5_stats.audit.rate` | Failure rate of the random draw (every row of the audit file is a question of the random draw). | share | numbers.json, numbers.csv |
| `e5_stats.audit.clopper_pearson_low` | Lower limit of the exact 95% interval of the rate. | share | numbers.json, numbers.csv |
| `e5_stats.audit.clopper_pearson_high` | Upper limit of the exact 95% interval of the rate. | share | numbers.json, numbers.csv |
| `e5_stats.audit.weighted_rate` | Failure rate weighted by stratum. | share | numbers.json, numbers.csv |
| `e5_stats.audit.weighted_low` | Lower limit of the 95% interval of the weighted rate. | share | numbers.json, numbers.csv |
| `e5_stats.audit.weighted_high` | Upper limit of the 95% interval of the weighted rate. | share | numbers.json, numbers.csv |
| `e5_stats.audit.upper_rate_used` | The larger of the two upper limits: the rate the label sensitivity uses. | share | numbers.json, numbers.csv |
| `e5_stats.audit.strata.{stratum}.n` | Random-draw questions of the stratum. | count | numbers.json, numbers.csv |
| `e5_stats.audit.strata.{stratum}.failures` | Of those, labelled FAIL. | count | numbers.json, numbers.csv |
| `e5_stats.audit.strata.{stratum}.weight` | Questions of the stratum in the whole set divided by its questions in the draw. | number | numbers.json, numbers.csv |
| `e5_stats.audit.strata.{stratum}.share_of_population` | Share of the whole question set that the stratum holds. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.n` | Questions with two labels. Null without a second labeller. | count | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.observed_agreement` | Share of questions on which the two labellers agree. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.both_fail` | Questions both labellers marked FAIL. | count | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.only_first_fails` | Questions only the first labeller marked FAIL. | count | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.only_second_fails` | Questions only the second labeller marked FAIL. | count | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.fail_by_first_also_by_second` | Of the FAILs of the first labeller, the share the second also marked FAIL. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.fail_by_second_also_by_first` | Of the FAILs of the second labeller, the share the first also marked FAIL. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.cohen_kappa` | Cohen's kappa of the two labellers (null where undefined). | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.cohen_kappa_ci_low` | Lower limit of its 95% bootstrap interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.cohen_kappa_ci_high` | Upper limit of its 95% bootstrap interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.pabak` | PABAK (2 times the observed agreement minus 1). | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.pabak_ci_low` | Lower limit of its interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.pabak_ci_high` | Upper limit of its interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.gwet_ac1` | Gwet's AC1. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.gwet_ac1_ci_low` | Lower limit of its interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.gwet_ac1_ci_high` | Upper limit of its interval. | number | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.positive_agreement` | Positive (FAIL) agreement of the two labellers. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.positive_agreement_ci_low` | Lower limit of its interval. | share | numbers.json, numbers.csv |
| `e5_stats.audit.agreement.positive_agreement_ci_high` | Upper limit of its interval. | share | numbers.json, numbers.csv |
| `e5_stats.drop.n_failed_in_audit` | Questions of the audit file labelled FAIL : the questions the drop rule removes. Null for typed numbers. | count | numbers.json, numbers.csv |
| `e5_stats.drop.n_questions_dropped` | Questions actually removed from the tables (null if `--drop-failed` is not given). | count | numbers.json, numbers.csv |
| `e5_stats.drop.by_stratum.{stratum}` | Failed questions per stratum. | count | numbers.json, numbers.csv |
| `e5_stats.drop.rows_removed.access_control` | Result rows removed from the access-control file. | count | numbers.json, numbers.csv |
| `e5_stats.drop.rows_removed.{reference}` | Result rows removed from the file of the reference. | count | numbers.json, numbers.csv |
