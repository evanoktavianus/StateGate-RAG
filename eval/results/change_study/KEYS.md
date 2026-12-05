# Keys of the change-study numbers

Every number of the change study is written under a stable dotted key. `scripts/numbers.py` reads the outputs
of `drive.sh` in `results/` (replay comparisons `<TAG>.m1.json`, table checks `<TAG>.table.json`, edits `<TAG>.diff`, logs
`results/logs/`) and `out/c1_grid_compare.txt`, and writes the keys to `out/numbers.json` (one flat object) and `out/numbers.csv`
(key,value). For the coverage walks the files are `<TAG>.coverage.m1.json`, `<TAG>.coverage.table.json` and `<TAG>.coverage.log`.

The reported values are in `eval/results/change_study.json`, each under the last parts of its key (group: the change or control and its
workflow; subgroup: the walk set). `tests/test_change_study_keys.py` checks that every value there stands under a key of the table below, that
the count of rules no history reaches is the only value not written by `scripts/numbers.py` (it counts the zeros among `histories_per_rule`),
and that no key of the C1 grid comparison is among them.

Lines are counted as `drive.sh` counts them: non-blank lines added (`^+[^+]`) and removed (`^-[^-]`) in the unified diff. The diff, and the walks a workflow's histories come from, are those of the change's "before" file, `fixtures/base_<workflow>.yml`: the workflow file without the status notes (card 2, official documents) and the committee level setting (knowledge management; C1's edit) that the repository's file has.

Placeholders, each a fixed list:
- `{walks}`: `standard` (the request-grid walks), `coverage` (the coverage package's walks and variants).
- `{tag}`: every change, `C0`–`C14`.
- `{rtag}`: the changes compared by replay, `C0`–`C14` except `C12` (a new workflow file, compared by its table only).
- `{ttag}`: the changes with a table of expected answers: `C2`, `C5`, `C12`.
- `{rcontrol}`: controls with expected rules: `N4_c3_wrong_note`, `N6_c11_all_levels`, `N7_c14_pass3`, `W1`, `W2`.
- `{tcontrol}`: controls with an expected table: `W3`, `W4`, `T1_notetaker`, `T2_participants`.
- `{ncontrol}`: controls without an expected change: `P1_version`, `N1_create_by`, `N2_create_assign`, `N3_choose`, `N5_committee_size`.
- `{workflow}`: `card2_policy_analysis_individual`, `card7_official_document`, `knowledge_asset`, `meeting_minutes`.

And two that take the values the outputs hold:
- `{i}`: the number of a rule in the expected file, from 0.
- `{answer}`: the head of the answer of a part given again, with `:` written `_` (e.g. `to_approved`).

## Keys

| key pattern | meaning | unit | source |
|---|---|---|---|
| `walk_histories.{walks}.{workflow}` | Distinct histories of the walks of the workflow. | count | `distinct_histories` of every replay comparison of the workflow (all must agree; they walk the original version); for `meeting_minutes`, of `C12.table.json`. The table checks of C2 and C5 are not used: they walk the edited file, which has another state set (C5) or another slot (C2), so they hold other histories (30, 415, 485) |
| `change.{tag}.edit_lines_added` | Non-blank lines added by the edit. | count | `<TAG>.diff` |
| `change.{tag}.edit_lines_removed` | Non-blank lines removed by the edit. | count | `<TAG>.diff` |
| `changes.edit_lines_min` | Fewest non-blank lines added and removed by an edit of an existing file. | count | the `{rtag}` keys above |
| `changes.edit_lines_max` | Most non-blank lines added and removed by an edit of an existing file. | count | the `{rtag}` keys above |
| `changes.new_file_lines` | Non-blank lines of the new file (C12). | count | `C12.diff` |
| `changes.total` | Changes in the study. | count | the list of changes |
| `changes.by_replay` | Changes compared by replay. | count | the list of changes |
| `changes.by_replay_and_table` | Of those, changes also compared with a table. | count | the list of changes |
| `changes.by_table_only` | Changes compared with a table only. | count | the list of changes |
| `changes.workflows_edited` | Existing workflow files the changes edit. | count | `workflow` of the replay comparisons |
| `change.{tag}.{walks}.validator` | The validator's answer to the edited file. | text | log line `validator:` |
| `change.{tag}.{walks}.src_lines_differing` | Lines of the engine (`src/`) of the run copy that differ from the repository's. | count | log line `src lines differing from base:` |
| `change.{tag}.{walks}.log_result` | The last line of the change's own run, `changes equal: k/n`. | text | log, last line |
| `change.{tag}.{walks}.equal` | The change is equal to its stated effect (replay status equal, and table equal where it has one), by `drive.sh`'s rule. | bool | `check.status`, `equal` of the table check |
| `changes.{walks}.equal` | Changes equal. | count | the `equal` keys |
| `changes.{walks}.src_lines_differing_max` | Most lines of the engine that differ in any run copy. | count | the `src_lines_differing` keys |
| `change.{rtag}.{walks}.histories` | Distinct histories the change is compared over. | count | `distinct_histories` |
| `change.{rtag}.{walks}.compared_as.direct` | Histories compared directly. | count | `histories_compared.direct` (the same as `check.histories_compared`, which also holds `-` for creation) |
| `change.{rtag}.{walks}.compared_as.after_replay` | Histories compared after their parts were given again. | count | `histories_compared.after_replay` |
| `change.{rtag}.{walks}.compared_as.not_reachable` | Histories not reachable after a release. | count | `histories_compared.not_reachable` |
| `change.{rtag}.{walks}.compared_as.not_observable` | Histories that are not observable. | count | `histories_compared.not_observable` |
| `change.{rtag}.{walks}.not_reachable_answer.{answer}` | Not-reachable histories whose part given again got this answer. | count | `not_reachable[].answer` |
| `change.{rtag}.{walks}.differences` | Answers that differ between the two versions. | count | `differences` |
| `change.{rtag}.{walks}.check_rows` | Of those, answers to a variant's check requests. | count | `rows[]` with `what` starting `check:` |
| `change.{rtag}.{walks}.edited_terms_never_exercised` | Terms of an edited who-expression that no history and person make true. | count | `edited_terms_never_exercised` |
| `change.{rtag}.{walks}.walks_raised` | Walks the original version could not replay (any one fails the study). | count | `walks_raised` |
| `change.{rtag}.{walks}.max_version` | The newest version any history holds. | count | the largest `histories[].version` (creation entries hold none) |
| `change.{rtag}.{walks}.status` | The replay comparison against the stated effect: `equal`, `unequal`, `not_tested`. | text | `check.status` |
| `change.{rtag}.{walks}.expected_rows` | Rows the stated effect expects. | count | `check.expected_rows` |
| `change.{rtag}.{walks}.measured_rows` | Rows measured. | count | `check.measured_rows` |
| `change.{rtag}.{walks}.unexpected_rows` | Measured rows no rule expects. | count | `check.unexpected_n` |
| `change.{rtag}.{walks}.missing_rows` | Expected rows not measured. | count | `check.missing_n` |
| `change.{rtag}.{walks}.rules` | Rules of the stated effect. | count | length of `check.histories_per_rule` |
| `change.{rtag}.{walks}.histories_per_rule.{i}` | Histories rule `{i}` matches. | count | `check.histories_per_rule[i]` |
| `change.{rtag}.{walks}.not_reachable_rows` | Expected rows in histories not reachable after a release. | count | `check.not_reachable_n` |
| `change.{rtag}.{walks}.rows_checked_by_replay` | Of those, rows checked by the answer of the part given again. | count | `check.rows_checked_by_replay` |
| `change.{rtag}.{walks}.rows_declared_unreachable` | Of those, rows from a rule declared not to occur after a release (taken on trust). | count | `check.rows_declared_unreachable` |
| `change.{rtag}.{walks}.not_observable_rows` | Expected rows in histories that are not observable. | count | `check.not_observable_n` |
| `change.{rtag}.{walks}.replay_mismatches` | Parts given again whose answer is not an expected row, and expected rows there neither checked nor declared. | count | `check.replay_mismatches_n` |
| `change.{rtag}.{walks}.roles_not_told_apart` | Pairs of roles that name the same people in every history a rule matches. | count | length of `check.undistinguished` |
| `change.{ttag}.{walks}.table.equal` | The table check finds no mismatch and no flag. | bool | `equal` of `<TAG>.table.json` |
| `change.{ttag}.{walks}.table.mismatches` | Answers that differ from the table. | count | `mismatches` |
| `change.{ttag}.{walks}.table.histories` | Distinct histories of the file's own walks. | count | `distinct_histories` |
| `change.{ttag}.{walks}.table.flags` | Actions, slots or states in the file and not in the table, or the reverse. | count | length of `flags` |
| `change.{ttag}.{walks}.table.flags_text` | Those flags, joined by `; `. | text | `flags` |
| `control.{rcontrol}.{walks}.differences` | Answers that differ between the original and the control's file. | count | `differences` of `<CONTROL>.m1.json` |
| `control.{ncontrol}.{walks}.differences` | The same, for a control without an expected change. | count | `differences` |
| `control.{rcontrol}.{walks}.unexpected_rows` | Measured rows the corrupted change's rules do not expect. | count | `check.unexpected_n` |
| `control.{rcontrol}.{walks}.missing_rows` | Rows the corrupted change's rules expect and the control does not give. | count | `check.missing_n` |
| `control.{rcontrol}.{walks}.detected` | Detected: the replay comparison is unequal (not tested does not count). | bool | `check.status` |
| `control.{tcontrol}.{walks}.detected` | Detected: the table check is not equal. | bool | `equal` of `<CONTROL>.table.json` |
| `control.{tcontrol}.{walks}.table.equal` | As for a change. | bool | `equal` |
| `control.{tcontrol}.{walks}.table.mismatches` | As for a change. | count | `mismatches` |
| `control.{tcontrol}.{walks}.table.histories` | As for a change. | count | `distinct_histories` |
| `control.{tcontrol}.{walks}.table.flags` | As for a change. | count | length of `flags` |
| `control.{tcontrol}.{walks}.table.flags_text` | As for a change. | text | `flags` |
| `control.{ncontrol}.{walks}.shown` | A difference is shown (at least one differing answer). | bool | `differences` |
| `controls.{walks}.detected` | Controls with an expected change that are detected. | count | the `detected` keys |
| `controls.{walks}.with_expected` | Controls with an expected change. | count | the list of controls |
| `controls.{walks}.shown` | Controls without an expected change that show a difference. | count | the `shown` keys |
| `controls.{walks}.without_expected` | Controls without an expected change. | count | the list of controls |
| `controls.{walks}.log_result` | The last line of the controls' run, after `controls detected: `. | text | `logs/controls.log`, `logs/controls.coverage.log` |
| `c1_grid.requests_original` | Requests of the knowledge-management grid, original file. | count | `out/c1_grid_compare.txt`, line `requests` |
| `c1_grid.requests_c1` | The same, file of change C1. | count | the same line |
| `c1_grid.keys_only_in_one` | Requests in one grid only. | count | the same line |
| `c1_grid.read_requests` | Read requests on the ten read channels `scripts/c1_grid_compare.py` names (`list`, `get`, `get_version`, `keyword`, `semantic`, `hybrid`, `tool_list`, `tool_get`, `tool_get_version`, `tool_search`). | count | line `read requests` |
| `c1_grid.read_changed` | Read answers changed by C1, on the same ten read channels. | count | the same line |
| `c1_grid.action_requests` | Action requests. | count | line `action requests` |
| `c1_grid.action_changed` | Action answers changed by C1. | count | the same line |
| `c1_grid.create_requests` | Creation requests. | count | line `create requests` |
| `c1_grid.create_changed` | Creation answers changed by C1. | count | the same line |
