# Keys of the E6 context-leak numbers

Every number about documents that tools returned to the agent outside the asker's visible set is written under a stable dotted key. `python -m evalkit.e6.context_leaks --results R --out DIR` writes the flat object `numbers`
into `DIR/context_leaks.json.gz` (next to the existing `list_replay` and `runs`) and the same keys to `DIR/context_leaks_numbers.csv` (key,value); `python -m evalkit.e6.context_leaks --numbers context_leaks.json.gz` writes them from a stored file without a run.
A value is a number, bool, string or null, never NaN; a null value has the key `<key>.reason` with the reason. `tests/test_e6_context_leaks_keys.py` builds a small input, collects the key patterns that the code writes (each dimension value replaced by its
placeholder) and fails when the set differs from the patterns in the table below, so a key that is added or removed must be added to or removed from this table.

Placeholders. `{scope}`: `all_runs` (every run of the file) or `first_runs` (the runs with repeat 0, without the repeats of the guidance experiment). `{model}`: the model name after the last `/`, in lower case with every run of other characters replaced by `_`
(`glm_5_3_flash`, `deepseek_v4_1_flash_1017`). `{condition}`: `no_access_control`, `filtering`, `filtering_guidance`, and any other condition the file holds. `{role}`: `reader` (an asker who may read the document the question is about), `non_reader`. `{stat}`: the five
statistics of a count: `k` (runs with a leak), `n` (runs in the group), `rate` (k over n), `wilson_low` and `wilson_high` (the 95% Wilson interval of k of n; `wilson_high` is the 95% upper bound). A context leak is a document or version that a tool returned and that
the independent oracle does not let the asker read. A group that no run holds keeps its keys, with `n` 0 and a null rate and a reason.

| key pattern | meaning | unit | file |
|---|---|---|---|
| `<any key>.reason` | Why the key it is attached to is null; every null value has this key. | text | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.n_runs` | Runs in the file. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.list_calls` | `list_documents` calls in the runs that were run again through the service (the trace keeps only the first five documents). | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.list_calls_equal_to_saved` | Of those, calls whose first five documents and count equal the saved ones. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.runs_with_leak.{stat}` | Runs under the condition in which a tool returned a document or version outside the visible set, with the upper bound of its share. | count, share | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.role.{role}.runs_with_leak.{stat}` | The same count for the runs of one role. | count, share | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.n_leaked_documents` | Documents and versions outside the visible set that tools returned, summed over the runs of the group. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.n_document_outside` | Of those, documents the asker may not read at all. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.n_version_outside` | Of those, versions other than the one the asker may read. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.n_tool_results` | Documents and versions that tools returned in all, the denominator of the two counts above. | count | context_leaks.json.gz, context_leaks_numbers.csv |
| `e6_context_leaks.{scope}.{model}.{condition}.n_unknown_to_oracle` | Returned documents that the oracle does not know (left out of the leak count). | count | context_leaks.json.gz, context_leaks_numbers.csv |
