# Keys of the state-blind baseline numbers

Every number about the state-blind baseline is written under a stable dotted key. `python -m evalkit.static_baseline` writes them into the flat object `numbers` of `static.json` (next to the existing structure) and to `numbers.csv`
(key,value) next to it. A value is a number, bool, string or null, never NaN; a null value has the key `<key>.reason` with the reason. `tests/test_static_baseline_keys.py` runs the baseline on a small synthetic grid, collects the key patterns that the code writes (each
dimension value replaced by its placeholder) and fails when the set differs from the patterns in the table below, so a key that is added or removed must be added to or removed from this table.

Placeholders. `{scope}`: `all` (the eight workflow files together) or one workflow file (`card1_policy_analysis_simple`, `card2_policy_analysis_individual`, `card5_policy_analysis_sensitive`, `card7_official_document`, `knowledge_asset`,
`policy_analysis_other_unit_single`, `policy_analysis_team_single`, `regulation_single`). `{policy}`: `stategate`, `permissive` (serve the newest version if the oracle lets the class open the document in some situation), `restrictive` (only if in every situation),
`best_state_blind_allow_or_deny` (per class, refuse or serve the newest, whichever fails fewer requests), `best_state_blind` (per class, the fixed outcome with the fewest failed requests: refuse, the newest version, or one version number). `{outcome}`: an outcome the best state-blind policy picked for a class (`newest`, `refuse`, `version_2`, ...).
`{grouping}`: the grain of the lattice, coarse to fine: `class`, `class_x_channel`, `person`, `person_x_channel`, `person_x_document_x_channel_x_named_version`. `{rule}`: `serve_unrestricted`, `newest_only_k_le_v`, the two other definitions of serving version k.
`{request_set}`: `all_requests` (every request of the grids, actions and creations included) or `reads` (the read requests only). `{relation}`: the asker's relation to the owning unit: `owning_unit` (same organisation and owning unit, the author included),
`same_org_other_unit`, `other_org`, `no_org`. A read request is a list, open, open at a version, a search or an agent tool call; a failed request is one with a wrongful allow or a wrongful denial; a share is the count over the requests of its scope, between 0 and 1.

| key pattern | meaning | unit | file |
|---|---|---|---|
| `<any key>.reason` | Why the key it is attached to is null; every null value has this key. | text | static.json, numbers.csv |
| `static.sanity_checks.passed` | The checks pass: StateGate fails no read request, the best state-blind policy fails no more than the policies it chooses from. | bool | static.json, numbers.csv |
| `static.sanity_checks.n_problems` | Problems the checks found. | count | static.json, numbers.csv |
| `static.other_definitions_of_serving_version_k.{rule}.failed_requests` | Failed read requests of the best fixed outcome per class under another definition of serving version k, over all workflow files. | count | static.json, numbers.csv |
| `static.{scope}.read_requests` | Read requests of the scope. | count | static.json, numbers.csv |
| `static.{scope}.classes` | Person classes of the scope. | count | static.json, numbers.csv |
| `static.{scope}.classes_whose_access_changes` | Classes that open the document in some situations and not in others. | count | static.json, numbers.csv |
| `static.{scope}.classes_whose_access_or_version_changes` | Classes whose answer to an open differs between situations, in access or in the version served. | count | static.json, numbers.csv |
| `static.{scope}.share_classes_whose_access_changes` | The first count over the classes of the scope. | share | static.json, numbers.csv |
| `static.{scope}.share_classes_whose_access_or_version_changes` | The second count over the classes of the scope. | share | static.json, numbers.csv |
| `static.{scope}.classes_better_than_allow_or_deny` | Classes for which a fixed version number fails fewer requests than refusing or serving the newest. | count | static.json, numbers.csv |
| `static.{scope}.best_state_blind_choice.{outcome}` | Classes for which the best state-blind policy picked the outcome. | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.requests` | Read requests scored. | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.wrongful_allow` | Requests that returned something the oracle does not allow. | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.wrongful_denial` | Requests that missed something the oracle allows. | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.wrong_version` | Requests that returned the right document at another version (counted in the two above as well). | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.failed_requests` | Requests with a wrongful allow or a wrongful denial. | count | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.share_failed` | Failed requests over read requests. | share | static.json, numbers.csv |
| `static.{scope}.policy.{policy}.classes_allowed` | Classes for which the policy serves (not for `stategate`). | count | static.json, numbers.csv |
| `static.lattice.{scope}.n_reads` | Read requests the lattice is computed over. | count | static.json, numbers.csv |
| `static.lattice.{scope}.{grouping}.groups` | Groups of the grouping (one fixed answer each). | count | static.json, numbers.csv |
| `static.lattice.{scope}.{grouping}.fixed_outcomes` | Failed read requests when each group has one fixed outcome (refuse, newest, one version). | count | static.json, numbers.csv |
| `static.lattice.{scope}.{grouping}.any_fixed_answer` | Failed read requests when each group has its single most frequent oracle answer. | count | static.json, numbers.csv |
| `static.lattice.{scope}.{grouping}.either` | The better of the two per group: the least any state-blind policy can fail at that grain. | count | static.json, numbers.csv |
| `static.lattice.{scope}.{grouping}.share_either` | The previous count over the read requests. | share | static.json, numbers.csv |
| `static.leak_by_asker_unit.{request_set}.{relation}.leaking_requests` | Requests of the run without access control whose answer holds something the oracle does not allow, by the asker's relation to the owning unit. | count | static.json, numbers.csv |
| `static.leak_by_asker_unit.{request_set}.{relation}.requests` | Requests of askers with the relation. | count | static.json, numbers.csv |
| `static.leak_by_asker_unit.{request_set}.{relation}.share_leaking` | The first count over the second. | share | static.json, numbers.csv |
| `static.leak_by_asker_unit.{request_set}.min_share` | Lowest of the four shares of the request set. | share | static.json, numbers.csv |
| `static.leak_by_asker_unit.{request_set}.max_share` | Highest of the four shares of the request set. | share | static.json, numbers.csv |
