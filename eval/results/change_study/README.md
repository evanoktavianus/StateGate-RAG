# Change study

Fifteen changes to the workflow files, C0–C14 (C12 is a new workflow file).

## What is where

| Path | Content |
|---|---|
| `eval/evalkit/change_study.py` (in the repository) | the harness: replay comparison of an edited file against the original, and `--table`, a file's own walks against a table of expected answers; see its docstring |
| `drive.sh` | runs changes, each in its own copy of the repository; usage at the top of the file |
| `edits/` | `<TAG>.yml`, the edited (or new) workflow file, and `<TAG>.target`, the workflow it replaces (`x <name>`) |
| `expected/` | `<TAG>.json`, the expected change as rules; `<TAG>_table.json`, a table of expected answers (C2, C5: the new rule and the new state; C12: the new file) |
| `fixtures/` | the cast of the new workflow `meeting_minutes` (C12); `base_<workflow>.yml`, the "before" file of every change of that workflow |
| `controls/` | control edits. Those with expected rules or a table (N4, N6, N7, W1–W4, T1, T2) must be detected: not equal to the expected change of the change they corrupt. Those without (P1, N1, N2, N3, N5) must show a difference |
| `results/`, `out/` | made in a run (below); not part of the repository |
| `scripts/` | `c1_grid_compare.py`: the request grids before and after change C1, compared request by request; `numbers.py`: the study's numbers under stable keys |
| `KEYS.md` | the keys of the study's numbers, what each means and the result file it comes from |

## How to run

Put a copy of the repository in `WORK/base`, copy `drive.sh`, `edits/`, `expected/`, `controls/`, `fixtures/` and `scripts/` into `WORK/`,
and create `WORK/out/`. With a Python that has the repository's dependencies (`pip install -e '.[eval]'`):

    cd WORK
    for t in C0 C1 C2 C3 C4 C5 C6 C7 C8 C9 C10 C11 C12 C13 C14; do PY=python3 ./drive.sh $t > $t.log; PY=python3 WALKS=coverage ./drive.sh $t > $t.coverage.log; done
    PY=python3 ./drive.sh --controls P1_version N1_create_by N2_create_assign N3_choose N4_c3_wrong_note N5_committee_size N6_c11_all_levels N7_c14_pass3 W1 W2 W3 W4 T1_notetaker T2_participants > controls.log
    PY=python3 WALKS=coverage ./drive.sh --controls P1_version N1_create_by N2_create_assign N3_choose N4_c3_wrong_note N5_committee_size N6_c11_all_levels N7_c14_pass3 W1 W2 W3 W4 T1_notetaker T2_participants > controls_cov.log

`WALKS=coverage` replays the coverage package's walks and document variants (people moving between units and positions, variant
documents, documents returned twice); the table checks also run over them. `drive.sh` ends with "changes equal: k/n" (or "controls
detected: k/n; differences shown: m/q") and exits with status 1 if a step could not run, an expected file is missing for a change,
or not every change is equal (not every control detected or showing a difference). Then:

    cp -r base base_before && cp fixtures/base_knowledge_asset.yml base_before/workflows/knowledge_asset.yml   # the grid of the "before" file
    (cd base_before && PYTHONPATH=src:eval python3 -m evalkit.run knowledge_asset --repo memory --log ../grid_original.json)
    (cd runs/C1 && PYTHONPATH=src:eval python3 -m evalkit.run knowledge_asset --repo memory --log ../../grid_C1.json)
    python3 scripts/c1_grid_compare.py grid_original.json grid_C1.json > out/c1_grid_compare.txt
    (cd base && find src -type f -name '*.py' | sort | xargs sha256sum) > out/src_sha256.txt

Once the results are in `results/` (below) and `out/c1_grid_compare.txt` is made: `python3 scripts/numbers.py . out/numbers.json out/numbers.csv` (keys in `KEYS.md`).

The results are then copied from `runs/` into `results/` (logs in `results/logs/`: `<TAG>.log` and `<TAG>.coverage.log` for a
change run on its own, `controls.log`):

    mkdir -p results/logs && cp C*.log controls.log results/logs/ && cp controls_cov.log results/logs/controls.coverage.log
    for d in runs/*/; do t=$(basename $d); cp $d/edit.diff results/$t.diff
      [ -f $d/m1.json ] && cp $d/m1.json results/$t.m1.json; [ -f $d/table.json ] && cp $d/table.json results/$t.table.json; done
    for d in runs_coverage/*/; do t=$(basename $d)
      [ -f $d/m1.coverage.json ] && cp $d/m1.coverage.json results/$t.coverage.m1.json
      [ -f $d/table.coverage.json ] && cp $d/table.coverage.json results/$t.coverage.table.json; done

`drive.sh` writes the standard walks' results in `runs/<TAG>/` (`m1.json`, `table.json`, `edit.diff`) and the coverage walks' in
`runs_coverage/<TAG>/` (`m1.coverage.json`, `table.coverage.json`); the two runs can go at the same time.

The changes are independent, so each `drive.sh` call can also be given one change (or the controls) and run on its own machine. The largest
change (knowledge management, 2,446 coverage histories) takes about 4 minutes on an 8-core machine; run on one machine, all of it takes
under an hour (in-memory store; nothing is timed).

## How results are made and stored

Running the commands above writes these files; `results/` and `out/` are not part of the repository.

| File | Made by | Holds |
|---|---|---|
| `results/logs/<TAG>.log`, `results/logs/<TAG>.coverage.log`, `results/logs/controls.log`, `results/logs/controls.coverage.log` | `drive.sh`, one change per call, and the controls, each on both walk sets | per change: lines added and removed, lines of `src/` that differ from `base/` (0 for every change), the validator's answer, how each history was compared (directly, after its parts were given again, not reachable after a release, not observable), the replay comparison (rules never matched, rules found only in histories not compared, pairs of roles a rule cannot tell apart, edited who-terms no history makes true) and the table check |
| `results/<TAG>.m1.json`, `results/<TAG>.coverage.m1.json` | `drive.sh` in `runs/<TAG>/` and `runs_coverage/<TAG>/`, copied by the commands above (replay comparison, `change_study <workflow> <original> <edited> --expected … [--walks coverage] --json`) | `rows`: one record per differing answer (history, attributes, state, person, what, before, after, kind); `histories`: the distinct histories, each with its state, attributes, people named, the people's records, author, the document's unit at creation, who it was opened to and how it was compared (`compared_as`; for a history whose release the engine refuses, `release_refused` and `replay`); `histories_compared`, `release_refused`, `not_reachable`; `compared` and `skipped`; `check`: status (equal, unequal, or not tested when nothing is expected and nothing measured), expected and measured rows, unexpected and missing rows, expected rows in histories not compared (`not_reachable_n`, `not_observable_n`), histories per rule, rules never matched, rules found only in histories not compared, roles not told apart, and `unit_attribution` (a diagnosis only); `edited_terms`, `edited_terms_never_exercised` |
| `results/<TAG>.table.json`, `results/<TAG>.coverage.table.json` | `drive.sh` in `runs/<TAG>/` and `runs_coverage/<TAG>/`, copied by the commands above (table check, `change_study --table … [--walks coverage]`) | the histories by state, the states checked, states the walks did not visit, actions and slots missing from the file or from the table, the answers compared, the mismatches |
| `results/<TAG>.diff` | `drive.sh` (`runs/<TAG>/edit.diff`), copied by the commands above | the edit as a unified diff against the "before" file: `fixtures/base_<workflow>.yml` where one is kept, otherwise `base/workflows/<workflow>.yml` (against an empty file for a new workflow) |
| `out/c1_grid_compare.txt` | `scripts/c1_grid_compare.py` | read requests on the ten read channels the script names (`list`, `get`, `get_version`, `keyword`, `semantic`, `hybrid`, `tool_list`, `tool_get`, `tool_get_version`, `tool_search`), action and creation requests of the two grids, and how many answers changed |
| `out/src_sha256.txt` | the last command above | the sha256 of every Python file of `base/src` |
| `out/numbers.json`, `out/numbers.csv` | `scripts/numbers.py`, from `results/` and `out/c1_grid_compare.txt` | the numbers under the keys of `KEYS.md` |
