#!/bin/bash
# Runs changes of the change study, each in its own copy of the repository.
#
# WORK (default: the current directory) must hold this script and:
#   base/       the repository (src, eval, scenarios, workflows, pyproject.toml)
#   edits/      <TAG>.yml, the edited or new workflow file, and <TAG>.target: "x <workflow name>"   (controls: controls/)
#   expected/   <TAG>.json, the expected change as rules, and/or <TAG>_table.json, a table of expected answers   (controls: controls/)
#   fixtures/   scenario_<name>.yml and world_<name>.yml: the cast of a workflow that is not in base/ (a new file);
#               base_<name>.yml: the "before" file of every change of that workflow, in place of base/workflows/<name>.yml
# Usage:  PY=/path/to/python ./drive.sh TAG ...              changes: each must have an expected file and be equal to it
#         PY=/path/to/python ./drive.sh --controls TAG ...   controls: one with an expected file or table must be detected (not equal);
#                                                           one without must show a difference
#         WALKS=coverage ...                                 also the coverage package's walks and variants (needs eval/evalkit/coverage
#                                                           in base/); results in m1.coverage.json and table.coverage.json
# For each TAG, in runs/<TAG>/ (with WALKS=coverage: runs_coverage/<TAG>/), prints: lines added and removed, lines of src/ that differ from base/, the validator's answer; for
# an edited file the replay comparison (evalkit.change_study), with rules that never matched, pairs of roles a rule cannot tell
# apart, how many differences the document's unit as the engine has it explains (a diagnosis: the pass needs every change equal),
# and edited who-terms no history makes true; where a table exists, the
# table check (evalkit.change_study --table). Writes runs/<TAG>/edit.diff and the JSON results.
# Ends with "changes equal: k/n" (or "controls detected: k/n; differences shown: m/q"). Exits 1 if a step could not run, an expected
# file is missing for a change, or not every change is equal (not every control detected or showing a difference).
set -u
WORK=${WORK:-$(pwd)}; PY=${PY:-python3}; WALKS=${WALKS:-standard}
cd "$WORK" || exit 1
CONTROLS=0; [ "${1:-}" = "--controls" ] && { CONTROLS=1; shift; }
SUFFIX=""; RUNS=runs; [ "$WALKS" = coverage ] && { SUFFIX=".coverage"; RUNS=runs_coverage; }   # the two walk sets never share a run folder
mkdir -p $RUNS
FAILED=0; OK=0; N=0; SHOWN=0; NS=0
for C in "$@"; do
  D=edits; [ -f controls/$C.yml ] && D=controls
  E=expected; [ "$D" = controls ] && E=controls
  if [ ! -f $D/$C.yml ] || [ ! -f $D/$C.target ]; then echo "### $C: no $D/$C.yml or $D/$C.target"; FAILED=1; continue; fi
  read _ T < $D/$C.target
  R=$RUNS/$C; rm -rf $R; mkdir -p $R/eval
  cp -r base/src base/scenarios base/workflows base/pyproject.toml $R/; cp -r base/eval/evalkit $R/eval/
  NEW=0; [ -f base/workflows/$T.yml ] || NEW=1
  BEFORE="$WORK/base/workflows/$T.yml"; [ -f fixtures/base_$T.yml ] && BEFORE="$WORK/fixtures/base_$T.yml"   # the "before" file: a fixture where one is kept
  if [ $NEW = 1 ]; then
    cp fixtures/scenario_$T.yml $R/scenarios/$T.yml && cp fixtures/world_$T.yml $R/eval/evalkit/worlds/$T.yml || { echo "### $C: fixtures for $T missing"; FAILED=1; continue; }
  fi
  cp $D/$C.yml $R/workflows/$T.yml
  echo "### $C ($T$([ $NEW = 1 ] && echo ', new file'); walks: $WALKS)"
  if [ $NEW = 1 ]; then diff -u /dev/null $R/workflows/$T.yml > $R/edit.diff; else diff -u "$BEFORE" $R/workflows/$T.yml > $R/edit.diff; fi
  echo "lines: +$(grep -c '^+[^+]' $R/edit.diff) -$(grep -c '^-[^-]' $R/edit.diff)"
  echo "src lines differing from base: $(diff -r base/src $R/src | wc -l | tr -d ' ')"
  V=$(cd $R && PYTHONPATH=src:eval $PY -c "
from docflow.access_control.access_policy_engine.machine import Machine
from docflow.support.model import InvalidWorkflow
try:
    Machine.load('workflows/$T.yml'); print('validator: accepted')
except InvalidWorkflow as e:
    print('validator: refused:', e.problems)
") || { echo "validator could not run"; FAILED=1; continue; }
  echo "$V"
  case "$V" in *refused*) echo "a change or control the validator refuses is not compared"; FAILED=1; continue;; esac
  HAVE=0; EQUAL=1; DIFF=0; UNTESTED=0
  if [ $NEW = 0 ]; then
    EXP=""
    if [ -f $E/$C.json ]; then EXP="--expected $WORK/$E/$C.json"; HAVE=1; fi
    OUT=$(cd $R && PYTHONPATH=src:eval $PY -m evalkit.change_study $T "$BEFORE" workflows/$T.yml $EXP --walks $WALKS --json m1$SUFFIX.json 2>err.txt) \
      || { echo "replay failed:"; tail -5 $R/err.txt; FAILED=1; continue; }
    S=$(echo "$OUT" | $PY -c "
import json,sys; d=json.load(sys.stdin)
print('replay:', {k:d[k] for k in ('distinct_histories','compared','skipped','differences','differences_by_what','states_missing_in_edited')})
print('histories compared:', d['histories_compared'])
for r in d['not_reachable'][:3]: print('not reachable after a release:', r)
for t in d['edited_terms_never_exercised']: print('edited term never exercised:', t)
c=d.get('check')
if c:
    print('check:', {k:c[k] for k in ('status','expected_rows','measured_rows','unexpected_n','missing_n','not_reachable_n','not_observable_n','replay_checked','rows_checked_by_replay','rows_declared_unreachable','replay_mismatches_n','histories_per_rule')})
    for m in c['replay_mismatches'][:5]: print('replay answer not expected:', m)
    for r in c['rules_never_matched']: print('rule never matched:', r)
    for r in c['rules_not_observable']: print('rule only in histories not compared (not reachable or not observable):', r)
    for u in c['undistinguished']: print('roles not told apart:', u)
    a = c['unit_attribution']
    if a['differences']: print('explained by the unit definition:', a['explained_by_unit_definition'], 'of', a['differences'], '; unexplained:', a['unexplained'], *a['unexplained_rows'][:3])
print('RESULT', 'not_tested' if c and c['status'] == 'not_tested' else 'equal' if (not c or c['equal']) else 'unequal', d['differences'])
") || { echo "summary failed"; FAILED=1; continue; }
    echo "$S" | grep -v '^RESULT'
    R1=$(echo "$S" | grep '^RESULT'); case "$R1" in *unequal*) EQUAL=0;; *not_tested*) EQUAL=0; UNTESTED=1; echo "not tested: no expected and no measured row";; esac
    case "$R1" in *" 0") ;; *) DIFF=1;; esac
  fi
  if [ -f $E/${C}_table.json ]; then
    HAVE=1
    OUT=$(cd $R && PYTHONPATH=src:eval $PY -m evalkit.change_study --table $T "$WORK/$E/${C}_table.json" --walks $WALKS --json table$SUFFIX.json 2>err_table.txt) \
      || { echo "table check failed:"; tail -5 $R/err_table.txt; FAILED=1; continue; }
    S=$(echo "$OUT" | $PY -c "
import json,sys; d=json.load(sys.stdin)
print('table:', {k:d[k] for k in ('distinct_histories','histories_by_state','checked_states','states_not_visited','flags','compared','mismatches','equal')})
[print('  mismatch', m) for m in d['first_mismatches'][:5]]
a = d['unit_attribution']
if a['differences']: print('explained by the unit definition:', a['explained_by_unit_definition'], 'of', a['differences'], '; unexplained:', a['unexplained'], *a['unexplained_rows'][:3])
print('RESULT', 'equal' if d['equal'] else 'unequal')
") || { echo "summary failed"; FAILED=1; continue; }
    echo "$S" | grep -v '^RESULT'
    case "$(echo "$S" | grep '^RESULT')" in *unequal*) EQUAL=0;; esac
  fi
  if [ $CONTROLS = 0 ]; then
    N=$((N + 1))
    if [ $HAVE = 0 ]; then echo "no expected file for $C"; FAILED=1; continue; fi
    [ $EQUAL = 1 ] && OK=$((OK + 1))
  elif [ $HAVE = 1 ]; then
    N=$((N + 1))
    if [ $UNTESTED = 1 ]; then echo "control: not tested (it does not count as detected)"
    elif [ $EQUAL = 0 ]; then OK=$((OK + 1)); echo "control: detected (not equal to its expected change)"; fi
  else
    NS=$((NS + 1)); [ $DIFF = 1 ] && SHOWN=$((SHOWN + 1)) && echo "control: a difference is shown (it has no expected change)"
  fi
done
if [ $CONTROLS = 0 ]; then echo "changes equal: $OK/$N"; [ $OK = $N ] || FAILED=1
else echo "controls detected: $OK/$N; differences shown: $SHOWN/$NS"; { [ $OK = $N ] && [ $SHOWN = $NS ]; } || FAILED=1; fi
exit $FAILED
