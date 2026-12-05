"""The runner and the no-state arm print the run id as the first line of their output. Scripted only: no model call, no network."""

import json


from evalkit.e6 import nostate as N
from evalkit.e6 import runner as R
from test_e6_spend import nostate_inputs


def test_the_runner_and_the_no_state_arm_print_the_run_id_as_their_first_line(tmp_path, capsys):
    run = R.begin_run(tmp_path / "a", "P")
    first = capsys.readouterr().out.splitlines()[0]
    assert first == f"run id: {run['run_id']}" == f"run id: {R.read_run_id(tmp_path / 'a')['run_id']}"
    (tmp_path / "b").mkdir()
    argv, folder = nostate_inputs(tmp_path / "b", 2, cap=1.0)
    (tmp_path / "b" / "cfg.json").write_text(json.dumps({"cap_usd": 1.0, "keep_answers": True, "models": {"m": {"provider": "Relace"}}}))     # no cap_slices
    capsys.readouterr()
    N.main(argv)                                                                # refused later (the config has no cap_slices); the run id line comes first
    assert capsys.readouterr().out.splitlines()[0] == f"run id: {R.read_run_id(folder)['run_id']}"


# ── a judge call that always fails ──
