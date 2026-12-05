"""The planted engine bug `guidance_kept_with_the_decision` tells a person the note of the state before after an accepted action that leaves what they
may open as it was; the engine does not, and the grid sees the bug."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from evalkit import system_mutants as M

ROOT = Path(__file__).resolve().parents[1]

WORKFLOW = """
name: Notes
initial: draft
default_access: deny
create:
  by: { position: lead }
  assign:
    checker: { from: unit, min: 1, max: 1 }
states:
  draft:
    guidance: "Draft: not yet checked."
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on:
      submit: { to: checking, by: { assigned: checker } }
  checking:
    guidance: "Being checked."
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on:
      finish: { to: done, by: { assigned: checker } }
  done:
    guidance: "Checked and final."
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on: {}
"""

PROGRAM = '''
import json
from docflow import Machine
from docflow.stores.world import World
w = World({"w": Machine.from_text(open("workflow.yml", encoding="utf-8").read())})
w.add_org("O")
w.add_user("a", org="O", unit="U", positions=["lead"])
w.add_user("b", org="O", unit="U")
w.add_workspace("W", org="O", members={"a": "contributor", "b": "contributor"})
w.add_document("d", "W", "a", "w", assign={"checker": ["b"]})
seen = []
for action in (None, "submit", "finish"):
    if action:
        w.act("d", "b", action)
    seen.append([w.state_of("d"), w.readable_version("d", "b"), w.guidance("d", "b"), w.guidance("d")])
print(json.dumps(seen))
'''


def notes(tmp_path: Path, fault: str | None) -> list:
    """[state, version b may open, b's note, the host's note] after the creation and after each accepted action, on a copy of src with `fault`."""
    shutil.copytree(ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    if fault:
        M.apply(fault, tmp_path)
    (tmp_path / "workflow.yml").write_text(WORKFLOW, encoding="utf-8")
    (tmp_path / "program.py").write_text(PROGRAM, encoding="utf-8")
    out = subprocess.run([sys.executable, str(tmp_path / "program.py")], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": f"{tmp_path / 'src'}:{ROOT}/eval:{ROOT}/.vendor", "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr[-400:]  # a crash is not a wrong note
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_engine_gives_the_note_of_the_state_the_document_is_in(tmp_path):
    assert notes(tmp_path, None) == [["draft", 1, "Draft: not yet checked.", "Draft: not yet checked."],
                                     ["checking", 1, "Being checked.", "Being checked."],
                                     ["done", 1, "Checked and final.", "Checked and final."]]


def test_the_planted_bug_tells_a_person_the_note_of_the_state_before_while_their_decision_is_unchanged(tmp_path):
    got = notes(tmp_path, "guidance_kept_with_the_decision")
    assert [g[0] for g in got] == ["draft", "checking", "done"] and {g[1] for g in got} == {1}  # the actions are accepted; what b may open is the same
    assert [g[2] for g in got] == ["Draft: not yet checked."] * 3  # b keeps being told the first state's note
    assert [g[3] for g in got] == ["Draft: not yet checked.", "Being checked.", "Checked and final."]  # the host's own view is not kept


def test_the_grid_kills_the_planted_guidance_bug_on_a_workflow_with_notes():
    n, line = M.run_grid("knowledge_asset", "guidance_kept_with_the_decision")
    assert n > 0, line
    assert M.run_grid("knowledge_asset", None)[0] == 0
