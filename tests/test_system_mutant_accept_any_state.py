"""The planted fault `accept_action_from_any_state` makes a wrong decision on a workflow; it does not stop the run."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from evalkit import system_mutants as M

ROOT = Path(__file__).resolve().parents[1]

PROGRAM = '''
from docflow import Machine
from docflow.stores.world import World
text = open("workflow.yml", encoding="utf-8").read()
w = World({"w": Machine.from_text(text)})
w.add_org("O")
w.add_user("a", org="O", unit="U", positions=["lead"])
w.add_user("b", org="O", unit="U")
w.add_workspace("W", org="O", members={"a": "contributor", "b": "contributor"})
w.add_document("d", "W", "a", "w", assign={"checker": ["b"]})
try:
    w.act("d", "b", "finish")  # `finish` belongs to the state `checking`; the document is in `draft`
    print("ACCEPTED", w.documents["d"].timeline.state)
except Exception as e:
    print("REFUSED", type(e).__name__, getattr(e, "reason", ""))
'''

WORKFLOW = """
name: Two states
initial: draft
default_access: deny
create:
  by: { position: lead }
  assign:
    checker: { from: unit, min: 1, max: 1 }
states:
  draft:
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on:
      submit: { to: checking, by: { assigned: checker } }
  checking:
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on:
      finish: { to: done, by: { assigned: checker } }
  done:
    access:
      - { who: { assigned: checker }, serve: latest, find: latest }
    on: {}
"""


def decision(tmp_path, name):
    src = tmp_path / "src"
    shutil.copytree(ROOT / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
    if name:
        M.apply(name, tmp_path)
    (tmp_path / "workflow.yml").write_text(WORKFLOW, encoding="utf-8")
    (tmp_path / "program.py").write_text(PROGRAM, encoding="utf-8")
    out = subprocess.run([sys.executable, str(tmp_path / "program.py")], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": f"{src}:{ROOT}/eval:{ROOT}/.vendor", "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr[-400:]  # a crash is not a decision
    return out.stdout.strip().splitlines()[-1]


def test_the_engine_refuses_an_action_the_state_does_not_accept(tmp_path):
    assert decision(tmp_path, None) == "REFUSED Refused not_accepted"


def test_the_planted_fault_accepts_it_and_does_not_crash(tmp_path):
    assert decision(tmp_path, "accept_action_from_any_state") == "ACCEPTED done"
