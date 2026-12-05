"""The oracle imports nothing from docflow: in a fresh interpreter that sees only eval/, using it (a document created, an action decided
and applied, a signature over the text it writes for a version) leaves `docflow` out of sys.modules."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent

SCRIPT = r'''
import sys
sys.path[:0] = [sys.argv[1]]
import yaml
from evalkit.oracle.policy import from_dict
from evalkit.oracle.doc import Cast, Doc, version_sha, _evaluation_texts
SIGN = """
name: sign
initial: draft
default_access: deny
create:
  by: { position: lead }
states:
  draft:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on:
      upload: { to: draft, by: { position: lead } }
      sign: { to: signed, by: { position: lead }, requires: { type: signature } }
  signed:
    access:
      - { who: { position: lead }, serve: latest, find: latest }
    on: {}
"""
d = Doc.create(from_dict(yaml.safe_load(SIGN)), Cast.from_people({"lead": {"org": "O", "unit": "U", "positions": ["lead"]}}),
               {"org": "O", "members": {}}, "O", "d", "lead", "lead", None, None)
assert d.apply("lead", "upload").allowed and d.version == 2
sig = {"signature": {"ref": "r", "digest": version_sha(_evaluation_texts("d", 2))}}
assert d.decide("lead", "sign", sig).allowed and d.apply("lead", "sign", sig).allowed and d.state == "signed"
print(sorted(m for m in sys.modules if m == "docflow" or m.startswith("docflow.")))
'''


def test_the_oracle_imports_nothing_from_docflow():
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    out = subprocess.run([sys.executable, "-I", "-c", SCRIPT, str(ROOT / "eval")], capture_output=True, text=True, env=env, cwd=ROOT / "eval")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]", out.stdout
