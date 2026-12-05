"""Round moves: walks in which a person leaves the group an action's `by` names while that action is collecting people's approvals, played on
the engine and on the oracle step by step.

The workflow is the fixture `fixtures/committee_by_group.yml` (none of the 8 workflows of the paper names the people an approval counts by a
group or position: they name assigned people, whom no move changes). Its two actions that count people, `approve` (pass: all) in `review` and
`decide` (pass: majority) in `board`, are taken by `{group: committee}`; the committee is c1 to c4.

For each of the two actions, each number k of members who approve before the move (0 to 3) and each member m: the document is brought to the
action's state, the first k members approve, m leaves the group (the host's move: `World.add_user` with no groups; the oracle's `Doc.move`), and
then every member who has not approved yet tries to, one at a time, m included, until the document leaves the state. After every step the engine
and the oracle are compared: whether the step is accepted, and the state the document is in. A step one accepts and the other refuses, or a
state that differs, is a disagreement.

    python -m evalkit.round_moves [--json out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docflow.support.model import Refused

from .oracle import Cast, Doc
from .oracle.policy import load_policy
from .worlds import Spec, build_world

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "committee_by_group.yml"
COMMITTEE = ("c1", "c2", "c3", "c4")
ACTIONS = (("review", "approve", ()), ("board", "decide", (("approve", COMMITTEE),)))  # (state, action, steps that bring the document there)


def spec() -> Spec:
    people = {"a1": {"org": "O1", "unit": "U1"}, **{c: {"org": "O1", "unit": "U1", "groups": ["committee"]} for c in COMMITTEE}}
    members = {"a1": "contributor", **{c: "viewer" for c in COMMITTEE}}
    return Spec(workflow="committee_by_group", people=people, workspaces={"W1": {"org": "O1", "members": members}}, workspace="W1", doc_id="d1",
                owner="a1", creator="a1", invited=[], assign={}, attrs={}, workflow_file=FIXTURE)


def walks() -> list[dict]:
    """Every walk: the steps (("act", person, action) or ("move", person)), and what it is."""
    out = []
    for state, action, before in ACTIONS:
        lead = [("act", p, a) for a, people in before for p in people]
        for k in range(len(COMMITTEE)):
            for m in COMMITTEE:
                voted = list(COMMITTEE[:k])
                rest = [p for p in COMMITTEE if p not in voted]
                steps = [*lead, *[("act", p, action) for p in voted], ("move", m), *[("act", p, action) for p in rest]]
                out.append({"id": f"{action}:k{k}:{m}", "state": state, "action": action, "steps": steps, "first_compared": len(lead)})
    return out


def play(walk: dict) -> list[dict]:
    """The steps of one walk on the engine and on the oracle, with what each did; stops once the document has left the action's state on both."""
    s = spec()
    machine = s.machine()
    world = build_world(s, {}, machine)
    policy = load_policy(s.workflow_path)
    od = Doc.create(policy, Cast.from_people(s.people), s.workspaces[s.workspace], s.workspaces[s.workspace].get("org"), s.doc_id, s.owner, s.creator, None, None, s.invited)
    rows = []
    for i, step in enumerate(walk["steps"]):
        if step[0] == "move":
            u = world.users[step[1]]
            world.add_user(step[1], u.org, (), u.org_admin, u.unit, u.positions, u.attrs)
            od.move(step[1], groups=())
            rows.append({"step": i, "move": step[1]})
            continue
        _, person, action = step
        try:
            world.act(s.doc_id, person, action, input={})
            got, reason = True, None
        except Refused as r:
            got, reason = False, r.reason
        want = od.apply(person, action, {}, None)
        rows.append({"step": i, "person": person, "action": action, "engine": got, "engine_reason": reason, "oracle": want.allowed,
                     "oracle_reason": want.reason, "engine_state": world.state_of(s.doc_id), "oracle_state": od.state, "compared": i >= walk["first_compared"]})
        if world.state_of(s.doc_id) != walk["state"] and od.state != walk["state"] and i >= walk["first_compared"]:
            break
    return rows


def check() -> dict:
    compared = disagreements = 0
    first = []
    all_walks = walks()
    for w in all_walks:
        for r in play(w):
            if "move" in r or not r["compared"]:
                continue
            compared += 1
            if r["engine"] != r["oracle"] or r["engine_state"] != r["oracle_state"]:
                disagreements += 1
                if len(first) < 5:
                    first.append({"walk": w["id"], **r})
    return {"workflow": "committee_by_group (fixture)", "walks": len(all_walks), "compared": compared, "disagreements": disagreements, "first": first}


def main(argv: list[str]) -> None:
    out = argv[argv.index("--json") + 1] if "--json" in argv else None
    r = check()
    print(f"{r['workflow']}: {r['walks']} walks, {r['compared']} steps compared, {r['disagreements']} differ from the oracle")
    if out:
        Path(out).write_text(json.dumps([r], indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
