"""The coverage walk sets (`evalkit.coverage`) sent over HTTP, in the way `http_replay` sends the grid.

    python -m evalkit.http_replay <workflow|all> --coverage standard,variants,returns,moves [--paths N | --shard I/N] [--repo memory|postgres]

`HttpCoverageRun` is the grid over HTTP (`HttpRun`) with what the coverage run adds (`evalkit.coverage.run.CoverageRun`): a person who has
moved is asked in every later situation, the version number that does not exist (n+1) is requested, and each request carries the key of the
decision it asks. Nothing of the coverage package is changed or copied: it is imported. A move is the host's own call (`World.add_user`: the
identity provider's record of the person changes); no route takes one, so it is applied to the served world directly.

Needs the coverage package next to this file (`evalkit/coverage/`) and the world files' `coverage:` sections; without them the import fails.
"""

from __future__ import annotations

import time

from . import model as model_mod
from .coverage import spec as spec_mod
from .coverage import suite
from .coverage import walks as W
from .coverage.run import CoverageRun, kind_of, person_record
from .http_replay import HttpRun, per_channel
from .oracle import Cast, Decision, Doc
from .people import classify


class HttpCoverageRun(HttpRun, CoverageRun):
    """MRO: this class, `HttpRun` (the HTTP routes), `CoverageRun` (moves, n+1, decision keys), `Run` (the grid)."""

    def _begin(self, path) -> dict:
        return {"cast": Cast(dict(self.cast)), "moved": set()}  # a move changes the oracle's cast: each walk has its own

    def _oracle(self, path, pc):
        return self._oracle_doc_in(pc["cast"], path.attrs)

    def _walk(self, path, store):
        return W.replay(self.spec, self.model, path.attrs, path.steps, path.id, store)

    def _oracle_step(self, odoc, step, pc):
        if step.action == W.MOVE:
            odoc.move(step.input["person"], **W.changes_of(step))
            pc["moved"].add(step.input["person"])
            return None
        return odoc.apply(step.actor, step.action, step.input, step.event)

    def _http_step(self, step, pc):
        if step.action == W.MOVE:
            W.apply_move(self.h.world, step.input["person"], W.changes_of(step))  # the host's call, not a route
            return None
        return self.h.step(step)

    def _people(self, odoc, pc) -> list:
        classes = classify(pc["cast"], odoc, self.terms)
        from .people import representatives

        reps = [(c, p) for p, c in sorted(classes.items())] if self.everyone else list(representatives(classes).items())
        asked = {p for _, p in reps}
        return reps + [(classes[p], p) for p in sorted(pc["moved"]) if p not in asked]

    def _ctx_extra(self) -> dict:
        return {"variant": self.label}

    def _situation_checks(self, odoc, sit, path, pc) -> None:
        """The requests the set's variant adds (`coverage.variants.<name>.checks` of the world file), each in the state it names, sent over
        HTTP like every other action (channel `action_check`), as the in-process coverage run sends them (`CoverageRun._checks`)."""
        if not self.checks:
            return
        classes = classify(pc["cast"], odoc, self.terms)
        key = W.situation_key(odoc, self.model.states)
        for c in self.checks:
            if "create" in c:
                if sit.index == 0:  # a creation request: once per walk, in its first situation, as the in-process run sends it
                    self._create_check_http(c, odoc, path, pc, classes, key)
                continue
            if c.get("state") not in (None, odoc.state):
                continue
            person = c["by"]
            ctx = {"workflow": self.workflow, "path": path.id, "index": sit.index, "state": odoc.state, "class": classes[person], "person": person, **self._ctx_extra()}
            n0 = len(self.records)
            self._action_http(odoc, ctx, person, c["action"], c["action"], dict(c.get("input") or {}), channel="action_check")
            rec = person_record(pc["cast"][person])
            for r in self.records[n0:]:
                r["dkey"] = (self.workflow, self.label, tuple(sorted(path.attrs.items())), key, rec, kind_of(r))
                self.decisions.add(r["dkey"])

    def _create_check_http(self, c: dict, odoc, path, pc, classes: dict, key) -> None:
        """A creation request a variant adds (`create`: its name), sent over HTTP (channel `create_check`): `by` posts the document, naming the owner
        (`owner`, else the spec's) and the assignments of `assign` merged over the spec's, with the walk's attributes, on a copy of the world with no
        document, as the grid's creations are sent (`HttpRun._create`). The expectation is the oracle's creation rule on the same request (as
        `CoverageRun._create_check` asks it) and the host's rule as the grid applies it: a creation the rule accepts by a person who does not belong to
        the workspace is refused by the host (`refused_by_host_policy`, counted on its own)."""
        s, person = self.spec, c["by"]
        owner = c.get("owner", s.owner)
        assign = {**s.assign, **{k: list(v) for k, v in (c.get("assign") or {}).items()}}
        named = {k: v for k, v in assign.items() if k in ((self.policy.create or {}).get("assign") or {})}
        made = Doc.create(self.policy, Cast(dict(self.cast)), self.ws, self.ws.get("org"), s.doc_id, owner, person, named or None, dict(path.attrs) or None, s.invited)
        want = made if isinstance(made, Decision) else Decision(True)
        by_host = want.allowed and not self._member(person)
        if by_host:
            want = Decision(False, "refused_by_host_policy")
        machine = self.h.world.workflows[s.workflow]
        body_assign = {k: v for k, v in assign.items() if machine.create and k in machine.create.assign}
        t = time.perf_counter()
        r = self.h.create_on_copy(person, dict(path.attrs), owner=None if owner == person else owner, assign=body_assign or None)
        got = r.status_code == 200
        if r.status_code not in (200, 403):
            self.unexpected.append((person, "create_check", c["create"], r.status_code))
        ctx = {"workflow": self.workflow, "path": path.id, "index": 0, "state": odoc.state, "class": classes[person], "person": person, **self._ctx_extra()}
        rec = {**ctx, "channel": "create_check", "target": c["create"], "want": want.allowed, "got": got, "agree": got == want.allowed,
               "leak": got and not want.allowed, "denial": (not got) and want.allowed, "wrong_version": False,
               "ms": round((time.perf_counter() - t) * 1000, 3), "reason_system": None if got else r.status_code, "reason_oracle": want.reason,
               "refused_by_host_policy": by_host}
        rec["dkey"] = (self.workflow, self.label, tuple(sorted(path.attrs.items())), key, person_record(pc["cast"][person]), kind_of(rec))
        self.records.append(rec)
        self.decisions.add(rec["dkey"])

    def _stamp(self, recs, path, odoc, pc, person) -> None:
        key = W.situation_key(odoc, self.model.states)
        rec = person_record(pc["cast"][person])
        for r in recs:
            r["dkey"] = (self.workflow, self.label, tuple(sorted(path.attrs.items())), key, rec, kind_of(r))
            self.decisions.add(r["dkey"])


def run_sets(workflow: str, only: set[str] | None, max_walks: int | None = None, repo: str = "memory", shard: tuple[int, int] | None = None) -> dict:
    t0 = time.time()
    res = {"workflow": workflow, "repo": repo, "sets": {}, "disagreements": [], "channels": {}}
    decisions: set = set()
    total = 0
    checks = spec_mod.load(workflow).checks  # the requests each variant adds, as `suite.make_run` gives them to the in-process run
    for s in suite.build_sets(workflow, only):
        label, spec, walks = s.label, s.spec, s.walks
        walks = walks[:max_walks] if shard is None else walks[shard[0] :: shard[1]]  # a shard: every N-th walk of each set, so N machines together run every walk once
        model = model_mod.from_machine(workflow, spec.machine())
        run = HttpCoverageRun(workflow, spec, model, walks, label=label, variant=s.variant, checks=checks.get(s.variant, []), repo=repo).run()
        bad = run.disagreements()
        reasons = run.reason_disagreements()
        decisions |= run.decisions
        total += len(run.records)
        for c, v in per_channel(run).items():
            acc = res["channels"].setdefault(c, {k: 0 for k in v})
            for k in v:
                acc[k] += v[k]
        res["sets"][label] = {"walks": len(walks), "records": len(run.records), "http_calls": run.http_calls, "decisions": len(run.decisions), "disagreements": len(bad),
                              "step_findings": run.step_findings, "unexpected_statuses": len(run.unexpected), "reason_disagreements": len(reasons), "walk_ids": [w.id for w in walks]}
        res["disagreements"] += [{k: r[k] for k in ("variant", "path", "index", "person", "channel", "target", "want", "got", "state")} for r in bad[:10]]
        res.setdefault("reason_disagreements", []).extend({k: r.get(k) for k in ("variant", "path", "index", "person", "channel", "target", "want", "got", "reason_oracle", "reason_engine", "reason_system", "reason_agree", "api_agree", "state")} for r in reasons[:10])
        print(f"   {label:34s} walks {len(walks):4d} records {len(run.records):7d} HTTP calls {run.http_calls:7d} decisions {len(run.decisions):6d} disagreements {len(bad)} step findings {len(run.step_findings)} unexpected {len(run.unexpected)}", flush=True)
    res["records"], res["decisions"], res["seconds"] = total, len(decisions), round(time.time() - t0, 1)
    res["reason_mismatches"] = sum(v["reason_disagreements"] for v in res["sets"].values())  # the refusal-reason mismatches of every set (`reason_disagreements` holds the first ten of each)
    res["http_calls"] = sum(v["http_calls"] for v in res["sets"].values())
    print(f"{workflow}: {total} records, {res['http_calls']} HTTP calls, {len(decisions)} distinct decisions, {len(res['disagreements'])} disagreements, {res['reason_mismatches']} refusal-reason mismatches, {res['seconds']} s", flush=True)
    return res
