"""The added workflow-file mutants (evalkit.mutate_more): each operator makes the edit it names, invalid mutants are marked, S1 holds exactly the sites of the
twelve operators on new or changed elements, and the generator of the published sample (evalkit.mutate) is unchanged."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from evalkit import mutate as M
from evalkit import mutate_more as X
from evalkit.w1 import mutate_published as MP

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "workflows"


def raw(name):
    return M.load_raw(WF / f"{name}.yml")


def site(r, op, desc_start):
    found = [s for s in X.s2_sites(r) if s[0] == op and s[1].startswith(desc_start)]
    assert len(found) == 1, (op, desc_start, [s[1] for s in X.s2_sites(r) if s[0] == op])
    return found[0]


def apply(r, s):
    m = copy.deepcopy(r)
    s[2](m)
    return m


# ---------------------------------------------------------------- the generator of the published sample


MUTATE_PY_SHA256 = "3291007628b7adbb48b2e4632c62fc5624547d6e49605ba6a266366ce2003b52"  # eval/evalkit/mutate.py
PUBLISHED_GENERATOR_DIGEST = "6e841f5f31f560962cccf3dcfd767c33996d359816f93538a3a6ced3f63021c4"  # sha256 over (workflow, op, desc, hash, status) of every mutant evalkit.mutate makes of the 8 files


def _published_digest():
    h = hashlib.sha256()
    n = 0
    for wf in X.WORKFLOWS:
        for m in M.generate_mutants(WF / f"{wf}.yml"):
            h.update(json.dumps([wf, m["op"], m["desc"], m.get("hash"), m["status"]]).encode())
            n += 1
    return n, h.hexdigest()


def test_mutate_py_is_the_file_of_the_published_run():
    assert hashlib.sha256((ROOT / "eval/evalkit/mutate.py").read_bytes()).hexdigest() == MUTATE_PY_SHA256


def test_the_published_generator_makes_the_same_mutants_as_before():
    n, d = _published_digest()
    assert n == 2028 and d == PUBLISHED_GENERATOR_DIGEST


def test_the_generator_here_makes_byte_identical_mutants_from_the_same_sites():
    for wf in X.WORKFLOWS:
        r = raw(wf)
        assert X.generate(r, M.sites(r)) == M.generate_mutants(WF / f"{wf}.yml")


def test_importing_and_running_leaves_the_published_pipeline_generator_in_place(monkeypatch):
    assert MP.generate_mutants is M.generate_mutants

    def boom(*a, **k):
        assert MP.generate_mutants is not M.generate_mutants  # replaced for the call only
        raise RuntimeError("stop")

    monkeypatch.setattr(MP, "analyse", boom)
    with pytest.raises(RuntimeError):
        X.run("card1_policy_analysis_simple", "S2", new_walks=False)
    assert MP.generate_mutants is M.generate_mutants


# ---------------------------------------------------------------- S1: the site filter


def test_s1_holds_exactly_the_sites_on_new_or_changed_elements():
    for wf in X.WORKFLOWS:
        r, sub = raw(wf), M.load_raw(X.SUBMITTED / f"{wf}.yml")
        new = X.changed(r, sub)
        s1 = {(op, d) for op, d, _, _ in X.s1_sites(r, sub)}
        old_states = set(sub["states"])
        for op, d, _ in M.sites(r):
            t = X.touched(r, op, d)
            on_new = bool(t & new) or (d.endswith(": add upload") and d.split(":")[0] not in old_states)
            assert ((op, d) in s1) == on_new, (wf, op, d)


def test_unchanged_files_and_guidance_only_changes_give_no_s1_mutant():
    for wf in ("card1_policy_analysis_simple", "regulation_single"):  # only state guidance changed, which the twelve operators do not edit
        r, sub = raw(wf), M.load_raw(X.SUBMITTED / f"{wf}.yml")
        assert X.changed(r, sub) and all(n.endswith(".guidance") for n in X.changed(r, sub))
        assert list(X.s1_sites(r, sub)) == []
    r = raw("card2_policy_analysis_individual")
    assert list(X.s1_sites(r, r)) == []  # against itself nothing is new


def test_changed_elements_of_card2():
    r, sub = raw("card2_policy_analysis_individual"), M.load_raw(X.SUBMITTED / "card2_policy_analysis_individual.yml")
    assert X.changed(r, sub) == {"working_document.guidance", "group_head_review.guidance", "submitted.guidance",
                                 "working_document.on.submit_for_review", "working_document.on.submit_without_group"}


def test_each_mutant_edits_only_the_elements_it_names():
    for wf in X.WORKFLOWS:
        r = raw(wf)
        before = X.elements(r)
        items = [(op, d, fn, X.touched(r, op, d)) for op, d, fn in M.sites(r) if op not in ("drop_rule", "reorder_rules")] + [s[:4] for s in X.s2_sites(r)]
        for op, d, fn, t in items:
            after = X.elements(apply(r, (op, d, fn)))
            diff = {n for n in set(before) | set(after) if before.get(n, "<absent>") != after.get(n, "<absent>")}
            assert diff and diff <= t, (wf, op, d, diff, t)


# ---------------------------------------------------------------- S2: one edit per operator


def test_every_operator_has_a_site_and_is_documented():
    ops = {s[0] for wf in X.WORKFLOWS for s in X.s2_sites(raw(wf))}
    assert ops == set(X.OPERATORS) - set(X.NO_SITE) and set(X.NO_SITE) <= set(X.OPERATORS)


def test_action_guards():
    r = raw("card2_policy_analysis_individual")
    m = apply(r, site(r, "action_guard_drop", "working_document.on.submit_for_review: remove unless"))
    assert "unless" not in m["states"]["working_document"]["on"]["submit_for_review"]
    m = apply(r, site(r, "action_guard_invert", "working_document.on.submit_without_group: when"))
    t = m["states"]["working_document"]["on"]["submit_without_group"]
    assert "when" not in t and t["unless"] == {"group": "none"}


def test_pass_and_choices():
    k, c = raw("knowledge_asset"), raw("card7_official_document")
    assert apply(k, site(k, "pass_change", "quality_assurance.on.approve:"))["states"]["quality_assurance"]["on"]["approve"]["requires"]["pass"] == "all"
    assert apply(c, site(c, "pass_change", "under_approval.on.approve:"))["states"]["under_approval"]["on"]["approve"]["requires"]["pass"] == "majority"
    assert apply(c, site(c, "pass_change", "approved.on.sign:"))["states"]["approved"]["on"]["sign"]["requires"]["pass"] == "all"
    m = apply(k, site(k, "choices_drop", "quality_assurance.on.approve:"))
    assert m["states"]["quality_assurance"]["on"]["approve"]["requires"] == {"type": "approval", "pass": "majority"}
    m = apply(k, site(k, "choose_drop_value", "disseminated.on.set_level:"))
    assert m["states"]["disseminated"]["on"]["set_level"]["choose"]["level"] == ["named", "unit", "organization"]


def test_assign_entries():
    k, c, a = raw("knowledge_asset"), raw("card7_official_document"), raw("card2_policy_analysis_individual")
    e = lambda m: m["states"]["awaiting_committee"]["on"]["form_committee"]["assign"]["committee"]
    assert "odd" not in e(apply(k, site(k, "assign_odd_drop", "awaiting_committee.on.form_committee.assign.committee")))
    assert "except" not in e(apply(k, site(k, "assign_except_drop", "awaiting_committee.on.form_committee.assign.committee")))
    assert e(apply(k, site(k, "assign_from_widen", "awaiting_committee.on.form_committee.assign.committee")))["from"] == "anyone"
    assert "max" not in apply(c, site(c, "assign_max_drop", "create.assign.signer"))["create"]["assign"]["signer"]
    assert apply(c, site(c, "assign_from_widen", "create.assign.approvers"))["create"]["assign"]["approvers"]["from"] == "unit"
    assert apply(a, site(a, "assign_from_widen", "create.assign.analyst"))["create"]["assign"]["analyst"]["from"] == "anyone"
    assert "min" not in apply(a, site(a, "create_min_drop", "create.assign.analyst"))["create"]["assign"]["analyst"]
    assert not [s for s in X.s2_sites(k) if s[0] == "create_min_drop"]  # an action's min is left to evalkit.mutate (transition_guard)


def test_create_and_attributes():
    c, a = raw("card7_official_document"), raw("card2_policy_analysis_individual")
    assert apply(c, site(c, "create_by", "create.by"))["create"]["by"] == {"position": "leadership"}
    assert apply(a, site(a, "create_by", "create.by"))["create"]["by"] == "anyone"
    assert list(apply(c, site(c, "create_assign_drop", "create.assign: remove signer"))["create"]["assign"]) == ["approvers"]
    assert apply(c, site(c, "create_set_drop", "create.set: remove recipient_post"))["create"]["set"] == ["secrecy", "recipient_unit"]
    assert apply(c, site(c, "attr_values_drop", "attributes.secrecy"))["attributes"]["secrecy"]["values"] == ["R", "T", "B"]


def test_one_conjunct_of_an_all():
    a = raw("card2_policy_analysis_individual")
    s = site(a, "all_drop_conjunct", 'group_head_review.access[1].who.all: remove {"position": "group_head"}')
    assert apply(a, s)["states"]["group_head_review"]["access"][1]["who"] == {"all": [{"same": {"group": "group"}}]}
    c = raw("card7_official_document")
    s = site(c, "all_drop_conjunct", 'signed.access[0].who[2].all: remove {"same": {"unit": "recipient_unit"}}')
    assert apply(c, s)["states"]["signed"]["access"][0]["who"][2] == {"all": [{"same": {"position": "recipient_post"}}]}
    k = raw("knowledge_asset")
    s = site(k, "all_drop_conjunct", 'awaiting_committee.on.form_committee.by.all: remove "unit"')
    assert apply(k, s)["states"]["awaiting_committee"]["on"]["form_committee"]["by"] == {"all": [{"group": "knowledge management"}]}


def test_guidance():
    k = raw("knowledge_asset")
    assert "guidance" not in apply(k, site(k, "guidance_state_drop", "awaiting_committee: remove"))["states"]["awaiting_committee"]
    m = apply(k, site(k, "guidance_state_copy", "working: guidance -> that of disseminated"))  # no state before it: the next one with other text
    assert m["states"]["working"]["guidance"] == k["states"]["disseminated"]["guidance"]
    m = apply(k, site(k, "guidance_state_copy", "disseminated: guidance -> that of quality_assurance"))
    assert m["states"]["disseminated"]["guidance"] == k["states"]["quality_assurance"]["guidance"]
    assert "guidance" not in apply(k, site(k, "guidance_rule_drop", "quality_assurance.access[2]:"))["states"]["quality_assurance"]["access"][2]
    c = raw("card1_policy_analysis_simple")  # a state with no guidance is given the other state's
    assert apply(c, site(c, "guidance_state_copy", "finalized:"))["states"]["finalized"]["guidance"] == c["states"]["working_document"]["guidance"]


def test_events_and_initial():
    r = raw("regulation_single")
    assert apply(r, site(r, "event_swap", "review.on.promulgate:"))["states"]["review"]["on"]["promulgate"]["event"] == "amendment_in_force"
    assert apply(r, site(r, "event_swap", "in_force.on.repeal:"))["states"]["in_force"]["on"]["repeal"]["event"] == "promulgated"
    assert apply(r, site(r, "event_drop", "review.on.promulgate:"))["states"]["review"]["on"]["promulgate"] == {"to": "in_force"}
    assert apply(r, site(r, "event_wrong_target", "amended.on.amend:"))["states"]["amended"]["on"]["amend"]["to"] == "repealed"
    assert apply(r, site(r, "initial_change", "initial"))["initial"] == "review"
    assert not [s for wf in X.WORKFLOWS if wf != "regulation_single" for s in X.s2_sites(raw(wf)) if s[0].startswith("event_")]


def test_one_mutant_per_operator_per_site():
    for wf in X.WORKFLOWS:
        ds = [(s[0], s[1]) for s in X.s2_sites(raw(wf))]
        assert len(ds) == len(set(ds)), wf


# ---------------------------------------------------------------- invalid mutants


def test_a_mutant_the_engine_will_not_load_is_invalid_and_says_why():
    r = raw("card1_policy_analysis_simple")
    ms = X.loadable(X.generate(r, [("t", "to nowhere", lambda m: m["states"]["working_document"]["on"]["upload"].__setitem__("to", "nowhere"), {"working_document.on.upload"}),
                                   ("t", "fine", lambda m: m["states"]["working_document"]["on"].pop("upload"), {"working_document.on.upload"})]))
    assert ms[0]["status"] == "invalid" and "nowhere" in ms[0]["why"]
    assert ms[1]["status"] == "pending"


def test_a_site_that_cannot_be_applied_is_invalid():
    r = raw("card1_policy_analysis_simple")
    ms = X.generate(r, [("t", "missing", lambda m: m["states"]["nowhere"].pop("x"), {"initial"})])
    assert ms[0]["status"] == "invalid" and ms[0]["why"].startswith("site not applicable")


# ---------------------------------------------------------------- operators for the remaining parts of the language


def test_same_swap_and_same_drop():
    c = raw("card7_official_document")
    m = apply(c, site(c, "same_swap", "signed.access[0].who[2].all[0]:"))
    assert m["states"]["signed"]["access"][0]["who"][2]["all"][0] == {"same": {"unit": "recipient_unit"}}
    m = apply(c, site(c, "same_swap", "stored.access[0].who[2].all[1]:"))
    assert m["states"]["stored"]["access"][0]["who"][2]["all"][1] == {"same": {"position": "recipient_post"}}
    o = raw("policy_analysis_other_unit_single")
    m = apply(o, site(o, "same_swap", "shared_with_requesting_unit.access[4].who.all[1]:"))
    assert m["states"]["shared_with_requesting_unit"]["access"][4]["who"]["all"][1] == {"same": {"group": "group"}}
    a = raw("card2_policy_analysis_individual")  # one pair in the file: swapped to unit/unit
    s = site(a, "same_swap", "group_head_review.access[1].who.all[1]:")
    assert apply(a, s)["states"]["group_head_review"]["access"][1]["who"]["all"][1] == {"same": {"unit": "unit"}} and s[4] is None
    assert len([s for wf in ("card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "policy_analysis_team_single")
                for s in X.s2_sites(raw(wf)) if s[0] == "same_swap"]) == 14
    # a same outside an all: dropped from its list of terms (no such site in the final files)
    r = {"name": "t", "initial": "a", "states": {"a": {"access": [{"who": ["author", {"same": {"unit": "u"}}], "serve": "latest"}], "on": {}}}}
    s = [x for x in X.s2_sites(r) if x[0] == "same_drop"]
    assert len(s) == 1 and apply(r, s[0])["states"]["a"]["access"][0]["who"] == ["author"]
    assert not [x for wf in X.WORKFLOWS for x in X.s2_sites(raw(wf)) if x[0] == "same_drop"]


def test_by_value_swap():
    t, c, k = raw("policy_analysis_team_single"), raw("card7_official_document"), raw("knowledge_asset")
    assert apply(t, site(t, "by_value_swap", "submitted.on.hand_over.by:"))["states"]["submitted"]["on"]["hand_over"]["by"] == {"assigned": "team"}
    assert apply(t, site(t, "by_value_swap", "create.by:"))["create"]["by"] == {"position": "filing"}
    m = apply(t, site(t, "by_value_swap", "group_head_review.on.pass_to_leadership.by.all[0]:"))
    assert m["states"]["group_head_review"]["on"]["pass_to_leadership"]["by"]["all"][0] == {"position": "leadership"}
    assert apply(c, site(c, "by_value_swap", "approved.on.sign.by:"))["states"]["approved"]["on"]["sign"]["by"] == {"assigned": "approvers"}
    m = apply(k, site(k, "by_value_swap", "awaiting_committee.on.form_committee.by.all[0]:"))
    assert m["states"]["awaiting_committee"]["on"]["form_committee"]["by"]["all"][0] == {"group": "committee"}
    # the attribute names inside a same are not positions
    assert not [s for wf in X.WORKFLOWS for s in X.s2_sites(raw(wf)) if s[0] == "by_value_swap" and ("recipient_post" in s[1] or "-> group\n" in s[1])]
    assert not [s for s in X.s2_sites(raw("card2_policy_analysis_individual")) if s[0] == "by_value_swap" and "assigned" in s[1]]  # one declared role


def test_action_guard_value_and_requires_type():
    a = raw("card2_policy_analysis_individual")
    m = apply(a, site(a, "action_guard_value", "working_document.on.submit_for_review: unless.group"))
    assert m["states"]["working_document"]["on"]["submit_for_review"]["unless"] == {"group": "None"}
    r = {"name": "t", "initial": "a", "attributes": {"level": {"values": ["x", "y", "z"]}},
         "states": {"a": {"on": {"go": {"to": "a", "by": "author", "when": {"level": "z"}}}}}}
    assert apply(r, site(r, "action_guard_value", "a.on.go: when.level"))["states"]["a"]["on"]["go"]["when"] == {"level": "x"}  # the next allowed value
    c = raw("card7_official_document")
    assert apply(c, site(c, "requires_type_swap", "under_approval.on.approve:"))["states"]["under_approval"]["on"]["approve"]["requires"]["type"] == "signature"
    assert apply(c, site(c, "requires_type_swap", "approved.on.sign:"))["states"]["approved"]["on"]["sign"]["requires"]["type"] == "approval"


def test_rule_guidance_copy():
    k = raw("knowledge_asset")
    text = k["states"]["working"]["access"][1]["guidance"]
    assert apply(k, site(k, "guidance_rule_copy", "working.access[0]:"))["states"]["working"]["access"][0]["guidance"] == text
    s = site(k, "guidance_rule_copy", "disseminated.access[0]:")
    assert s[4] == "equivalent by definition: the rule's state already gives this guidance"
    # between rules with other texts
    r = {"name": "t", "initial": "a", "states": {"a": {"access": [{"who": "author", "serve": "latest", "guidance": "one"}, {"who": "unit", "serve": "latest", "guidance": "two"}], "on": {}}}}
    assert apply(r, site(r, "guidance_rule_copy", "a.access[0]:"))["states"]["a"]["access"][0]["guidance"] == "two"


def test_attribute_values_copy_reaches_the_new_attributes_of_card7():
    c = raw("card7_official_document")
    for a in ("recipient_post", "recipient_unit"):
        assert apply(c, site(c, "attr_values_copy", f"attributes.{a}:"))["attributes"][a] == {"values": ["SR", "R", "T", "B"]}
    assert not [s for s in X.s2_sites(raw("card2_policy_analysis_individual")) if s[0] == "attr_values_copy"]  # no attribute there has values


# ---------------------------------------------------------------- exclusions


def test_removing_a_min_equal_to_the_default_is_equivalent_and_not_run():
    a = raw("card2_policy_analysis_individual")
    assert site(a, "create_min_drop", "create.assign.analyst")[4] == "equivalent by definition: min defaults to 1"
    t = raw("policy_analysis_team_single")
    assert site(t, "create_min_drop", "create.assign.team")[4] is None  # min 0: removing it changes the rule
    ms = {m["desc"]: m for m in X.generate(a, X.s2_sites(a))}
    assert ms["create.assign.analyst: remove min 1"]["status"] == "equivalent"
    assert X.known_equivalent({"states": {"s": {"on": {"a": {"assign": {"n": {"from": "unit", "min": 1}}}}}}}, "transition_guard", "s.on.a: remove assign.n.min")
    assert not X.known_equivalent({"states": {"s": {"on": {"a": {"assign": {"n": {"from": "unit", "min": 3}}}}}}}, "transition_guard", "s.on.a: remove assign.n.min")


def test_pass_change_where_one_person_gives_the_part_is_equivalent():
    c = raw("card7_official_document")
    assert site(c, "pass_change", "approved.on.sign:")[4] == "equivalent by definition: single person (max 1)"
    assert site(c, "pass_change", "under_approval.on.approve:")[4] is None
    assert X.single_person(c, "author") and not X.single_person(c, {"assigned": "approvers"})


def test_s1_leaves_out_the_mutants_of_the_published_sample():
    ms = [m for wf in X.WORKFLOWS for m in X.generate_set("S1", WF / f"{wf}.yml")]
    pub = [m for m in ms if m["status"] == X.PUBLISHED]
    assert len(pub) == 23
    assert ("drop_rule", "signed.access[0]: delete") in {(m["op"], m["desc"]) for m in pub}
    for wf in X.WORKFLOWS:
        carried = X.carried_over(WF / f"{wf}.yml")
        expect = 31 if wf == "card1_policy_analysis_simple" else 60  # the simple workflow's sample was all of its mutants
        assert len(carried) == expect
        assert {(m["op"], m["desc"]) for m in X.generate_set("S1", WF / f"{wf}.yml") if m["status"] == X.PUBLISHED} == \
               {(m["op"], m["desc"]) for m in X.generate_set("S1", WF / f"{wf}.yml")} & carried


def test_the_run_never_gets_a_mutant_of_the_published_sample(monkeypatch):
    seen = {}

    def fake(workflow, *a, **k):
        seen["mutants"] = MP.generate_mutants(WF / f"{workflow}.yml")
        return {"records": [], "crashed": []}

    monkeypatch.setattr(MP, "analyse", fake)
    X.run("card7_official_document", "S1", new_walks=False)
    assert seen["mutants"] and not [m for m in seen["mutants"] if m["status"] == X.PUBLISHED]


# ---------------------------------------------------------------- every new or changed element is reached


def test_every_new_or_changed_element_is_touched_by_a_mutant_that_is_run():
    for wf in X.WORKFLOWS:
        r, sub = raw(wf), M.load_raw(X.SUBMITTED / f"{wf}.yml")
        run = [m for s in ("S1", "S2") for m in X.loadable(X.generate_set(s, WF / f"{wf}.yml")) if m["status"] == "pending"]
        reached = set().union(*[set(m["elements"]) for m in run]) if run else set()
        assert X.changed(r, sub) <= reached, (wf, X.changed(r, sub) - reached)


# ---------------------------------------------------------------- mutants that behave as another mutant, or as the original


def test_an_unless_value_no_document_holds_behaves_as_removing_the_unless():
    a = raw("card2_policy_analysis_individual")
    s = site(a, "action_guard_value", "working_document.on.submit_for_review: unless.group")
    assert s[4].startswith(X.SAME_AS + " action_guard_drop")
    assert site(a, "action_guard_value", "working_document.on.submit_without_group: when.group")[4] is None  # a when that never applies: kept
    ms = {m["desc"]: m for m in X.generate(a, X.s2_sites(a))}
    assert ms[s[1]]["status"] == "duplicate" and ms[s[1]]["why"] == s[4]
    r = {"name": "t", "initial": "a", "attributes": {"level": {"values": ["x", "y"]}},
         "states": {"a": {"on": {"go": {"to": "a", "by": "author", "unless": {"level": "x"}}}}}}
    assert site(r, "action_guard_value", "a.on.go: unless.level")[4] is None  # another value a document can hold: kept


def test_a_same_swap_that_repeats_the_other_condition_behaves_as_dropping_a_conjunct():
    c = raw("card7_official_document")
    for d in ("signed.access[0].who[2].all[0]:", "signed.access[0].who[2].all[1]:", "stored.access[0].who[2].all[0]:", "stored.access[0].who[2].all[1]:"):
        assert site(c, "same_swap", d)[4].startswith(X.SAME_AS + " all_drop_conjunct")
    o = raw("policy_analysis_other_unit_single")
    assert all(s[4] is None for s in X.s2_sites(o) if s[0] == "same_swap")


def test_guidance_copied_onto_a_rule_whose_people_get_nothing_is_equivalent():
    k = raw("knowledge_asset")
    for st in ("working", "awaiting_committee", "quality_assurance"):
        assert site(k, "guidance_rule_copy", f"{st}.access[5]:")[4].startswith("equivalent by definition: guidance goes out only with a document")
        assert site(k, "guidance_rule_copy", f"{st}.access[0]:")[4] is None


def test_the_check_of_the_published_sample_against_the_published_run(tmp_path, monkeypatch):
    monkeypatch.setattr(X, "WORKFLOWS", ("card1_policy_analysis_simple", "card7_official_document"))
    for wf in X.WORKFLOWS:
        recs = [{"op": op, "desc": d} for op, d in sorted(X.carried_over(WF / f"{wf}.yml"))]
        (tmp_path / f"mut-{wf}.json").write_text(json.dumps({"records": recs}))
    assert X.published_matches(tmp_path) == {"card1_policy_analysis_simple": True, "card7_official_document": True}
    recs = json.loads((tmp_path / "mut-card7_official_document.json").read_text())["records"][1:]
    (tmp_path / "mut-card7_official_document.json").write_text(json.dumps({"records": recs}))
    assert X.published_matches(tmp_path)["card7_official_document"] is False
    with pytest.raises(SystemExit) as e:
        X.main(["check-published", "--published-runs", str(tmp_path)])
    assert e.value.code == 1


def test_s2e_holds_exactly_the_s2_mutants_marked_equivalent_by_definition_and_runs_them():
    n = 0
    for wf in X.WORKFLOWS:
        s2 = [m for m in X.generate_set("S2", WF / f"{wf}.yml") if m["status"] == "equivalent" and m["why"].startswith(X.KNOWN_EQUIVALENT)]
        e = X.generate_set("S2E", WF / f"{wf}.yml")
        assert [(m["op"], m["desc"], m["hash"]) for m in e] == [(m["op"], m["desc"], m["hash"]) for m in s2]
        assert all(m["status"] == "pending" and m["known"].startswith(X.KNOWN_EQUIVALENT) for m in e)
        n += len(e)
    assert n == 17


# ---------------------------------------------------------------- the further walk sets, guarded


def test_an_error_on_the_further_walk_sets_is_a_crash_kill_and_is_kept():
    from docflow.support.model import Refused

    def kill(machine):
        raise Refused("attribute_needed", name="x")

    g = X.guard_kill(kill)
    g.note_text("a mutant")
    assert g(object()) is True
    h = hashlib.sha256(b"a mutant").hexdigest()[:16]
    assert g.outcome[h][0] == "crash" and "Refused" in g.outcome[h][1]


def test_a_run_over_the_time_limit_on_the_further_walk_sets_is_timed_out_not_killed():
    import time as _t

    g = X.guard_kill(lambda machine: _t.sleep(5) or True, timeout=1)
    g.note_text("slow")
    assert g(object()) is False
    assert g.outcome[hashlib.sha256(b"slow").hexdigest()[:16]][0] == "timed out"


def test_a_normal_answer_on_the_further_walk_sets_is_passed_through():
    g = X.guard_kill(lambda machine: False)
    g.note_text("t")
    assert g(object()) is False and g.outcome == {}
    g = X.guard_kill(lambda machine: True)
    g.note_text("t")
    assert g(object()) is True and g.outcome == {}


def test_the_run_restores_the_loader_of_the_published_pipeline(monkeypatch):
    before = MP.load_mutant
    monkeypatch.setattr(MP, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    with pytest.raises(RuntimeError):
        X.run("card1_policy_analysis_simple", "S2", new_walks=False)
    assert MP.load_mutant is before is M.load_mutant


# ---------------------------------------------------------------- the survivors on every walk set


def _tsv(tmp_path, rows):
    p = tmp_path / "survivors.tsv"
    p.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_the_survivor_list_holds_every_row_with_no_judgment(tmp_path):
    p = _tsv(tmp_path, [["S2", "card7_official_document", "949261f490b40c08", "pass_change", "under_approval.on.approve", "d1", "", ""],
                        ["S2E", "card7_official_document", "4e2564b4bb6ccb9f", "pass_change", "approved.on.sign", "d2", "", "equivalent by definition: x"]])
    rows = X.read_survivors(p)
    assert rows[1]["mark"] == "equivalent by definition: x" and rows[0]["note"] == ""
    v = X.survivor_list(rows)
    assert v == {"card7_official_document": {"949261f490b40c08": {"verdict": "survived", "desc": "S2 pass_change: d1"},
                                             "4e2564b4bb6ccb9f": {"verdict": "survived", "desc": "S2E pass_change: d2"}}}
    with pytest.raises(ValueError):
        X.survivor_list(rows + rows[:1])


def test_the_texts_hold_the_mutants_of_every_added_set():
    t = X.texts_of(["card7_official_document"])["card7_official_document"]
    for h in ("949261f490b40c08", "4e2564b4bb6ccb9f", "c96acf5ee57cda7c"):  # S2, S2E and S1 survivors of card7
        assert h in t and t[h].startswith("name:")
    m = {x["hash"]: x["text"] for x in M.generate_mutants(WF / "card7_official_document.yml") if "hash" in x}
    assert "949261f490b40c08" not in m  # evalkit.mutate alone does not make it


def _merge_case(tmp_path, original, a, b):
    from evalkit.coverage import survivors as S

    walks = tmp_path / "walks"
    walks.mkdir()
    (walks / "manifest.json").write_text(json.dumps([{"workflow": "card1_policy_analysis_simple", "file": "w.json", "set": "standard", "walks": 1, "sha256": "x"}]))
    p = _tsv(tmp_path, [["S2", "card1_policy_analysis_simple", "aaaa", "op", "e", "mutant a", "", ""], ["S2", "card1_policy_analysis_simple", "bbbb", "op", "e", "mutant b", "", ""]])
    v = X.survivor_list(X.read_survivors(p))
    jobs = {j["hash"]: j["id"] for j in S.jobs(walks, True, None, v)}
    shard = {"shard": 0, "of": 1, "walk_set_sha256": "h", "verdicts_sha256": S.verdicts_hash(v), "code_sha256": "c", "all": True, "kinds": None,
             "results": [{"id": jobs[None], **original}, {"id": jobs["aaaa"], **a}, {"id": jobs["bbbb"], **b}]}
    f = tmp_path / "s0.json"
    f.write_text(json.dumps(shard))
    return X.survivors_merge(walks, p, [f], walks_hash="h")


CLEAN = {"requests": 5, "bad": 0, "step_findings": 0, "first": []}


def test_an_error_of_a_mutant_job_is_a_crash_kill_and_the_others_are_merged_as_before(tmp_path):
    res = _merge_case(tmp_path, CLEAN, {"error": "Refused: assignment_invalid(name='x')"}, CLEAN)
    a, b = res["mutants"]["card1_policy_analysis_simple:aaaa"], res["mutants"]["card1_policy_analysis_simple:bbbb"]
    assert a["killed"] and a["killed_by"] == ["standard 0/1"] and a["crash"].startswith("Refused")
    assert not b["killed"] and res["killed"] == 1 and res["crash_kills"] == 1 and res["mutants_total"] == 2 and res["complete"]


def test_a_difference_on_a_walk_set_kills_as_in_the_published_merge(tmp_path):
    res = _merge_case(tmp_path, CLEAN, {**CLEAN, "bad": 2, "first": [["p", 1, "x", "get", "d"]]}, CLEAN)
    assert res["mutants"]["card1_policy_analysis_simple:aaaa"]["killed_by"] == ["standard 0/1"] and res["crash_kills"] == 0


def test_an_error_of_the_original_still_stops_the_merge(tmp_path):
    from evalkit.coverage.survivors import MergeError

    with pytest.raises(MergeError):
        _merge_case(tmp_path, {"error": "boom"}, {"error": "boom"}, CLEAN)


def test_survivors_after_keeps_only_the_mutants_not_killed(tmp_path):
    res = _merge_case(tmp_path, CLEAN, {"error": "x"}, CLEAN)
    rows = X.read_survivors(tmp_path / "survivors.tsv")
    assert [r["hash"] for r in X.survivors_after(rows, res)] == ["bbbb"]


def test_a_listed_mutant_of_a_workflow_with_no_set_is_kept_as_not_run(tmp_path):
    p = tmp_path / "survivors.tsv"
    rows = [["S2", "card1_policy_analysis_simple", "aaaa", "op", "e", "mutant a", "", ""], ["S2", "card1_policy_analysis_simple", "bbbb", "op", "e", "mutant b", "", ""],
            ["P451", "regulation_single", "cccc", "op", "e", "no set for it", "", ""]]
    p.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    res = _merge_case_from(tmp_path, p)
    c = res["mutants"]["regulation_single:cccc"]
    assert c["no_jobs"] and not c["killed"] and c["jobs"] == 0 and res["mutants_without_jobs"] == 1 and res["mutants_total"] == 3
    assert [r["hash"] for r in X.survivors_after(X.read_survivors(p), res)] == ["bbbb", "cccc"]


def _merge_case_from(tmp_path, p):
    from evalkit.coverage import survivors as S

    walks = tmp_path / "walks"
    walks.mkdir(exist_ok=True)
    (walks / "manifest.json").write_text(json.dumps([{"workflow": "card1_policy_analysis_simple", "file": "w.json", "set": "standard", "walks": 1, "sha256": "x"}]))
    v = X.survivor_list(X.read_survivors(p))
    jobs = {j["hash"]: j["id"] for j in S.jobs(walks, True, None, v)}
    shard = {"shard": 0, "of": 1, "walk_set_sha256": "h", "verdicts_sha256": S.verdicts_hash(v), "code_sha256": "c", "all": True, "kinds": None,
             "results": [{"id": jobs[None], **CLEAN}, {"id": jobs["aaaa"], "error": "x"}, {"id": jobs["bbbb"], **CLEAN}]}
    f = tmp_path / "s0.json"
    f.write_text(json.dumps(shard))
    return X.survivors_merge(walks, p, [f], walks_hash="h")
