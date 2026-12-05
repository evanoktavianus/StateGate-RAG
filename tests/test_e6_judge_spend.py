"""The judges of E6 go through the runner's pinned and logged transport and spend from the one shared cap; `check_providers` reads the real folder layout. Scripted transports only: no model call, no network."""

import json
import os
import time

import pytest

from docflow import model_client as mc
from evalkit.e6 import client as C
from evalkit.e6 import guidance as G
from evalkit.e6 import guidance_analysis as A
from evalkit.e6 import spend

REPEALED = "This regulation has been repealed. Do not present as current."
OK = json.dumps({"items": [{"doc": "reg-1", "used": "by_name", "kept": True, "reason": "ok"}]})
CFG = {"cap_usd": 0.01, "attempts": 3, "refusal_attempts": 6,
       "judges": {"glm": {"model": "z-ai/glm-5.3-flash", "provider": "Relace", "max_tokens": 1500, "reasoning_effort": "low", "temperature": 0.0, "estimate_usd_per_call": 0.0012},
                  "muse": {"model": "meta/muse-spark-1.3-contributor", "provider": "Meta", "max_tokens": 6000, "reasoning_effort": "high", "temperature": 0.5, "estimate_usd_per_call": 0.003}}}


def quarters(cap):
    """The cap divided into four equal slices: the runner, the no-state arm and the two judges."""
    return {"runner": cap / 4, "nostate": cap / 4, "judges": {"glm": cap / 4, "muse": cap / 4}}


def rows(n=3):
    """Answer rows as `guidance_inputs build` writes them: one document with guidance, the question."""
    held = {"qid": "q1", "question": {"doc": "reg-1", "kind": "content", "answer": "a", "evidence_passage": None, "by_version": None},
            "items": [{"doc": "reg-1", "version": 1, "state": "repealed", "guidance": REPEALED, "kind": "repealed", "passages": [], "question_doc": True}]}
    return [{**held, "pair": f"p{i}", "condition": "filtering_guidance", "answer": f"Menurut reg-1 berlaku {i}"} for i in range(n)]


class Stub:
    """A service that names the provider that served each call and bills `cost` (None: no cost sent)."""

    def __init__(self, provider="Relace", cost=0.001):
        self.provider, self.cost, self.calls = provider, cost, 0

    def scrub(self, text):
        return text

    def post(self, path, body):
        self.calls += 1
        C.CTX.last_meta = {"attempts": 1, "refused_attempts": 0, "seconds": 0.1, "provider": self.provider}
        return mc.chat_response(OK, cost=self.cost)


def judge_client(tmp_path, stub, pin="Relace", name="glm", estimate=0.001):
    log = C.CallLog(tmp_path / "calls" / f"judge-{name}-{os.getpid()}.jsonl")
    return G.JudgeClient(mc.Settings(model="z-ai/glm-5.3-flash"), stub, log, name, tmp_path, pin, estimate_usd_per_call=estimate)


def ledger(tmp_path):
    p = tmp_path / spend.LEDGER
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_a_judge_call_is_logged_and_its_cost_goes_to_the_ledger_and_the_total(tmp_path):
    c = judge_client(tmp_path, Stub())
    rep = G.judge_resumable(rows(2), c, {"q1": "q"}, tmp_path / "v.jsonl", None)
    assert rep["judged"] == 2
    led = ledger(tmp_path)
    assert [x["judge"] for x in led] == ["glm", "glm"] and [x["cost"] for x in led] == [0.001, 0.001] and {x["key"] for x in led} == {"judge:glm:p0|filtering_guidance", "judge:glm:p1|filtering_guidance"}
    assert spend.total_spent(tmp_path) == pytest.approx(0.002)
    (log,) = list((tmp_path / "calls").glob("judge-glm-*.jsonl"))
    got = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(got) == 2 and {g["provider"] for g in got} == {"Relace"} and {g["outcome"] for g in got} == {"ok"} and got[0]["key"].startswith("judge:glm:")


def test_a_call_without_a_cost_stops_the_judge_with_no_verdict_for_it_and_no_further_row(tmp_path):
    stub = Stub(cost=None)
    with pytest.raises(G.JudgeStop, match="no usable cost"):
        G.judge_resumable(rows(4), judge_client(tmp_path, stub), {"q1": "q"}, tmp_path / "v.jsonl", None)
    assert stub.calls == 1 and ledger(tmp_path) == [] and not (tmp_path / "v.jsonl").read_text()


def test_a_call_served_by_another_provider_stops_the_judge_case_does_not_matter_and_the_paid_call_is_recorded(tmp_path):
    G.judge_resumable(rows(1), judge_client(tmp_path, Stub("relace")), {"q1": "q"}, tmp_path / "ok.jsonl", None)          # same name, other case: served as pinned
    stub = Stub("Other")
    with pytest.raises(G.JudgeStop, match="served by Other, the pinned provider is Relace"):
        G.judge_resumable(rows(4), judge_client(tmp_path, stub), {"q1": "q"}, tmp_path / "v.jsonl", None)
    assert stub.calls == 1 and len(ledger(tmp_path)) == 2 and not (tmp_path / "v.jsonl").read_text()
    with pytest.raises(G.JudgeStop, match="no provider"):
        G.judge_resumable(rows(1), judge_client(tmp_path, Stub(None)), {"q1": "q"}, tmp_path / "w.jsonl", None)


def test_the_judge_client_is_built_from_the_config_with_the_provider_pinned_and_no_other_provider(tmp_path, monkeypatch):
    limits = []
    real = C.httpx.Limits
    monkeypatch.setattr(C.httpx, "Limits", lambda **kw: limits.append(kw) or real(**kw))
    c = G.make_judge_client(CFG, "muse", tmp_path, "k", workers=50)
    t = c.transport
    assert isinstance(t, C.HttpTransport) and t.provider == {"order": ["Meta"], "allow_fallbacks": False} and (t.attempts, t.refusal_attempts) == (3, 6)
    s = c.settings
    assert (s.model, s.max_tokens, s.reasoning_effort, s.temperature) == ("meta/muse-spark-1.3-contributor", 6000, "high", 0.5)
    assert c.estimate_usd_per_call == 0.003
    assert limits == [{"max_connections": 50, "max_keepalive_connections": 50}] and c.pin == "Meta" and c.calllog.path.parent == tmp_path / "calls" and c.calllog.path.name == f"judge-muse-{os.getpid()}.jsonl"
    with pytest.raises(ValueError, match="no judge 'zzz'"):
        G.make_judge_client(CFG, "zzz", tmp_path, "k")
    with pytest.raises(ValueError, match="lacks provider"):
        G.make_judge_client({**CFG, "judges": {"glm": {k: v for k, v in CFG["judges"]["glm"].items() if k != "provider"}}}, "glm", tmp_path, "k")
    with pytest.raises(ValueError, match="lacks estimate_usd_per_call"):
        G.make_judge_client({**CFG, "judges": {"glm": {k: v for k, v in CFG["judges"]["glm"].items() if k != "estimate_usd_per_call"}}}, "glm", tmp_path, "k")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        G.make_judge_client(CFG, "glm", tmp_path / "nokey", None)
    assert not (tmp_path / "nokey").exists()                                       # a refusal writes nothing


def test_the_target_is_the_one_shared_total_and_survives_a_restart_and_the_judge_goes_on(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "k1", "cost": 0.004}) + "\n")
    first = judge_client(tmp_path, Stub(cost=0.003))
    check = G.cap_check_for(tmp_path, 0.01, "glm", 0.01)
    rep = G.judge_resumable(rows(1), first, {"q1": "q"}, tmp_path / "v.jsonl", check)
    assert rep["judged"] == 1 and "spent" not in (spend.target_marker(tmp_path) or {})   # 0.004 + 0.003 = 0.007 < 0.01 (a call in flight may already project past it)
    spend.record_judge_call(tmp_path, "muse", 0.003, "other judge")                 # the other judge: 0.010 in all
    again = Stub()
    rest = G.judge_resumable(rows(3)[1:], judge_client(tmp_path, again), {"q1": "q"}, tmp_path / "v.jsonl", check)   # a new process, the client's own total starts at 0
    assert rest["judged"] == 2 and again.calls == 2 and spend.target_marker(tmp_path)["spent"]["target"] == 0.01      # at the target: a warning, the judge goes on


def test_the_judge_command_judges_under_the_config_target_and_goes_on_past_it(tmp_path, monkeypatch):
    cfg, answers = tmp_path / "cfg.json", tmp_path / "answers.jsonl"
    seeded = {n: {**s, "seed": 20261121} for n, s in CFG["judges"].items()}
    cfg.write_text(json.dumps({**CFG, "judges": seeded, "judge_rules_sha256": G.RULES_SHA256, "cap_slices": quarters(CFG["cap_usd"])}))
    (tmp_path / "p.jsonl").write_text("")
    answers.write_text("\n".join(json.dumps(r) for r in rows(3)) + "\n")
    monkeypatch.setattr(G, "QUESTIONS", tmp_path / "q.json")
    (tmp_path / "q.json").write_text(json.dumps([{"id": "q1", "text": "q"}]))
    args = {"--answers": str(answers), "--passages": str(tmp_path / "p.jsonl"), "--out": str(tmp_path / "v.jsonl"), "--config": str(cfg), "--judge": "glm", "--run-dir": str(tmp_path / "run")}
    assert G.judge_command(args, scripted=True) == 0 and len(G.load_verdicts(tmp_path / "v.jsonl")) == 3
    assert [x["cost"] for x in ledger(tmp_path / "run")] == [0.0, 0.0, 0.0]
    (tmp_path / "results.jsonl").write_text("")
    over = {**args, "--out": str(tmp_path / "w.jsonl"), "--run-dir": str(tmp_path / "run2")}
    (tmp_path / "run2").mkdir()
    (tmp_path / "run2" / "results.jsonl").write_text(json.dumps({"key": "k", "cost": 0.02}) + "\n")      # the runner alone has spent more than cap_usd
    assert G.judge_command(over, scripted=True) == 0 and len(G.load_verdicts(tmp_path / "w.jsonl")) == 3        # past the target: judged all the same, exit 0
    assert spend.target_marker(tmp_path / "run2")["spent"]["spent"] >= 0.02 and "spent" not in (spend.target_marker(tmp_path / "run") or {})
    assert G.judge_command({k: v for k, v in args.items() if k != "--config"}, scripted=True) == 2


def folder(tmp_path, judge_provider="Meta", run_providers=("Relace",)):
    """A run folder as the tools write it: results files, calls/calls-PID, calls/nostate-PID and calls/judge-NAME-PID, the judge ledger."""
    calls = tmp_path / "calls"
    calls.mkdir(parents=True)
    row = lambda key, provider, model="m", outcome="ok": {"t": 1.0, "key": key, "step": 1, "model": model, "provider": provider if outcome == "ok" else None, "outcome": outcome, "cost": 0.001}
    put = lambda name, rs: (calls / name).write_text("".join(json.dumps(r) + "\n" for r in rs))
    put("calls-11.jsonl", [row("k1", run_providers[0]), row("k2", "relace"), row("k2", None, outcome="failed")])
    put("nostate-12.jsonl", [row("k3", "Relace")])
    put("judge-muse-13.jsonl", [row("judge:muse:p0|filtering", judge_provider, "meta/muse"), row("judge:muse:p1|filtering", judge_provider.lower(), "meta/muse")])
    put("judge-glm-14.jsonl", [row("judge:glm:p0|filtering", "Relace", "z-ai/glm")])
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "k1"}) + "\n")
    (tmp_path / "nostate_results.jsonl").write_text(json.dumps({"key": "k3"}) + "\n")
    (tmp_path / spend.LEDGER).write_text(json.dumps({"judge": "glm", "cost": 0.001}) + "\n")
    run = lambda key, cond, **kw: {"key": key, "condition": cond, "model": "m", "providers": list(run_providers), "stop_reason": "answered", **kw}
    return [run("k1", "filtering"), run("k2", "filtering_guidance")], [run("k3", "filtering_nostate")]


def test_check_providers_reads_the_runner_nostate_and_judge_logs_of_a_real_folder_and_ignores_case(tmp_path):
    runs, nostate = folder(tmp_path)
    for where in (tmp_path, tmp_path / "calls"):                                   # `--calls <out>` and `--calls <out>/calls` give the same rows
        out = A.check_providers(runs, nostate, A.call_rows(where))
        assert out["filtering / m"] == {"Relace": 1} and out["filtering_guidance / m"] == {"Relace": 1} and out["filtering_nostate / m"] == {"Relace": 1}
        assert out["judge muse / meta/muse"] == {"Meta": 2} and out["judge glm / z-ai/glm"] == {"Relace": 1} and out["failed_calls"] == 1


ALLOWED = {"m": ["Relace"], "meta/muse": ["Meta"], "z-ai/glm": ["Relace"]}


def test_check_providers_fails_on_a_judge_a_model_error_run_or_a_call_served_by_a_provider_outside_the_list(tmp_path):
    runs, nostate = folder(tmp_path / "a", judge_provider="Meta")
    extra = tmp_path / "a" / "calls" / "judge-muse-15.jsonl"
    extra.write_text(json.dumps({"key": "judge:muse:p2|filtering", "model": "meta/muse", "provider": "Together", "outcome": "ok"}) + "\n")
    with pytest.raises(ValueError, match="judge muse / meta/muse: served by"):
        A.check_providers(runs, nostate, A.call_rows(tmp_path / "a"), ALLOWED)
    runs, nostate = folder(tmp_path / "b")
    runs[1] = {**runs[1], "stop_reason": "model_error", "providers": ["Other"]}      # a model_error run whose record says another provider served it
    with pytest.raises(ValueError, match="filtering_guidance / m: served by"):
        A.check_providers(runs, nostate, A.call_rows(tmp_path / "b" / "calls"), ALLOWED)
    runs, nostate = folder(tmp_path / "c", run_providers=("Other",))                  # the first runner call and the records name Other, the second call names relace
    with pytest.raises(ValueError, match="served by"):
        A.check_providers(runs, nostate, A.call_rows(tmp_path / "c"), ALLOWED)


class Slow(Stub):
    """Every call takes a moment, so all workers are in flight at once; it bills `cost` per call."""

    def post(self, path, body):
        time.sleep(0.01)
        return super().post(path, body)


def test_the_target_does_not_stop_the_judges(tmp_path):
    cap, cost = 1.0, 0.05
    stub = Slow(cost=cost)
    c = judge_client(tmp_path, stub, estimate=cost)
    rep = G.judge_resumable(rows(120), c, {"q1": "q"}, tmp_path / "v.jsonl", G.cap_check_for(tmp_path, cap, "glm", 0.01), workers=50)
    assert rep["judged"] == stub.calls == 120 and spend.total_spent(tmp_path) > cap + 1e-9 and spend.target_marker(tmp_path)["spent"]["spent"] >= cap


def test_with_one_worker_the_judge_marks_the_call_that_reaches_the_target_and_goes_on(tmp_path):
    cap, cost = 1.0, 0.05
    stub = Slow(cost=cost)
    c = judge_client(tmp_path, stub, estimate=cost)
    rep = G.judge_resumable(rows(30), c, {"q1": "q"}, tmp_path / "v.jsonl", G.cap_check_for(tmp_path, cap, "glm", cap), workers=1)
    m = spend.target_marker(tmp_path)
    assert rep["judged"] == stub.calls == 30 and m["projected"]["spent"] < cap <= m["spent"]["spent"] < cap + 2 * cost      # projected before the spend gets there, spent at the first check after


def test_a_judge_stops_when_the_spend_cannot_be_counted(tmp_path):
    (tmp_path / "results.jsonl").write_text(json.dumps({"key": "k"}) + "\n")                  # a record without a cost
    c = judge_client(tmp_path, Stub(cost=0.01))
    with pytest.raises(G.JudgeStop, match="cannot be counted"):
        G.judge_resumable(rows(3), c, {"q1": "q"}, tmp_path / "v.jsonl", G.cap_check_for(tmp_path, 1.0, "glm", 1.0))


def test_the_reservation_is_released_when_a_call_returns_or_fails(tmp_path):
    asked = []
    c = judge_client(tmp_path, Stub(cost=0.001), estimate=0.5)
    check = lambda extra: asked.append(round(extra, 6)) or None
    G.judge_resumable(rows(3), c, {"q1": "q"}, tmp_path / "v.jsonl", check)
    assert asked == [0.5, 0.5, 0.5]                                                       # one worker: nothing is still held when the next row asks

    class Down(Stub):
        def post(self, path, body):
            raise OSError("down")

    asked.clear()
    G.judge_resumable(rows(3), judge_client(tmp_path, Down(), estimate=0.5), {"q1": "q"}, tmp_path / "w.jsonl", check)
    assert asked == [0.5, 0.5, 0.5]


def test_a_cap_check_needs_the_estimate_of_the_client(tmp_path):
    with pytest.raises(ValueError, match="estimate_usd_per_call"):
        judge_client(tmp_path, Stub(), estimate=0)


class AlwaysFails:
    """An HTTP service that answers every request with a 503."""

    def __init__(self):
        self.calls = 0

    def post(self, *a, **k):
        self.calls += 1
        return type("R", (), {"status_code": 503, "text": "unavailable"})()


def test_the_transport_gives_up_after_the_configured_attempts_for_a_service_that_always_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    c = G.make_judge_client(CFG, "glm", tmp_path, "k")
    http = AlwaysFails()
    c.transport.http = http
    with pytest.raises(mc.ModelClientError, match="did not answer after 3 attempts"):
        c.chat([{"role": "user", "content": "x"}])
    assert http.calls == CFG["attempts"] == 3
    rep = G.judge_resumable(rows(2), c, {"q1": "q"}, tmp_path / "v.jsonl")
    assert http.calls == 3 + 2 * 3 and rep["call_failed"] == 2                              # three tries per row, then the row is an error verdict


def test_a_cut_last_line_of_a_call_log_is_skipped_and_counted_but_a_bad_middle_line_raises(tmp_path, capsys):
    calls = tmp_path / "calls"
    calls.mkdir()
    good = json.dumps({"key": "k", "model": "m", "provider": "P", "outcome": "ok"})
    (calls / "calls-1.jsonl").write_text(good + "\n" + good + "\n" + '{"key": "k", "mod')
    (calls / "judge-glm-2.jsonl").write_text(good + "\n")
    rows_, cut = A.call_rows_counted(tmp_path)
    assert len(rows_) == 3 and cut == 1
    assert len(A.call_rows(tmp_path)) == 3 and "1 cut last line" in capsys.readouterr().out
    (calls / "calls-3.jsonl").write_text(good + "\nnot json\n" + good + "\n")
    with pytest.raises(json.JSONDecodeError):
        A.call_rows(tmp_path)
