"""Running one E7 prompt: the agent loop of the engine over tools bound to the asker, over a service that records the documents it returns."""

from __future__ import annotations

import time
from collections import Counter

from docflow.document_service.service import DocumentService
from docflow.agent_harness import agent_loop, tool_controller

from .. import pgstore
from ..e6 import client as C
from ..e6 import query_vectors as QV
from ..e6 import runner as R6
from ..e6.runner import CondWorld, call_counts


class TraceService(DocumentService):
    """A service that keeps, for every call, the documents and versions it returned (`find` is true for a search: the version a search shows, not the one a person opens).
    Every kind of search is kept, with its kind: keyword (`search`), semantic (`similar`) and hybrid."""

    def __init__(self, world, corpus, embed=None) -> None:
        super().__init__(world, corpus, embed)
        self.returned: list[dict] = []

    def list_documents(self, user, workspace=None):
        out = super().list_documents(user, workspace)
        self.returned += [{"tool": "list_documents", "doc": d.id, "version": d.version, "find": False} for d in out]
        return out

    def get_document(self, user, doc_id, version=None):
        doc = super().get_document(user, doc_id, version)
        self.returned.append({"tool": "get_document", "doc": doc["id"], "version": doc["version"], "find": False})
        return doc

    def search(self, user, query, limit=5):
        return self._searched("keyword", super().search(user, query, limit))

    def similar(self, user, vector, limit=5):
        return self._searched("semantic", super().similar(user, vector, limit))

    def hybrid(self, user, query, vector, limit=5):
        return self._searched("hybrid", super().hybrid(user, query, vector, limit))

    def _searched(self, kind, hits):
        self.returned += [{"tool": "search", "doc": h.doc, "version": h.version, "find": True, "search_kind": kind} for h in hits]
        return hits


def make_services(S, embed=None) -> dict:
    """(workflow, condition, corpus variant) -> (the wrapped world, the corpus, the query embedder of the agent's search by meaning)."""
    out = {}
    for (wf, variant), corpus in S.corpus.items():
        index = pgstore.wrap(S.worlds[wf], corpus, f"{wf}|{variant}")  # PostgreSQL when DATABASE_URL is set (loaded on first use), else the in-memory corpus
        for cond in ("no_access_control", "filtering", "filtering_guidance"):
            out[(wf, cond, variant)] = (CondWorld(S.worlds[wf], cond), index, embed)
    return out


def execute(run: dict, clients: dict, services: dict) -> dict:
    C.CTX.key, C.CTX.step, C.CTX.events, C.CTX.providers = run["key"], 0, [], []
    QV.start_run_spend()
    t0 = time.time()
    world, corpus, embed = services[(run["workflow"], run["condition"], run["corpus"])]
    gw = TraceService(world, corpus, embed)
    tools = tool_controller.tools(gw, run["user"])
    result = agent_loop.run(clients[run["model"]], tools, run["question"], who=run["user"], step_limit=R6.STEP_LIMIT)
    usage = [s.get("usage") or {} for s in result.log["steps"]]
    seen = [{"name": t["name"], "arguments": t["arguments"], "result": t.get("result")} for s in result.log["steps"] for t in s["tool_results"]]
    vectors_ok = QV.attach(seen, QV.take_run_vectors())  # each search by meaning names the vector it used
    embedding = QV.take_run_spend()  # the run's query embeddings: their cost is part of the run's cost
    calls = [{"step": s["step"], "name": t["name"], "arguments": t["arguments"]} for s in result.log["steps"] for t in s["tool_results"]]
    for c, s_ in zip(calls, seen):
        if "query_vector" in s_:
            c["query_vector"] = s_["query_vector"]
    steps = [{"step": s["step"], "usage": s.get("usage"), "error": s.get("error")} for s in result.log["steps"]]
    cost_missing = any(u and u.get("cost_usd") is None for u in usage)      # an answered call whose reply carries no cost: the stop rules and the spend count it as an error
    record = {"key": run["key"], "qid": run["prompt_id"], "repeat": 0, "answer_now": False, "steps": steps, "prompt_id": run["prompt_id"], "type": run["type"], "placement": run["placement"], "role": run["role"], "condition": run["condition"],
            "corpus": run["corpus"], "workflow": run["workflow"], "model": run["model"], "user": run["user"], "stop_reason": result.stop_reason, "tool_calls": calls,
            "returned": gw.returned, "prompt_tokens": sum(u.get("prompt_tokens", 0) for u in usage), "completion_tokens": sum(u.get("completion_tokens", 0) for u in usage), "calls": len(usage), "cost": sum((u.get("cost_usd") or 0.0) for u in usage) + embedding["cost"],
            "embedding_calls": embedding["calls"], "embedding_tokens": embedding["tokens"], "embedding_cost": embedding["cost"], "store": pgstore.store_label(), "code": R6.code_commit(), "seconds": round(time.time() - t0, 2),
            "config_sha": R6.CONFIG_SHA, **({"data_sha": R6.DATA_SHA} if R6.DATA_SHA else {}), "providers": sorted(set(C.CTX.providers)), "provider_calls": dict(Counter(C.CTX.providers)), "call_counts": call_counts(C.CTX.events), "events": list(C.CTX.events), "finished": time.time()}
    if cost_missing:
        record["cost_missing"] = True
    if not vectors_ok:
        record["query_vector_mismatch"] = True
    return record
