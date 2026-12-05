"""Tool controller (read only): what an agent acting for one person may call.

The same channels as the access control, already bound to the person, so a tool call cannot name another person. The tools
cover every read route of the document service:

    list_documents   list                                          -> DocumentService.list_documents
    get_document     open the version the person opens, or name a version (refused unless it is that one)
                                                                   -> DocumentService.get_document
    search           kind keyword, semantic or hybrid (required)   -> DocumentService.search, .similar, .hybrid

Results are plain JSON values with a fixed set of fields. A document the person may not open comes back as
`{"error": "not_found"}`, the same for one that is hidden and one that does not exist.

A search by meaning (semantic, hybrid) needs the vector of the query: `embed(text) -> vector`, made with the embedding model and
client the corpus was embedded with (`query_embedder(client)`). It is given to `tools`, or held by the service as `service.embed`.
"""

from __future__ import annotations

from ..access_control import enforcement
from ..access_control.enforcement import NotFound

NOT_FOUND = {"error": "not_found"}
UNKNOWN_TOOL = {"error": "unknown_tool"}
BAD_REQUEST = {"error": "bad_request"}

SEARCH_KINDS = ("keyword", "semantic", "hybrid")  # the kind is always named: no kind is preferred

SCHEMAS = [
    {"type": "function", "function": {
        "name": "list_documents",
        "description": "List the documents you may open, each with its state and how to treat it. Optionally only one workspace.",
        "parameters": {"type": "object", "properties": {"workspace": {"type": "string"}}, "required": [], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_document",
        "description": "Open one document by id and read its passages. Optionally name a version.",
        "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}, "version": {"type": "integer"}},
                       "required": ["doc_id"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the passages of the documents you may read. Name the kind: keyword finds passages by their words; "
                       "semantic finds passages by their meaning; hybrid finds passages by their words and their meaning together.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "kind": {"type": "string", "enum": list(SEARCH_KINDS)},
                                                        "limit": {"type": "integer", "minimum": 1, "maximum": enforcement.MAX_SEARCH_LIMIT}},
                       "required": ["query", "kind"], "additionalProperties": False}}},
]

# argument -> (type, required), per tool: anything else is refused
_ARGS = {
    "list_documents": {"workspace": (str, False)},
    "get_document": {"doc_id": (str, True), "version": (int, False)},
    "search": {"query": (str, True), "kind": (str, True), "limit": (int, False)},
}
_NULLABLE = ("workspace", "version")  # an optional argument the model may send as null: the same as leaving it out


class NoQueryEmbedder(RuntimeError):
    """A search by meaning was asked of tools that were given no query embedder (a setup error, not a refusal)."""


def query_embedder(client):
    """The query embedder of a deployment: the query's vector from `client` (a `model_client.ModelClient`), with the embedding model
    of its settings, the one the corpus was embedded with. The client caches the vectors it has made."""
    return lambda text: client.vectors([text])[0]


def _passage(p) -> dict:
    return {"seq": p.seq, "pages": list(p.pages), "text": p.content[:enforcement.MAX_PASSAGE_CHARS]}


def tools(service, user: str, embed=None) -> dict:
    """The tools bound to `user`. `embed` (text -> vector) is the query embedder; without it, the service's `embed`, if it has one."""
    if embed is None:
        embed = getattr(service, "embed", None)

    def list_documents(workspace=None):
        docs = service.list_documents(user, workspace)
        return {"documents": [{"id": d.id, "version": d.version, "state": d.state, "workflow": d.workflow, "guidance": d.guidance}
                              for d in docs[:enforcement.MAX_LIST]],
                "truncated": len(docs) > enforcement.MAX_LIST}

    def get_document(doc_id, version=None):
        try:
            doc = service.get_document(user, doc_id, version)
        except NotFound:
            return dict(NOT_FOUND)
        passages = doc["passages"]
        return {"id": doc["id"], "version": doc["version"], "state": doc["state"], "guidance": doc["guidance"],
                "passages": [_passage(p) for p in passages[:enforcement.MAX_GET_PASSAGES]],
                "truncated": len(passages) > enforcement.MAX_GET_PASSAGES or any(len(p.content) > enforcement.MAX_PASSAGE_CHARS for p in passages[:enforcement.MAX_GET_PASSAGES])}

    def search(query, limit=5, kind=None):
        if kind not in SEARCH_KINDS or (kind != "keyword" and not query.strip()):
            return dict(BAD_REQUEST)  # no kind, a kind there is not, or nothing to embed
        if kind == "keyword":
            hits = service.search(user, query, limit)
        else:
            if embed is None:
                raise NoQueryEmbedder("a search by meaning needs a query embedder: give `tools` an `embed`, or the service one")
            vector = embed(query)
            if kind == "semantic":
                hits = service.similar(user, vector, limit)
            else:
                hits = service.hybrid(user, query, vector, limit)
        return {"hits": [{"id": h.doc, "version": h.version, "state": h.state, "guidance": h.guidance, "score": h.score,
                          "passage": _passage(h.passage)} for h in hits]}

    return {"list_documents": list_documents, "get_document": get_document, "search": search}


def search_kind(arguments) -> str | None:
    """The kind a `search` call with these arguments names; None when it names none (a refused call) or the arguments are not a dict."""
    return arguments.get("kind") if isinstance(arguments, dict) else None


def call(bound: dict, name: str, arguments: dict | None = None) -> dict:
    """Runs the tool the model named with the arguments it gave. Another name, an unknown argument, a missing or wrong-typed one, or a search
    kind there is not is refused."""
    spec = _ARGS.get(name) if isinstance(name, str) else None
    if spec is None or name not in bound:
        return dict(UNKNOWN_TOOL)
    arguments = {} if arguments is None else arguments
    if not isinstance(arguments, dict) or set(arguments) - set(spec):
        return dict(BAD_REQUEST)
    for arg, (kind, required) in spec.items():
        if arg not in arguments:
            if required:
                return dict(BAD_REQUEST)
            continue
        value = arguments[arg]
        if arg in _NULLABLE and value is None:
            continue
        if not isinstance(value, kind) or isinstance(value, bool):
            return dict(BAD_REQUEST)
    if name == "search" and arguments["kind"] not in SEARCH_KINDS:
        return dict(BAD_REQUEST)
    return bound[name](**arguments)
