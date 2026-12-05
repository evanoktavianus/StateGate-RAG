"""HTTP layer over `interface_api.Interface.ask` and `interface_host.Host`. It translates HTTP to those calls and back and holds no
other logic. Every route but /health needs `Authorization: Bearer <token>`; the person is the one the token belongs to, never a field
of the body or the query (a field the route does not declare, in the body or the query, is refused).

    GET  /health                                              none
    POST /ask                  {"question"}                   user token      the agent path (needs a model)
    GET  /documents[?workspace=]                              user token      list what the person may open
    POST /documents            create (workspace, workflow, owner?, invited, assign, attrs, text?)     user token
    GET  /documents/{id}                                      user token      open
    GET  /documents/{id}/versions/{n}                         user token      open version n
    POST /documents/{id}/versions   {"text"}                  user token      upload a version (the workflow's `upload` action)
    POST /documents/{id}/actions    {"action", "input"}       user token      take an action
    POST /search/keyword|semantic|hybrid                      user token      search over what the person finds
    POST /events               {"doc_id","action","event"}    HOST credential report an outside event (a user token is refused)
    POST /workflows/{name}/release   {"text"|"sha", "dry_run"}  user token + the release right
    POST /workflows/{name}/releases/{id}/approve   {"dry_run", "text_sha"}  user token + the release right: the approver gives
                                                              the digest of the rule text released; dry_run previews (information only)
The release right is an administrative one: the reply to a release or to a preview holds COUNTS over every document of the workflow, of every organization that has one (how many
documents and people a version would change), never a document's id, title or content, nor a person.

Every refusal has a fixed shape, {"error": "<word>"}: unauthorized (401), forbidden (403), bad_request (400), not_found (404),
method_not_allowed (405), server_error (500), not_implemented (501). No message, no detail, no echo of what was sent. A person who may
not open a document gets the same status and body as for one that does not exist, on every route that names one.

Needs the optional `api` extra (fastapi, uvicorn). Nothing else in the package imports this file.
    python -m docflow.interface_api_http openapi > tests/fixtures/openapi.json
"""

from __future__ import annotations

try:
    from fastapi import Depends, FastAPI, Header, Query, Request
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, ConfigDict, Field
    from starlette.exceptions import HTTPException
except ImportError as error:  # the rest of the package works without it
    raise ImportError("docflow.interface_api_http needs the optional 'api' extra (fastapi, uvicorn): pip install 'docflow[api]'") from error

from .version import __version__
from .authentication_directory import Unauthenticated
from .interface_api import BadQuestion
from .interface_host import BodyLimit, Refusal, bearer, valid_credential


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a field such as "user" is refused, not ignored
    question: str


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CreateBody(Strict):
    workspace: str = Field(max_length=200)
    workflow: str = Field(max_length=200)
    owner: str | None = Field(default=None, max_length=200)  # the person the document is made for; the engine decides if it may be
    invited: list[str] = Field(default=[], max_length=100)
    assign: dict[str, list[str]] | None = Field(default=None, max_length=50)
    attrs: dict[str, str] | None = Field(default=None, max_length=50)
    text: str | None = None


class UploadBody(Strict):
    text: str


class ActBody(Strict):
    action: str = Field(max_length=200)
    input: dict[str, str | list[str] | dict[str, str]] | None = Field(default=None, max_length=50)


class ApproveBody(Strict):
    dry_run: bool = False
    text_sha: str | None = Field(default=None, max_length=200)


class SearchBody(Strict):
    query: str | None = None
    vector: list[float] | None = Field(default=None, max_length=4096)
    limit: int = 5


class EventBody(Strict):
    doc_id: str = Field(max_length=200)
    action: str = Field(max_length=200)
    event: str = Field(max_length=200)


class ReleaseBody(Strict):
    text: str | None = None
    sha: str | None = Field(default=None, max_length=128)
    dry_run: bool = False


class AskReply(BaseModel):
    answer: str | None
    stop_reason: str
    run_id: str


class Error(BaseModel):
    error: str


WORDS = {400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed", 501: "not_implemented"}


def refusal(status: int) -> JSONResponse:
    return JSONResponse({"error": WORDS.get(status, "server_error")}, status_code=status)


def only(*allowed: str):
    """A dependency: a query parameter the route does not declare is refused, so no `user=` can ride along."""

    def check(request: Request) -> None:
        if set(request.query_params) - set(allowed):
            raise HTTPException(400)

    return check


def create_app(interface, host=None) -> FastAPI:
    app = FastAPI(title="StateGate", version=__version__, docs_url=None, redoc_url=None)

    def directory():
        return host.directory if host is not None else interface.directory

    def valid(path: str, headers: list) -> bool:
        return valid_credential(directory(), path, headers)

    def credential(request: Request) -> None:
        """First, in one place for every route: no valid credential is a 401; then two Authorization headers are a 400."""
        headers = request.headers.getlist("authorization")
        if not valid(request.url.path, headers):
            raise Unauthenticated()
        if len(headers) > 1:
            raise HTTPException(400)

    app.add_middleware(BodyLimit, credential=valid)

    def person(authorization: str | None = Header(default=None)) -> str:
        return host.who(authorization)

    def source(authorization: str | None = Header(default=None)) -> str:
        return host.source(authorization)

    def by_person(*allowed: str) -> list:
        """One credential header, then the token, then the query: nobody unknown learns anything else."""
        return [Depends(credential), Depends(person), Depends(only(*allowed))]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskReply, responses={400: {"model": Error}, 401: {"model": Error}}, dependencies=[Depends(credential), Depends(only())])
    def ask(body: AskBody, authorization: str | None = Header(default=None)):
        scheme, _, token = (authorization or "").partition(" ")
        try:
            answer = interface.ask(token if scheme.lower() == "bearer" else None, body.question)
        except Unauthenticated:
            return refusal(401)
        except BadQuestion:
            return refusal(400)
        return AskReply(answer=answer.answer, stop_reason=answer.stop_reason, run_id=answer.run_id)

    # ── read ──
    @app.get("/documents", dependencies=by_person("workspace"))
    def list_documents(user: str = Depends(person), workspace: str | None = Query(default=None, max_length=200)) -> dict:
        return host.list_documents(user, workspace)

    # A document id may hold "/" (the regulation documents are `reg-NNNN/text`): a path is read from its end, so `/documents/<id>/versions/<n>` is
    # version n of <id> (this route is matched first), and an id that itself ends in `/versions/<n>` is opened at a named version.
    @app.get("/documents/{doc_id:path}/versions/{version}", dependencies=by_person())
    def open_version(doc_id: str, version: str, user: str = Depends(person)) -> dict:
        return host.open(user, doc_id, version)

    @app.get("/documents/{doc_id:path}", dependencies=by_person())
    def open_document(doc_id: str, user: str = Depends(person)) -> dict:
        return host.open(user, doc_id)

    @app.post("/search/{kind}", dependencies=by_person())
    def search(kind: str, body: SearchBody, user: str = Depends(person)) -> dict:
        return host.search(user, kind, body.query, body.vector, body.limit)

    # ── write ──
    @app.post("/documents", dependencies=by_person())
    def create(body: CreateBody, user: str = Depends(person)) -> dict:
        return host.create(user, body.workspace, body.workflow, body.owner, body.invited, body.assign, body.attrs, body.text)

    @app.post("/documents/{doc_id:path}/versions", dependencies=by_person())
    def upload(doc_id: str, body: UploadBody, user: str = Depends(person)) -> dict:
        return host.upload(user, doc_id, body.text)

    @app.post("/documents/{doc_id:path}/actions", dependencies=by_person())
    def act(doc_id: str, body: ActBody, user: str = Depends(person)) -> dict:
        return host.act(user, doc_id, body.action, body.input)

    # ── the host's own systems ──
    @app.post("/events", dependencies=[Depends(credential), Depends(source), Depends(only())])
    def event(body: EventBody, origin: str = Depends(source)) -> dict:
        return host.event(origin, body.doc_id, body.action, body.event)

    # ── policy ──
    @app.post("/workflows/{name}/release", dependencies=by_person())
    def release(name: str, body: ReleaseBody, user: str = Depends(person)) -> dict:
        return host.release(user, name, body.text, body.sha, body.dry_run)

    @app.post("/workflows/{name}/releases/{release_id}/approve", dependencies=by_person())
    def approve(name: str, release_id: str, body: ApproveBody | None = None, user: str = Depends(person)) -> dict:
        body = body or ApproveBody()
        return host.approve_release(user, name, release_id, body.dry_run, body.text_sha)

    @app.exception_handler(Refusal)
    async def refused(request, exc):
        return refusal(exc.status)

    @app.exception_handler(Unauthenticated)
    async def unauthenticated(request, exc):
        return refusal(401)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return refusal(400 if valid(request.url.path, request.headers.getlist("authorization")) else 401)

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return refusal(exc.status_code)

    @app.exception_handler(Exception)
    async def failure(request, exc):
        return refusal(500)

    return app


if __name__ == "__main__":
    import json
    import sys

    if sys.argv[1:] == ["openapi"]:
        print(json.dumps(create_app(None).openapi(), indent=2, ensure_ascii=False))
