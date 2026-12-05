"""The host layer: every channel into the system for a person, each with the person taken from a token and nothing else.

The HTTP file only translates HTTP to these calls. Here is what each does, and what a refusal looks like.

    read     list, open, open a version, search by words, by meaning, by both      -> DocumentService (enforcement decides)
    write    create a document, upload a version, take an action                   -> World (the engine decides)
    host     report an outside event (a host credential, not a person's token)    -> World
    policy   release a workflow version (dry run or real), approve a release       -> World, if the person is on the host's list of releasers

The person is the one the token belongs to (`AuthenticationDirectory.authenticate`) and no argument of any call names one. A call
that names people (`assign`, `invited`, `owner`) names them as data, as a person who makes a document says who it is for; the engine
decides whether that is allowed. Every refusal is one of the `Refusal` words below, with no reason and no echo of what was sent.
A person who may not open a document is refused exactly as for a document that does not exist, on every channel that names one:
reading, uploading, acting. A refused request takes no lock that readers wait for: what the engine would decide is asked of a copy
with a lock of its own, and a request for a document that does not exist does the work of a decision on another document (`_decoy`),
the first document of the world, not a document like the one asked for.
Refusals are identical in content, not in time. The work of the two cases is of the same kind, not of the same size, and a difference remains
that was measured (`evalkit.refusal_timing`; the paper reports the sizes, the cases and the gaps with their intervals): a request to
approve a document under approval takes longer when the document exists, and a refusal for a document with a long history takes longer than one
for an identifier that is not a document, because the decoy is the short first document.

The host's rule for creation, whatever the workflow says: the creator belongs to the workspace (by name, by group or by its
organization); where the workflow has no `create` rule the creator is the only author; the owner and every invited person (the
`invited` of the request and any slot named `invited`) are known people of the workspace's organization; every person named in a slot
that the workflow opens to anyone is a known person. The workflow's own rule then decides the rest.
"""

from __future__ import annotations

import copy
import math
import re
import secrets
import threading
from dataclasses import dataclass

from .access_control.enforcement import MAX_SEARCH_LIMIT, NotFound
from .authentication_directory import AuthenticationDirectory, Unauthenticated  # noqa: F401  (raised by every call)
from .document_service import ingest
from .stores.search_index import DIMS
from .stores.state_history import UPLOAD
from .support.model import Refused

from .stores.workflow_releases import ReleaseRefused


MAX_BODY_BYTES = 256 * 1024  # a request body is refused above this, before it is read as JSON
MAX_TEXT_CHARS = 200_000  # one uploaded version
MAX_QUERY_CHARS = 4000
VERSION = re.compile(r"-?(0|[1-9][0-9]{0,63})")  # a whole number written the one way: no sign but -, no leading zero


class Refusal(Exception):
    """A request the host refuses. `status` and the fixed word that goes with it are all the caller learns."""

    status = 400


class BadRequest(Refusal):
    status = 400


class NotFoundHere(Refusal):
    """No such document for this person; the same for one that is hidden and one that does not exist."""

    status = 404


class Forbidden(Refusal):
    """The person has no standing to do this (and, where a document is named, may open it: otherwise it is `NotFoundHere`)."""

    status = 403


class NotImplementedHere(Refusal):
    """The route exists; the engine does not offer the operation behind it."""

    status = 501


class BodyTooLarge(Refusal):
    status = 400


def bearer(authorization) -> str | None:
    """The token in an `Authorization: Bearer <token>` header; None for anything else."""
    scheme, _, token = (authorization or "").partition(" ")
    return token if scheme.lower() == "bearer" else None


class BodyLimit:
    """ASGI middleware: a body above `limit` bytes is refused (400, fixed shape) before the application reads it, whether the
    size is announced in Content-Length or only shows as the body streams in. A request whose credential is not valid is refused
    with the 401 every route gives, first (`credential(path, authorization_headers)` says whether it is)."""

    def __init__(self, app, limit: int = MAX_BODY_BYTES, credential=None) -> None:
        self.app, self.limit, self.credential = app, limit, credential

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = scope["headers"]
        announced = dict(headers).get(b"content-length", b"0")
        if not announced.isdigit() or int(announced) > self.limit:
            return await self._refuse(send, headers, scope["path"])
        seen = 0
        started = False

        async def counted():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > self.limit:
                    raise BodyTooLarge()
            return message

        async def watched(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counted, watched)
        except BodyTooLarge:
            if not started:
                await self._refuse(send, headers, scope["path"])

    async def _refuse(self, send, headers, path) -> None:
        valid = self.credential is None or self.credential(path, [v.decode("latin-1") for k, v in headers if k == b"authorization"])
        status, body = (400, b'{"error":"bad_request"}') if valid else (401, b'{"error":"unauthorized"}')
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def valid_credential(directory, path: str, headers: list) -> bool:
    """Whether a request has a valid credential among its Authorization headers (a host credential for /events, a person's token
    elsewhere). Where there are two headers, one valid is enough to get past this: the route then refuses the pair with a 400."""
    check = directory.authenticate_host if path == "/events" else directory.authenticate
    for header in headers:
        try:
            check(bearer(header))
            return True
        except Unauthenticated:
            continue
    return False


def _passage(p) -> dict:
    return {"seq": p.seq, "pages": list(p.pages), "text": p.content}


def _hit(h) -> dict:
    return {"id": h.doc, "version": h.version, "state": h.state, "guidance": h.guidance, "score": h.score, "passage": _passage(h.passage)}


@dataclass
class Host:
    """What a deployment holds: the directory, the service for reads, and the world and corpus the writes go to.

    `releasers` is the host's own list of the people who may release or approve a workflow version, by name (the engine checks that a
    version can be released and that a second, different person approved it, not who may); empty by default: nobody. The workflow
    registry is shared by every organization, so the list is the host's, not an organization's. `embed(text)` gives the vector of a
    passage when the corpus holds vectors; `new_id()` makes a document's id (a document is never named by the person who creates it, so
    that "the id is taken" tells nobody that a document exists).

    Releasing and approving a workflow version is an administrative right: the people on `releasers` may see, in the reply to a release or
    to a preview, how many documents and people a version would change, over every document of the workflow, of every organization that has one (counts only: never a document's id,
    title or content, nor a person), because an approver cannot judge a widening without them. The per-document rows stay in the release log."""

    directory: AuthenticationDirectory
    service: object  # DocumentService
    releasers: frozenset = frozenset()
    embed: object = None
    new_id: object = None

    def __post_init__(self) -> None:
        if getattr(self.corpus, "_embeddings", None) is not None and self.embed is None:
            raise ValueError("the corpus holds vectors: give the host an `embed` function so uploaded versions get theirs")
        self._uploads = threading.Lock()
        if self.releasers:  # the engine checks the same list at the release and again at the approval
            who = [{"user": f"{u}@example.test"} for u in sorted(self.releasers)]
            self.world.set_release_rights(release_by=who, approve_by=who)
        self.pending: dict[tuple[str, int], list] = {}  # passages of a version being written, for a repository's `content` callback
        self._bind_texts()

    def _bind_texts(self) -> None:
        """What a signature binds to: the text the served index holds, in passage order (every index gives `passages_of`), read when asked,
        so a version uploaded later has its text. Each world reads the index of the service that serves it first, then what it could read
        before (a copy of a world served over a fresh index still has the texts of the versions the original index holds), for the
        versions its documents had when it was bound: a version the copy makes later is its own, and has only the text its own index holds."""
        service = self.service
        before = service.world.texts
        if getattr(before, "served_by", None) is service:
            return  # bound already (serving this service again after a copy)
        had = {d: doc.timeline.version for d, doc in service.world.documents.items()}  # what the world read before covers these versions only

        def texts(doc_id, version):
            own = [p.content for p in sorted(service.corpus.passages_of(doc_id, version), key=lambda p: p.seq)]
            return own or (before(doc_id, version) if version <= had.get(doc_id, 0) else None)

        texts.served_by = service
        service.world.texts = texts

    @property
    def world(self):
        return self.service.world

    @property
    def corpus(self):
        return self.service.corpus

    def rebind(self, service) -> None:
        """Serves another world from now on, with the same tokens (a harness that tries each action on a copy of the world)."""
        self.service = service
        self.directory.rebind(service.world)
        self._bind_texts()

    # ── who ────────────────────────────────────────────────────────────

    def who(self, authorization) -> str:
        return self.directory.authenticate(bearer(authorization))

    def source(self, authorization) -> str:
        return self.directory.authenticate_host(bearer(authorization))

    # ── read ───────────────────────────────────────────────────────────

    def list_documents(self, user: str, workspace: str | None) -> dict:
        docs = self.service.list_documents(user, workspace)
        return {"documents": [{"id": d.id, "version": d.version, "state": d.state, "workflow": d.workflow, "guidance": d.guidance} for d in docs]}

    def open(self, user: str, doc_id: str, version: str | None = None) -> dict:
        number = None if version is None else self._version(version)
        with self.world.reading():  # whether the document exists and what the person may open of it are decided on one state of the world
            if doc_id not in self.world.documents:
                self._same_work(user, doc_id)
            refused = False
            try:
                doc = self.service.get_document(user, doc_id, number)
            except NotFound:
                refused = True
            if refused:
                raise NotFoundHere()  # raised outside the except: the refusal carries no context, so nothing the lookup held is kept alive with it
        return {"id": doc["id"], "version": doc["version"], "state": doc["state"], "guidance": doc["guidance"],
                "passages": [_passage(p) for p in doc["passages"]], "digest": self.world.digest(doc["id"], doc["version"])}

    @staticmethod
    def _version(text: str) -> int:
        """A version number from a path. Text that is not a whole number is a bad request, the same for every document; any whole
        number (0, negative, past the newest, huge) is just a version nobody opens, so it is `NotFound` like any other."""
        if not VERSION.fullmatch(text):
            raise BadRequest()
        return int(text)

    def search(self, user: str, kind: str, query: str | None, vector: list | None, limit: int) -> dict:
        if kind not in ("keyword", "semantic", "hybrid") or not 1 <= limit <= MAX_SEARCH_LIMIT:
            raise BadRequest()
        if kind != "semantic" and (query is None or not query.strip() or len(query) > MAX_QUERY_CHARS):
            raise BadRequest()
        if kind != "keyword" and (vector is None or len(vector) != DIMS or not all(math.isfinite(x) for x in vector)):
            raise BadRequest()
        if kind == "keyword":
            hits = self.service.search(user, query, limit)
        elif kind == "semantic":
            hits = self.service.similar(user, vector, limit)
        else:
            hits = self.service.hybrid(user, query, vector, limit)
        return {"hits": [_hit(h) for h in hits]}

    # ── write ──────────────────────────────────────────────────────────

    def _belongs(self, user: str, workspace: str) -> bool:
        """Whether `user` is a member of the workspace (by name or by group) or of its organization."""
        ws = self.world.workspaces.get(workspace)
        return ws is not None and (self.world.role_in(user, workspace) is not None or (ws.org is not None and self.world.users[user].org == ws.org))

    def _create_allowed(self, user, workspace, workflow, owner, invited, assign, attrs) -> bool:
        """Whether the engine would accept the creation, asked of a copy with no documents and a lock of its own."""
        with self.world.reading():
            world = self._copy({})
            try:
                world.add_document("probe", workspace, owner, workflow, invited=invited, creator=user, assign=assign or None, attrs=attrs or None)
            except (Refused, KeyError, ValueError, TypeError):
                return False
            return True

    def create(self, user: str, workspace: str, workflow: str, owner: str | None, invited: list[str], assign: dict | None, attrs: dict | None, text: str | None) -> dict:
        """A new document under `workflow`, made by `user` in a workspace `user` belongs to. The author is `owner`, the person it is made
        for, or else `user`. Where the workflow has a `create` rule the engine decides who may make a document for whom; where it has none,
        only the author may (a different `owner` is refused). People invited must be known people of the workspace's organization.
        Every refusal is the same 403, whatever the reason."""
        if text is not None and len(text) > MAX_TEXT_CHARS:
            raise BadRequest()
        with self.world.reading():  # the checks read people, workspaces and rules: one state of them
            self._check_creation(user, workspace, workflow, owner, invited, assign, attrs)
            if not self._create_allowed(user, workspace, workflow, owner or user, invited, assign, attrs):
                raise Forbidden()
        doc_id = (self.new_id or (lambda: "d" + secrets.token_hex(8)))()
        passages = self._passages(doc_id, 1, text) if text is not None else None
        with self.world.lock.writing():  # no request reads the index while it takes passages; the engine's own call inside is the journaled change
            self._check_creation(user, workspace, workflow, owner, invited, assign, attrs)  # again, now that nothing can change: a person moved or a workspace changed since the first look
            if doc_id in self.world.documents:
                raise Forbidden()  # the host makes the identifiers; one that is taken is a refusal, and nothing of the document that holds it is touched
            staged = None
            if passages is not None:
                staged = self._stage(doc_id, 1, passages)  # first: no search reaches them until the engine has made the document, and if the index refuses them nothing was made
            try:
                if passages is not None:
                    self.pending[(doc_id, 1)] = passages
                doc = self.world.add_document(doc_id, workspace, owner or user, workflow, invited=invited, creator=user, assign=assign or None, attrs=attrs or None)
            except (Refused, KeyError, ValueError, TypeError):  # not allowed, or names a person the host does not know: one answer
                self._unstage(doc_id, 1, staged)
                raise Forbidden() from None
            except BaseException:
                self._unstage(doc_id, 1, staged)
                raise
            finally:
                self.pending.pop((doc_id, 1), None)
        return {"id": doc.id, "version": doc.timeline.version, "state": doc.timeline.state}

    def _check_creation(self, user: str, workspace: str, workflow: str, owner: str | None, invited: list[str], assign: dict | None, attrs: dict | None) -> None:
        """The host's own rules for a creation, whatever the workflow says: the creator belongs to the workspace, the people named belong to its
        organization, and the creator names the people and values the creation rule asks for and no others. Raises `Forbidden`."""
        ws = self.world.workspaces.get(workspace)
        if workflow not in self.world.workflows or ws is None or not self._belongs(user, workspace):
            raise Forbidden()
        if self.world.workflows[workflow].create is None and owner not in (None, user):
            raise Forbidden()
        known = self.world.users
        create = self.world.workflows[workflow].create
        slots = create.assign if create is not None else {}
        open_slots = [k for k, rule in slots.items() if any(t.kind == "anyone" for t in (rule.from_ or ()))]
        named = [*invited, *([] if owner is None else [owner]), *(assign or {}).get("invited", [])]  # the people from outside the unit
        if ws.org is None and named or any(p not in known or known[p].org != ws.org for p in named):
            raise Forbidden()
        if any(p not in known for k in open_slots for p in (assign or {}).get(k, [])):
            raise Forbidden()
        if create is not None and (set(assign or {}) - set(slots) or set(attrs or {}) - set(create.set)):
            raise Forbidden()  # a creator gives the people and values the rule asks for, no others

    def _copy(self, documents: dict):
        """A copy of the world that holds only `documents`, no store, no observer and a lock of its own: asking it what the engine would
        decide changes nothing and does not touch the lock the requests share."""
        world = copy.copy(self.world)
        world._lock = type(self.world._lock)()
        world.documents, world.store, world.on_change, world._depth, world.log = documents, None, None, 0, []
        world.first_released = self.world.first_released  # the trial refuses a workflow whose first release has not been approved, as the real world does
        return world

    def _allows(self, user: str, doc_id: str, action: str, input: dict | None = None) -> bool:
        """Whether the engine would accept `action` by `user` now. The action itself is decided again, under the writer lock, when it is taken."""
        with self.world.reading():  # one state of the world, whatever the host changes meanwhile (a person added, an action taken)
            document = self.world.documents.get(doc_id)
            if document is None:
                return False
            trial = copy.copy(document)
            trial.shas, trial.actors, trial.invited = list(document.shas), list(document.actors), set(document.invited)  # the engine notes who acted on the document it is given: not on the real one's lists
            world = self._copy({doc_id: trial})
            try:
                world.act(doc_id, user, action, input=dict(input or {}))
            except (Refused, KeyError):
                return False
            return True

    def _decoy(self) -> str | None:
        """A document of the world to do the work of a decision on when the one asked for does not exist."""
        return next(iter(self.world.documents), None)

    def _same_work(self, user: str, doc_id: str, action: str | None = None, input: dict | None = None) -> None:
        """For an identifier that is not a document: the work a document of that kind would cost, done on another document, result thrown away."""
        with self.world.reading():
            decoy = self._decoy()
            if decoy is None:
                return
            if action is None:  # what a refused open of a document does (enforcement.open): one decision
                self.world.readable_version(decoy, user, for_search=False)
            else:
                self._allows(user, decoy, action, input)

    def upload(self, user: str, doc_id: str, text: str) -> dict:
        """A new version of a document: the workflow's `upload` action, taken by `user`, and the text that goes with it. The right is
        checked first, so a refused upload costs nothing (the text is not split or embedded) and takes no shared lock."""
        if len(text) > MAX_TEXT_CHARS:
            raise BadRequest()
        with self.world.reading():  # existence and the right are decided on one state of the world
            exists = doc_id in self.world.documents
            if not exists:
                self._same_work(user, doc_id, UPLOAD)
            if not exists or not self._allows(user, doc_id, UPLOAD):
                self._refuse_action(user, doc_id)
        passages = self._passages(doc_id, 0, text)  # split and embedded outside the lock; the passages do not depend on the version number
        with self._uploads, self.world.lock.writing():  # one upload at a time takes the next number; no request reads the index while it takes passages
            doc = self.world.documents.get(doc_id)
            if doc is None:
                self._refuse_action(user, doc_id)
            number = doc.timeline.version + 1  # the number the engine gives, whoever uploaded before
            staged = self._stage(doc_id, number, passages)  # first: no search reaches them until the engine has made the version, and if the index refuses them nothing was made
            self.pending[(doc_id, number)] = passages
            try:
                self.world.act(doc_id, user, UPLOAD, input={})
            except (Refused, KeyError):
                self._unstage(doc_id, number, staged)
                self._refuse_action(user, doc_id)
            except BaseException:
                self._unstage(doc_id, number, staged)
                raise
            finally:
                self.pending.pop((doc_id, number), None)
            self._settle(doc_id, number, staged)
            return {"version": self.world.documents[doc_id].timeline.version}

    def act(self, user: str, doc_id: str, action: str, input: dict | None) -> dict:
        if action == UPLOAD:
            raise BadRequest()  # a version comes with its text: through `upload`, never as a bare action
        with self.world.reading():
            exists = doc_id in self.world.documents
            if not exists:
                self._same_work(user, doc_id, action, input)
            if not exists or not self._allows(user, doc_id, action, input):
                self._refuse_action(user, doc_id)
        try:
            self.world.act(doc_id, user, action, input=dict(input or {}))
        except (Refused, KeyError):  # the world changed between the question and the action
            self._refuse_action(user, doc_id)
        return {"accepted": True}

    def _refuse_action(self, user: str, doc_id: str):
        """A refused action: not found if the person may not open the document (as for one that does not exist), else forbidden."""
        with self.world.reading():
            if doc_id not in self.world.documents:
                self._same_work(user, doc_id)
            refused = False
            try:
                self.service.get_document(user, doc_id)
            except NotFound:
                refused = True
            if refused:
                raise NotFoundHere()  # outside the except, as in `open`
        raise Forbidden() from None

    # ── the host's own systems ─────────────────────────────────────────

    def event(self, source: str, doc_id: str, action: str, event: str) -> dict:
        """An outside event (a recorded signature, a regulation in force) on a document. `source` is who reported it: the credential's."""
        try:
            moved = self.world.fire_event(doc_id, action, event, source) is not None
        except KeyError:
            raise NotFoundHere() from None
        return {"accepted": moved}

    # ── policy ─────────────────────────────────────────────────────────

    def _may_release(self, user: str) -> None:
        if user not in self.releasers:
            raise Forbidden()  # the same whether or not the workflow exists

    @staticmethod
    def _counts(impact) -> dict | None:
        """How many of each kind of change a release makes, over every document of the workflow whoever may open it: a number for each kind
        of change and nothing else (lists only are counted; whatever else the report holds is not passed on). The people on `releasers` are
        the ones who see these counts (see `Host`); which people and which documents stay in the release log."""
        return None if not isinstance(impact, dict) else {k: len(v) for k, v in impact.items() if isinstance(v, list)}

    def release(self, user: str, workflow: str, text: str | None, sha: str | None, dry_run: bool) -> dict:
        """Releases (or, with `dry_run`, only reports) a version of `workflow`: the text given, or the known version `sha`, or what is
        staged. The reply holds the status, the release's id (when it waits for a second person), hashes, and counts: the reasons
        of a refusal are a number, never text, and the per-document impact is in the release log."""
        self._may_release(user)
        if workflow not in self.world.workflows or (text is not None and len(text) > MAX_TEXT_CHARS):
            raise NotFoundHere() if workflow not in self.world.workflows else BadRequest()
        report = self.world.release(workflow, by=user, text=text, sha=sha, dry_run=dry_run)
        status = report.get("status") or ("dry_run" if report.get("dry_run") else "accepted" if report.get("accepted") else "refused")
        known = text is not None or report.get("sha256") in self.world.versions.get(workflow, {})  # the hash the engine computed from a text is returned; one the caller sent is not echoed
        return {"workflow": workflow, "status": status, "accepted": bool(report.get("accepted")), "dry_run": bool(report.get("dry_run")),
                "release_id": report.get("release_id"), "sha256": report.get("sha256") if known else None, "previous_sha256": report.get("previous_sha256"),
                "impact": self._counts(report.get("impact")), "reasons": len(report.get("reasons") or [])}

    def approve_release(self, user: str, workflow: str, release_id: str, dry_run: bool, text_sha: str | None) -> dict:
        """A different person on the list approves the rule text of a release that waits for a second person (`World.approve_release`): the
        body carries `text_sha`, the digest of the text released (the `sha256` of the release's reply or of its preview). `dry_run` gives the
        preview, information only: counts, and the digest. Everything the engine refuses (no such release, the same person, no digest or another
        one, the release expired) is one 403 without a reason. The digest is compared with surrounding whitespace and letter case ignored. The reply holds the release's id, its digest
        and counts, never a document, a person (the release log names who released and who approved) or a reason in words."""
        self._may_release(user)
        if not VERSION.fullmatch(release_id) or release_id.startswith("-") or (not dry_run and text_sha is None):
            raise Forbidden()
        try:
            done = self.world.approve_release(workflow, int(release_id), by=user, text_sha=None if dry_run else text_sha, dry_run=dry_run)
        except (ReleaseRefused, Refused, KeyError, ValueError):
            raise Forbidden() from None
        if dry_run:
            if not done.get("would_approve"):
                raise Forbidden()  # a preview refused is the same answer as an approval refused
            return {"workflow": workflow, "release_id": done.get("release_id"), "status": "preview", "sha256": done.get("sha256"),
                    "widenings": len(done.get("widenings") or []), "impact": self._counts(done.get("impact"))}
        return {"workflow": workflow, "status": done.get("status"), "release_id": done.get("release_id"), "sha256": done.get("sha256")}

    # ── content of a version ───────────────────────────────────────────

    def _passages(self, doc_id: str, version: int, text: str) -> list:
        records = ingest.text_records(doc_id, version, text)
        vectors = None if self.embed is None else [self.embed(ingest.embedding_text(r)) for r in records]
        return [(r["seq"], tuple(r["pages"]), r["breadcrumb"], r["content"], None if vectors is None else vectors[i]) for i, r in enumerate(records)]

    def _unstage(self, doc_id: str, version: int, staged) -> None:
        """Takes back what `_stage` added, and only that: whatever was at the key before stays as it was."""
        if staged is not None:
            self.corpus.discard_version(doc_id, version, staged[1])

    def _settle(self, doc_id: str, version: int, staged) -> None:
        """The engine has made the version: the passages that were at the key before are not its passages, and go."""
        if staged is not None and staged[0]:
            self.corpus.discard_version(doc_id, version, staged[0])

    def _stage(self, doc_id: str, version: int, passages: list):
        """The passages join the search index before the engine makes the version: nothing reaches a passage of a version that does not exist
        (a person is only ever shown the versions the engine says they may open), and once the engine has made it the passages are there. They
        are added beside whatever the key held; the result, `(rows before, rows added)`, says what is whose. A repository-backed index has its
        passages from the repository (through `content`, as the world is written); only an index held in memory is added to here (None)."""
        if not hasattr(self.corpus, "add_passages"):
            return None
        before = list(self.corpus.by_version.get((doc_id, version), ()))
        vectors = None if self.embed is None else [p[4] for p in passages]
        self.corpus.add_passages(doc_id, version, [p[:4] for p in passages], vectors)
        return before, self.corpus.by_version[(doc_id, version)][len(before):]

    def content(self, doc_id: str, version: int):
        """For a repository's write-through (`WriteThrough(repo, files, content)`): the passages of the version being written."""
        from .stores.repository import PassageIn

        found = self.pending.get((doc_id, version))
        return None if found is None else [PassageIn(seq, pages, crumb, text, None if vec is None else tuple(vec)) for seq, pages, crumb, text, vec in found]
