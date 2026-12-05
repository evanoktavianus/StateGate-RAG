"""Authentication and directory: who is asking, and who the host knows.

A session token maps to exactly one person. The host issues it and hands it to that person; the person is fixed by the
token for the whole run and is passed to the tool controller by the host. A person is never a tool argument and
nothing in a question or a model's reply can change who is asking.

Only a hash of a token is kept, never the token. An unknown, malformed, expired or revoked token is refused the same way.

A second kind of credential belongs to the host's own systems (the one that reports an outside event, such as a recorded
signature). It names a source, not a person; it is a different kind of token in a different table, so it opens no user route and a
user's token opens no host route.

The directory half answers the lookups the policy needs about people, units, groups and roles. It reads the people store
and hands out copies, so a caller cannot change a person.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from dataclasses import replace

from .stores.people_roles_units import User
from .stores.world import World

MAX_TOKEN_CHARS = 512


class Unauthenticated(Exception):
    """The token does not belong to a person. The same for an unknown, malformed or revoked token."""

    def __init__(self) -> None:
        super().__init__("unauthenticated")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthenticationDirectory:
    def __init__(self, world: World, clock=time.time) -> None:
        self._world = world
        self._clock = clock  # seconds; a test gives its own
        self._sessions: dict[str, tuple[str, float | None]] = {}  # sha256(token) -> (person, expires at; None: no expiry)
        self._sources: dict[str, tuple[str, float | None]] = {}  # sha256(host credential) -> (source, expires at)

    def __repr__(self) -> str:
        return f"AuthenticationDirectory(sessions={len(self._sessions)})"

    # ── Authentication ─────────────────────────────────────────────────

    def rebind(self, world: World) -> None:
        """Answers about another world from now on, with the same tokens (a harness that tries each action on a copy)."""
        self._world = world

    def issue(self, user: str, ttl: float | None = None) -> str:
        """A new token for `user`; shown once, here. It stops working `ttl` seconds from now, if given.
        Raises KeyError for someone the host does not know."""
        if user not in self._world.users:
            raise KeyError(user)
        token = "dfl_" + secrets.token_urlsafe(32)
        self._sessions[_hash(token)] = (user, None if ttl is None else self._clock() + ttl)
        return token

    def issue_host(self, source: str, ttl: float | None = None) -> str:
        """A credential for one of the host's own systems, `source`; it is recorded as the source of the events it reports."""
        token = "dfh_" + secrets.token_urlsafe(32)
        self._sources[_hash(token)] = (source, None if ttl is None else self._clock() + ttl)
        return token

    def revoke(self, token: str) -> None:
        if isinstance(token, str):
            self._sessions.pop(_hash(token), None)
            self._sources.pop(_hash(token), None)

    def authenticate(self, token) -> str:
        """The person the token belongs to, or `Unauthenticated`."""
        entry = self._lookup(self._sessions, token)
        if entry is None or entry not in self._world.users:  # a person the host has since removed has no session
            raise Unauthenticated()
        return entry

    def authenticate_host(self, token) -> str:
        """The source a host credential belongs to, or `Unauthenticated` (a user's token is not one)."""
        entry = self._lookup(self._sources, token)
        if entry is None:
            raise Unauthenticated()
        return entry

    def _lookup(self, table: dict, token) -> str | None:
        if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_CHARS:
            return None
        found = table.get(_hash(token))
        if found is None or (found[1] is not None and self._clock() >= found[1]):
            return None
        return found[0]

    # ── Directory ──────────────────────────────────────────────────────

    def people(self) -> list[str]:
        return list(self._world.users)

    def person(self, user: str) -> User:
        return replace(self._world.users[user], attrs=dict(self._world.users[user].attrs))

    def unit_of(self, user: str) -> str | None:
        return self._world.users[user].unit

    def users_in_unit(self, unit: str) -> list[str]:
        return [u.id for u in self._world.users.values() if u.unit == unit]

    def groups_of(self, user: str) -> tuple[str, ...]:
        return self._world.users[user].groups

    def role_in(self, user: str, workspace: str) -> str | None:
        return self._world.role_in(user, workspace)
