"""The ids of people and workspaces when the E5 worlds are held in one repository: an id that two worlds hold with different records
names different people (or workspaces) and becomes <id>@<world> in every world that holds it; an id held alike stays shared.
Every study that puts the worlds together (the union repository, strong_filter's readable sets, the concurrency
oracle) maps a world's person to the union's id with `person_id` (or `Ids.person`)."""
from __future__ import annotations


class UnionIdError(Exception):
    """An id cannot be qualified by its world."""


QUALIFIER = "@"  # an id two worlds hold differently becomes <id>@<world> in every world that holds it


def person_record(world, pid: str) -> tuple:
    """Everything a world holds of a person: organization, unit, groups, positions, administrator flag, every other attribute,
    and each workspace they are a member of with their role there."""
    users = world.users
    if not isinstance(users, dict):  # a world that holds ids only, with no record of anyone
        return None
    u = users[pid]
    return (u.org, u.unit, tuple(u.groups), tuple(u.positions), u.org_admin, tuple(sorted((k, repr(v)) for k, v in u.attrs.items())),
            tuple(sorted((wid, ws.members[pid]) for wid, ws in getattr(world, "workspaces", {}).items() if pid in ws.members)))


def workspace_record(world, wid: str) -> tuple:
    ws = world.workspaces[wid]
    return (ws.org, tuple(sorted(ws.members.items())), tuple(sorted(ws.group_roles.items())))


def conflicts(worlds: dict) -> tuple[set, set]:
    """(person ids, workspace ids) that two worlds hold with different records. Two records are the same only when every part is equal:
    for a person, person_record (organization, unit, groups, positions, administrator flag, every attribute, and every workspace
    membership with its role); for a workspace, workspace_record (organization, members with their roles, group roles)."""
    def differing(ids_of, record) -> set:
        held: dict = {}
        for w in worlds.values():
            for k in ids_of(w):
                held.setdefault(k, []).append(record(w.world, k))
        return {k for k, vs in held.items() if any(v != vs[0] for v in vs[1:])}
    people = differing(lambda w: w.world.users, person_record)
    spaces = differing(lambda w: getattr(w.world, "workspaces", {}), workspace_record)
    bad = sorted(k for k in people | spaces if QUALIFIER in k)
    if bad:
        raise UnionIdError(f"ids that already hold {QUALIFIER!r} cannot be qualified by their world: {bad[:5]}")
    return people, spaces


class Ids:
    """The union's ids of each world's people and workspaces: an id in `people` or `spaces` (held differently by two worlds) is
    <id>@<world> in every world that holds it; every other id stays as it is, shared by the worlds that hold it."""

    def __init__(self, people: set, spaces: set):
        self.people, self.spaces = set(people), set(spaces)

    def person(self, world: str, pid):
        """A world's person id as the union holds it (None and `event:` actors stay)."""
        if pid is None or not isinstance(pid, str) or pid.startswith("event:"):
            return pid
        return f"{pid}{QUALIFIER}{world}" if pid in self.people else pid

    def workspace(self, world: str, wid: str) -> str:
        return f"{wid}{QUALIFIER}{world}" if wid in self.spaces else wid

    def own(self, world: str, union_pid: str) -> str:
        """The id a world holds a union person under: its own id for the world's own qualified person, else the union id."""
        tail = f"{QUALIFIER}{world}"
        return union_pid[: -len(tail)] if union_pid.endswith(tail) and union_pid[: -len(tail)] in self.people else union_pid

    def holders(self, worlds: dict, union_pid: str) -> dict:
        """{world: the id it holds the union person under} for every world of `worlds` that holds that person: the one world of a
        qualified id, every world holding a shared one. A readable set over several worlds joins only these worlds' answers."""
        out = {}
        for name, w in worlds.items():
            q = self.own(name, union_pid)
            if q in w.world.users and self.person(name, q) == union_pid:
                out[name] = q
        return out

    def entry(self, world: str, e: tuple) -> tuple:
        """A history entry with the people it names in the union's ids."""
        if e[0] == "given":
            return ("given", e[1], self.person(world, e[2]))
        if e[0] == "assigned":
            return ("assigned", e[1], tuple(self.person(world, x) for x in e[2]))
        if e[0] == "evidence":
            return ("evidence", e[1], self.person(world, e[2]), e[3])
        return e




def person_id(worlds: dict, world: str, pid: str) -> str:
    """The union id of person `pid` of `world`, for these worlds ({name: world source with .world}). Computes the conflicts each call:
    keep an Ids (Ids(*conflicts(worlds))) when mapping many ids."""
    return Ids(*conflicts(worlds)).person(world, pid)
