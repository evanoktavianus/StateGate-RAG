"""Documents: each document's metadata. Where it stands is read off its history (`state_history`)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .state_history import Timeline

UNSET = object()  # a document built by hand, with no unit of its own: it is of its author's unit, as the author has it now


@dataclass
class Document:
    id: str
    workspace: str
    owner: str
    workflow: str
    timeline: Timeline
    invited: set[str] = field(default_factory=set)
    # The released workflow version (sha256) each entry of the history was made under, one per entry, set when the entry is
    # appended (`World._stamp`), and read back with the history. Shorter than the history only for a document built by hand.
    shas: list = field(default_factory=list)
    # Who took each entry, one per entry, set the same way: the person who acted, `event:<name>` for an outside event, and for the first
    # entry (the creation) the person who created the document.
    actors: list = field(default_factory=list)
    # The unit the document belongs to: its author's unit when it was created (None: the author had none). It is fixed at creation, so a
    # later move of the author to another unit does not move the document or change who is "of its unit". UNSET: the author's current unit.
    unit: object = UNSET
