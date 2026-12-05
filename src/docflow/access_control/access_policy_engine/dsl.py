"""The workflow language: one definition of every word, used to check files, generate the JSON Schema and the reference.

A workflow file may use only these words. Anything else is refused, naming the word, so a typo is an error and
never a silently ignored setting. The language grows only by adding a word here (and what it means in the engine);
a requirement type is the one open extension point (`requirements.register`) and is outside this vocabulary.

    python -m docflow.access_control.access_policy_engine.dsl schema      > workflow.schema.json
    python -m docflow.access_control.access_policy_engine.dsl reference   > workflows/language_reference.txt
"""

from __future__ import annotations

import json
import sys

# Each section: the words allowed there, with what they mean.
VOCAB: dict[str, dict[str, str]] = {
    "workflow": {
        "name": "what people see and pick",
        "initial": "the state a document starts in",
        "default_access": "`deny` (a person no rule covers gets nothing; the default when left out) or `own` (only when written: a person no rule covers who has standing on the document, a role in its workspace, invited, its author or a current slot holder, keeps their own role and reads the latest version, opened and found; anyone else gets nothing)",
        "states": "the states, by name",
        "create": "who may create a document and which people they must name",
        "attributes": "the attributes a document carries, with their allowed values (left empty: any value); rules test them with `when` and `same`",
    },
    "state": {
        "guidance": "what an agent is told about a document here",
        "on": "the actions this state accepts; any other action is refused",
        "access": "who reaches the document while it is here, and which version",
    },
    "transition": {
        "to": "the state it leads to (the same state means stay)",
        "by": "who may do it (left out: under `deny`, the default, nobody: the action is refused; under `own`, anyone with standing on the document)",
        "requires": "something that must be satisfied first",
        "assign": "people the actor must name",
        "choose": "options the actor must pick, which access rules can depend on",
        "event": "fired only by this outside event, never by a person",
        "when": "applies only while each named attribute or choice of the document has one of the given values (an attribute the document does not hold never does)",
        "unless": "does not apply while any named attribute or choice of the document has one of the given values",
    },
    "assign": {
        "from": "who can be chosen",
        "min": "at least this many (default 1)",
        "max": "at most this many",
        "except": "who can not be chosen",
        "odd": "an odd number of people",
    },
    "access": {
        "who": "who the rule is for; the first rule that covers a person is theirs; required: a rule whose `who` is left out, null or an empty list is a problem of the file",
        "role": "`none` withholds the document from the people the rule covers; `editor`, `contributor` and `viewer` are labels recorded with the rule and change no access decision (who may act is set by each action's `by`)",
        "serve": "the version they open: latest, nothing, or { from: <state> }; required (a rule without it is a problem of the file)",
        "find": "the version a search finds for them (left out: the same as serve)",
        "when": "only while the choice or attribute under that name has this value (or one of a list)",
        "guidance": "what an agent is told about the document for a person this rule covers (left out: the state's guidance)",
    },
    "create": {"by": "who may create it", "assign": "the roles the creator must fill, as for `assign`", "set": "the attributes the creator must give"},
    "attribute": {"values": "the allowed values (left out: any)"},
}

WHO_TERMS = {
    "anyone": "anyone at all, with a role on the document or not (access rules and actions; to act, a person also needs standing on the document, unless the workflow is `default_access: deny`)",
    "author": "the document's owner: the person the host names as its owner when the document is created, who is its creator unless the host names another person (a document created by one person for another belongs to the other)",
    "everyone": "anyone with a role on the document",
    "public": "anyone signed in with no role (access rules)",
    "invited": "anyone the document itself was opened to",
    "organization": "anyone of the organization (acting); those with no role here (access rules)",
    "unit": "people of the document's unit",
    "org_admin": "an admin of the organization",
    "role: <name>": "members with that role (admin, editor, contributor, viewer); a list works",
    "user: <email>": "that person; a list works",
    "group: <name>": "people in that group; a list works",
    "position: <name>": "people holding that position (leadership, staff …); a list works",
    "attr: { <name>: <value> }": "people whose attribute has that value (or one of a list); every pair must hold",
    "same: { <person attr>: <document attr> }": "people whose attribute equals the document's (their unit is its requesting unit, their group its group)",
    "assigned: <name>": "the people chosen under that name",
    "all: [ … ]": "people every one of the listed terms covers",
}

REQUIREMENTS = {
    "approval": {"settings": ["pass", "choices"], "means": "enough people have approved the current version; pass: any | all | majority | <number>"},
    "signature": {"settings": ["pass", "choices"], "means": "enough people have signed the current version, with evidence bound to it; pass: any | all | majority | <number>"},
}


def check_keys(where: str, mapping: dict, section: str, problems: list[str]) -> None:
    """Adds a problem for every word in `mapping` that the language does not have in `section`."""
    for key in mapping:
        if key not in VOCAB[section]:
            problems.append(f"{where}: there is no {key!r} here (the words are {', '.join(VOCAB[section])})")


# ── JSON Schema ────────────────────────────────────────────────────────────

def _props(section: str, **overrides) -> dict:
    return {k: overrides.get(k, {"description": d}) for k, d in VOCAB[section].items()}


def schema() -> dict:
    who = {
        "anyOf": [
            {"enum": ["anyone", "author", "everyone", "public", "invited", "organization", "unit", "org_admin"]},
            {"type": "object", "minProperties": 1, "maxProperties": 1,
             "properties": {k: {} for k in ("role", "user", "group", "position", "assigned", "all", "attr", "same")}, "additionalProperties": False},
            {"type": "array", "items": {"$ref": "#/$defs/who"}},
        ]
    }
    serve = {"anyOf": [{"enum": ["latest", "nothing"]}, {"type": "object", "properties": {"from": {"type": "string"}}, "required": ["from"], "additionalProperties": False}]}
    obj = lambda props, **kw: {"type": "object", "properties": props, "additionalProperties": False, **kw}
    defs = {
        "who": who,
        "assign": obj(_props("assign", **{"from": {"$ref": "#/$defs/who"}, "except": {"$ref": "#/$defs/who"}}), required=["from"]),
        "transition": obj(
            _props("transition", by={"$ref": "#/$defs/who"},
                   requires={"type": "object", "required": ["type"], "properties": {"type": {"enum": list(REQUIREMENTS)}}},
                   assign={"type": "object", "additionalProperties": {"$ref": "#/$defs/assign"}},
                   choose={"type": "object", "additionalProperties": {"type": "array", "items": {"type": ["string", "integer"]}, "minItems": 1}},
                   when={"type": "object", "minProperties": 1, "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}]}},
                   unless={"type": "object", "minProperties": 1, "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}]}}),
            required=["to"]),
        "accessRule": obj(_props("access", who={"$ref": "#/$defs/who"}, role={"enum": ["editor", "contributor", "viewer", "none"]},
                                 serve=serve, find=serve, guidance={"type": "string"},
                                 when={"type": "object", "additionalProperties": {"anyOf": [{"type": ["string", "integer"]}, {"type": "array"}]}}), required=["who", "serve"]),
    }
    state = obj(_props(
        "state",
        guidance={"type": "string"},
        on={"type": "object", "additionalProperties": {"$ref": "#/$defs/transition"}},
        access={"type": "array", "items": {"$ref": "#/$defs/accessRule"}},
    ))
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "docflow workflow",
        "type": "object",
        "required": ["name", "initial", "states"],
        "properties": _props(
            "workflow",
            default_access={"enum": ["own", "deny"], "default": "deny"},
            states={"type": "object", "additionalProperties": state, "minProperties": 1},
            create=obj(_props("create", by={"$ref": "#/$defs/who"}, assign={"type": "object", "additionalProperties": {"$ref": "#/$defs/assign"}},
                              set={"type": "array", "items": {"type": "string"}})),
            attributes={"type": "object", "additionalProperties": {"anyOf": [{"type": "null"}, obj(_props("attribute", values={"type": "array", "items": {"type": "string"}, "minItems": 1}))]}},
        ),
        "additionalProperties": False,
        "$defs": defs,
    }


RULES = {
    "votes": "in a state where two or more actions need people's approvals or signatures, those are votes: each person the action names in `by` votes once in a round, for one of those actions",
    "rounds": "a round is the votes given since anything else was recorded: the people named (the committee formed), a choice made (the level set), an upload, the document moved by a decision; a new round starts with no votes",
    "majority": "more than half of the people `by` names: floor(n/2) + 1 of n (2 of 3, 3 of 4, 3 of 5)",
    "counted people": "`pass: all` and `pass: majority` count the people `by` covers among every known person; with `by: anyone` (or no `by` under `own`) that is every known person, with standing on the document or not, and a person without standing cannot act, so there `pass: all` is met only when every known person has standing and has given their part; `pass: all` and `pass: majority` need at least one part, even when nobody is asked any more; a part given in the round stays valid after its giver has moved out of the unit, position, group or workspace role `by` names: every part given in the round counts, and the people asked are everyone `by` covers now together with everyone who has given a part in the round (the union of the two sets, not a sum); but a requirement that counts people is not met while `by` covers nobody now, whatever parts were given before: nothing completes then, neither by a vote nor after a staff change",
    "refusals": "the same vote again in a round is refused as `already_given`, also when the requirement would then be met, and whether or not the person has moved and come back (a person `by` no longer covers is refused as `not_permitted` first); a vote for the other action is refused as `not_applicable`; an action whose `when`/`unless` the document does not meet is refused as `not_applicable`; an input key an action does not declare (a slot it does not `assign`, a choice it does not `choose`, anything but the signature of a signature step) is refused as `assignment_invalid`, as at creation",
    "none": "the value that says a document has no group is `none`, exactly; a value that is `none` apart from case or spaces (`None`, ` none`) is refused when the document is created (`attribute_needed`); no person is in a group called `none`",
    "same": "the person's attribute is compared exactly with the value the document holds; a person's groups and positions are held in lower case",
    "positions and groups": "an attribute that a `same` compares with a person's position (`recipient_post`) is written in lower case without spaces; one that a `same` compares with a person's group (`group`) is written in lower case, with any spaces inside kept (`tax policy`), as a person's groups are held; wherever the `same` stands (an access rule, `by`, an `assign`'s `from` or `except`, the creation); any other spelling is refused when the document is created (`attribute_needed`)",
    "attribute values": "the value of an attribute, and every allowed value under `values`, is a word; a number or a boolean is refused when the document is created (`attribute_needed`), and in `values` it is a problem of the file; a creator gives only the attributes `set` names (another is refused, `attribute_needed`)",
    "events": "an action an outside event fires counts no people: `event` together with a `requires` of type approval or signature is a problem of the file",
    "staff changes": "when the host changes what is known of a person (unit, position, group) or who has which role in a workspace, every document whose people's parts of an action are being collected in the round is counted again; where the requirement is now met, the action is completed with no person acting, in the same change: the same transition, recorded in the history as its own entry `completed`, naming the action, the people whose parts met it and the reason `staff_change`; it is not an outside event (`event`), and no person is its actor; an action that assigns people or makes a choice is not completed so (the parts given do not record them), nor is one whose `when`/`unless` does not hold or whose requirement needs a choice not yet made, and nothing is completed when two actions are met at once; such a round stays where it is, and since everyone who has voted is refused a second vote (`already_given`), it moves on only when a person who has not yet voted comes under `by`, or the round is ended by another action",
    "guard values": "the values of `when` and `unless` are words; a number, a boolean or an empty value is refused",
}


def reference() -> str:
    out = ["# The workflow language", "", "Generated from `docflow.access_control.access_policy_engine.dsl`. A word not listed here is refused.", ""]
    for section, words in VOCAB.items():
        out += [f"## {section}", "", "| word | means |", "|---|---|", *[f"| `{k}` | {v} |" for k, v in words.items()], ""]
    out += ["## who", "", "| term | covers |", "|---|---|", *[f"| `{k}` | {v} |" for k, v in WHO_TERMS.items()], ""]
    out += ["## requirement types", "", "| type | settings | means |", "|---|---|---|",
            *[f"| `{k}` | {', '.join(v['settings'])} | {v['means']} |" for k, v in REQUIREMENTS.items()], ""]
    out += ["## rules", "", "| rule | says |", "|---|---|", *[f"| {k} | {v} |" for k, v in RULES.items()], ""]
    return "\n".join(out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "reference"
    print(json.dumps(schema(), indent=2) if what == "schema" else reference())
