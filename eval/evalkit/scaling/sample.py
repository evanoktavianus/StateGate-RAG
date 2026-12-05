"""The question sample of every E5 world for the scaling studies (evalkit.scaling.common.draw_questions): written once into
question_sample.json beside this file and committed; every run checks its own draw against it and records it.

    python -m evalkit.scaling.sample --write     draws every world and writes question_sample.json
    python -m evalkit.scaling.sample --check     exit 1 unless the committed file is what the draw gives now
    python -m evalkit.scaling.sample --show      the table: pairs in each world, pairs drawn, per kind, questions
"""
from __future__ import annotations

import json
import sys

from evalkit import retrieval_utility as U
from evalkit.scaling.common import SAMPLE_FILE, SAMPLE_KINDS, SAMPLE_PAIRS, SAMPLE_SEED, sample_of, world_pairs

WORLDS = ("card1_policy_analysis_simple", "card2_policy_analysis_individual", "card5_policy_analysis_sensitive", "card7_official_document",
          "knowledge_asset", "policy_analysis_other_unit_single", "policy_analysis_team_single", "regulation_single")


def draws() -> dict:
    U.setup()
    return {"seed": SAMPLE_SEED, "target_pairs": SAMPLE_PAIRS, "kinds": list(SAMPLE_KINDS),
            "worlds": {name: sample_of(name, world_pairs(name)[2]) for name in WORLDS}}


def show(res: dict) -> str:
    lines = [f"# Question sample of the scaling studies (seed {res['seed']}; about {res['target_pairs']} pairs per world, questions drawn with every "
             "asker, stratified by kind; all pairs of a world with no more)", "",
             "| World | Pairs in the world | Pairs drawn | " + " | ".join(f"{k} pairs" for k in res["kinds"]) + " | Questions |",
             "|---|---:|---:|" + "---:|" * len(res["kinds"]) + "---:|"]
    for name, s in res["worlds"].items():
        lines.append(f"| {name} | {s['pairs_in_world']} | {s['pairs']} | " + " | ".join(str(s["pairs_by_kind"][k]) for k in res["kinds"]) + f" | {len(s['questions'])} |")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    if argv[:1] == ["--write"]:
        res = draws()
        SAMPLE_FILE.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(show(res))
    elif argv[:1] == ["--check"]:
        now, committed = draws(), json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
        if now != committed:
            sys.exit(f"{SAMPLE_FILE.name} is not the draw the question set gives now: write it again")
        print("the committed question sample is the draw")
    elif argv[:1] == ["--show"]:
        print(show(json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
