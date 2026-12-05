"""E6, guidance: the runs that reached the step limit and answered when asked again. No model call.

    python -m evalkit.e6.step_limit_pairs

Per agent model (first run, Muse judge, the eight status notes pooled, the questions of `drop_questions.txt` left out), from the stored judge inputs, verdicts and runs:
the paired comparison of the state alone with state and guidance over all pairs and without the pairs in which either run reached the limit (counts, difference, its
95% percentile bootstrap over whole questions, discordant pairs and the exact McNemar p without adjustment), the pairs left out, and, per condition, the answers that
use a document with a status note and break it, apart for the runs that reached the limit and for the other runs. Prints the result.
"""

from pathlib import Path

from . import guidance_analysis as A

RESULTS = Path(__file__).resolve().parents[2] / "results"
E6 = RESULTS / "runs" / "e6"
GUIDANCE = E6 / "guidance"


def main() -> int:
    args = {"--inputs": GUIDANCE / "inputs.jsonl.gz", "--verdicts": GUIDANCE / "verdicts_muse.jsonl.gz", "--verdicts2": GUIDANCE / "verdicts_glm.jsonl.gz",
            "--results": E6 / "results.jsonl.gz", "--nostate": GUIDANCE / "nostate_runs.jsonl.gz", "--stored": RESULTS / "e6.json"}
    drop = set(A.read_drop_list(str(E6 / "drop_questions.txt")))
    ans, sets, runs, _, _ = A.load_all({k: str(v) for k, v in args.items()}, drop)
    A.attach(ans, sets)
    last, _ = A.last_and_first(runs)
    limit = {(A.pair_of_run(r), r["condition"]) for r in last if r["stop_reason"] == "step_limit_then_answered"}
    a, b = "filtering", "filtering_guidance"
    for model, label, _t in A.AGENTS:
        first = [x for x in ans if x["model"] == model and x["repeat"] == 0]
        by = {(x["pair"], x["condition"]): x for x in first}
        full = A.paired_cell(by, "muse", A.STATUS, a, b, 2000)
        pairs = [p for p, c in by if c == a and (p, b) in by and (A.holds(by[(p, a)], A.STATUS) or A.holds(by[(p, b)], A.STATUS))]
        out = {p for p in pairs if (p, a) in limit or (p, b) in limit}
        cut = A.paired_cell({k: v for k, v in by.items() if k[0] not in out}, "muse", A.STATUS, a, b, 2000)
        print(label)
        for name, d in (("all pairs", full), ("without step-limit pairs", cut)):
            print(" ", name, "pairs", d["pairs"], "questions", d["questions"], "state alone", d["breaks_first"], "guidance", d["breaks_second"],
                  "diff %.2f" % (100 * d["difference"]), "ci %.2f %.2f" % tuple(100 * v for v in d["ci"]), "only_first", d["only_first"],
                  "only_second", d["only_second"], "mcnemar_exact_uncorrected %.3g" % d["p"])
        print("  removed", len(out), "(limit run with state alone", sum((p, a) in limit for p in out), ", with state and guidance",
              sum((p, b) in limit for p in out), ", both", sum((p, a) in limit and (p, b) in limit for p in out), ")")
        for c in (a, b):
            k = n = other_k = other_n = 0
            for x in first:
                if x["condition"] == c:
                    uses, breaks = A.outcome(x, "muse", A.STATUS)
                    if uses:
                        if (x["pair"], c) in limit:
                            n += 1
                            k += breaks
                        else:
                            other_n += 1
                            other_k += breaks
            print("  ", c, "status-note answers: limit runs", k, "of", n, "; other", other_k, "of", other_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
