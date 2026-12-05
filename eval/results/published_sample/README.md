A sample of 451 workflow-file mutants and the workflow files it was drawn on. `evalkit.w1.mutate_published --published` runs it on the current files, `evalkit.coverage.verdicts remap` maps its verdicts to them, and `evalkit.mutate_more` leaves its mutants out of the added set S1.

- `<workflow>.json`: the operator and the changed rule of every mutant of the published sample of that workflow (451 in all), with its hash.
- `workflows/`: the workflow files that sample was made for.
- `survivors.json`: the list of the mutants that survived the standard suite on those files, with the verdict given for each.

`python -m evalkit.w1.mutate_published <workflow> --seed 1 [--limit 60] --new-walks --published eval/results/published_sample/<workflow>.json` runs the sample on the current files (see the module text).
`python -m evalkit.coverage.verdicts remap --verdicts eval/results/published_sample/survivors.json --old-workflows eval/results/published_sample/workflows --out LIST.json` makes the list for the current files.
