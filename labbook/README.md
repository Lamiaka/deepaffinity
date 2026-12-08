# Lab book

One page per experiment, named `NNN-short-name.md`. `da-new <name> --from <config>` creates the
page (from `_template.md`), its config and the index row; see "Running a new experiment" in the
main README.
Link each page to its MLflow run(s) and the git SHA. Record negative results too.

| # | Experiment | Status | Mean F1 | Page |
|---|---|---|---|---|
| 000 | Repo setup and smoke test | done | n/a | [000](000-setup.md) |
| 001 | Preprocessing split (train / eval / infer) | done | n/a | [001](001-preprocessing-split.md) |
| 002 | Amazon 2018 data and variant-copy collapse | done | n/a | [002](002-amazon-data-variant-collapse.md) |
| 003 | Switchable split and `<unk>` label | done | n/a | [003](003-random-cutoff-split-unk.md) |
| 004 | First 5-core run vs heuristics | done | 0.185 (MCV 0.279) | [004](004-first-5core-run.md) |
| 005 | `<unk>` decision rule: abstain vs commit | done | 0.119 to 0.185 | [005](005-unk-decision-rule.md) |
| 006 | Canonical aspect values (normalizer v2) | running | pending | [006](006-value-normalisation.md) |
| 007 | Normalised values + random-cutoff split | to run | pending | [007](007-norm-random-cutoff.md) |
| 008 | Lineage, model registry, promotion gate, serving | done | n/a | [008](008-mlops-lineage-registry.md) |
