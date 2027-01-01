# Research reports

Reserve this directory for reviewed, versioned summaries. The [README evidence](../README.md#evidence) currently contains the prototype observations and external replication targets.

Use a descriptive Markdown filename with the phase and comparison. Give each report the following sections.

1. **Question and decision rule** — Hypothesis, primary endpoint, useful effect threshold and predeclared comparisons.
2. **Protocol** — Code revision, commands, resolved configs, data manifests, hardware, seeds, tuning and compute budgets.
3. **Results** — Per-seed values and units, paired differences, uncertainty, failures and exceptions. Include measured costs alongside quality.
4. **Interpretation** — Limitations, deviations, alternative explanations and the next decision.
5. **Reproduction** — Artifact locations and checksums where redistribution permits. Link to the [run record](../docs/reproducibility.md).

Keep compact tables and figures with the report. Local logs, checkpoints and profiler traces belong under `runs/<run_id>/`.
