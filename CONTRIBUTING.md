# Contributing to Geometric Looped Transformers

Read the [research question](README.md) and [roadmap](docs/roadmap.md) first. Documentation fixes, independent checks and well-described failures are useful contributions.

## Choose a contribution

- For a setup or correctness problem, open a bug report with the smallest reproduction you can share.
- For a research change, describe the hypothesis, baseline, controlled variables, compute budget and decision rule in a research proposal.
- For an independent reproduction, cite the exact claim and revision. Include deviations from the original protocol even when the result agrees.

## Prepare a pull request

1. Fork the repository, clone your fork and create a focused branch from the current default branch. Follow the [development guide](docs/development.md).
2. Keep each change reviewable. Separate a change in model behavior from a change in data, optimizer or measurement procedure.
3. Update the relevant guides. When introducing implementation, add typed interfaces and tests for the behavior. Follow the [source](src/geoloop/README.md) and [test](tests/README.md) conventions.
4. Run the [applicable checks](docs/development.md#check-the-setup). Include the commands and outcomes in the pull request. State any checks skipped and the reason. GPU access is optional for CPU contributions.
5. Review `git status --short`, `git diff --check` and the staged diff before committing. Keep credentials, raw data, checkpoints, local environments and generated logs out of Git.

For experiment changes, include the [reproduction details](docs/reproducibility.md), per-seed results and failures. Identify the original source of each external claim. Keep hypotheses and observations distinct. Check redistribution terms before sharing any third-party material. The repository code uses the [MIT license](LICENSE).
