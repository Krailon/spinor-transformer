# Test conventions

The suite is currently empty. The [README checklist](../README.md#required-checks-before-scaling) defines the planned correctness checks. CI enables test execution when a file matching `test_*.py` or `*_test.py` appears under this directory.

- Keep fast deterministic tests on CPU. Mark cases requiring a CUDA device with `gpu` and expensive cases with `slow`. Make GPU-specific setup safe to collect in a CPU-only environment.
- Use pytest for explicit examples and regressions. Use Hypothesis for randomized invariants, with bounded shapes and explicit degenerate cases. CI selects the built-in `ci` profile. Preserve failing examples as regression cases and record any replay seed and Hypothesis version.
- Compare geometric identities and gradients against FP64 references. State absolute and relative tolerances with a reason. Test suffix perturbations, parameter reuse and checkpoint resumption before interpreting training results.

After tests exist, run the following from the project root with the appropriate [environment](../docs/development.md).

| Coverage | Command |
|---|---|
| Fast CPU checks | `.venv/bin/pytest --hypothesis-profile=ci -m "not gpu and not slow"` |
| All CPU checks | `.venv/bin/pytest -m "not gpu"` |
| GPU checks on a CUDA host | `.venv/bin/pytest -m gpu` |
| Replay a reported seed | `.venv/bin/pytest --hypothesis-seed=SEED` |
