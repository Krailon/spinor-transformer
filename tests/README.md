# Test conventions

The suite covers configuration, delayed-copy sampling, attention and gradient parity, masking, both normalization conventions, shared gradients, fixed-batch learning, accumulation, validation and checkpoint replay. [Depth tests](test_depth.py) verify paired sampling, per-microbatch block calls, explicit evaluation depth and Phase 0 compatibility. The [README checklist](../README.md#required-checks-before-scaling) also includes later phases.

[Anchor tests](test_anchor.py) verify the MLP update equations, reuse of one anchor per forward pass and the separate gradient path into the prelude. [Truncation tests](test_truncation.py) compare logits and gradients with a reference that cuts the recurrent state at the same cycle boundary. Checkpoint replay and CUDA smoke tests cover full and truncated gradients with both anchor settings at fixed and random depths.

[Evaluation tests](test_evaluate.py) check identical validation inputs across depths, single-depth parity, model state restoration, JSON Lines output and CUDA execution. A controlled clock checks throughput and latency calculations without assuming any particular hardware speed.

[Register tests](test_register.py) replay generated commands through an independent interpreter, check split membership and verify that only query logits contribute to training loss. They also check causality, resume, per-difficulty scoring and CUDA sweeps.

[Bracket tests](test_bracket.py) parse prompts with an independent stack and verify the maximum depth, balanced validation labels and split assignment. They also check query-only gradients, checkpoint replay, exact-match and cross-entropy calculations, JSON Lines output and CUDA sweeps.

[Geometry tests](test_geometry.py) check prototype parity, unit norms, zero-step identity, orthogonal covariance and inversion of a fixed boost. They check FP64 derivatives and verify that halving a small step reduces the difference between the boost and each control by approximately four. CPU and CUDA cases cover tiny, nearly opposite and saturated steps in FP32 and FP64.

[Core update tests](test_core_update.py) compare matched configurations, initial weights and prelude and coda outputs. [Model tests](test_model.py) check FP64 derivatives through a complete cycle, unit norms, causality and shared gradients. The training, checkpoint and evaluation suites cover Pre-RMSNorm and all three spherical updates.

[Diagnostic tests](test_diagnostics.py) use known oscillating states, saturated fields and independently retained gradients. They check exact forward and backward parity, pre-clipping norms, checkpoint replay and separation of validation traces from timed sweeps on CPU and CUDA.

[Runner tests](test_experiment.py) validate the 27-job dry run and aggregate synthetic sweep records for every difficulty. Temporary two-step configurations exercise the training and evaluation subprocesses on CPU and CUDA. Recovery tests interrupt training, fail evaluation, verify replay and check that corrupt artifacts and changed protocols prevent reuse.

[Matched-cost tests](test_matched_cost.py) check latency ties, out-of-order measurements, missing coverage, paired differences, primary endpoint rules and SVG uncertainty bars. The runner suite also checks byte-for-byte report replay and separation of exploratory budgets from the original verdict.

- Keep fast deterministic tests on CPU. Mark cases requiring a CUDA device with `gpu` and expensive cases with `slow`. Make GPU-specific setup safe to collect in a CPU-only environment.
- Use pytest for explicit examples and regressions. Use Hypothesis for randomized invariants, with bounded shapes and explicit degenerate cases. CI selects the built-in `ci` profile. Preserve failing examples as regression cases and record any replay seed and Hypothesis version.
- Compare geometric identities and gradients against FP64 references. State absolute and relative tolerances with a reason. Test suffix perturbations, parameter reuse and checkpoint resumption before interpreting training results.

Run from the project root with the appropriate [environment](../docs/development.md). GPU tests use temporary checkpoints, exercise both baselines and skip if CUDA is unavailable. If you use a separate GPU environment, substitute `.venv-gpu/bin/pytest` in the GPU command.

| Coverage | Command |
|---|---|
| Fast CPU checks | `.venv/bin/pytest --hypothesis-profile=ci -m "not gpu and not slow"` |
| All CPU checks | `.venv/bin/pytest -m "not gpu"` |
| GPU checks on a CUDA host | `.venv/bin/pytest -m gpu` |
| Replay a reported seed | `.venv/bin/pytest --hypothesis-seed=SEED` |
