# Research roadmap

**Current stage — Phase 2, step 1.** The [sphere updates](../src/geoloop/README.md#sphere-updates) implement normalized addition, saturation-matched clipping and the bounded Möbius boost. [Geometry tests](../tests/test_geometry.py) check each operation independently. Next, connect these updates to the spherical Transformer while keeping field scaling and anchoring identical. Paired quality and inference cost measurements remain pending.

The [research design](../README.md#experiments) defines the comparisons. Each phase should first satisfy the applicable [checks before scaling](../README.md#required-checks-before-scaling). Record negative and inconclusive findings, including when they end a line of investigation.

| Phase | Work | Evidence for the next decision |
|---|---|---|
| 0 · Baselines | Build the tied causal Pre-RMSNorm model, then a spherical Post-RMSNorm control. Begin with deterministic synthetic data. | Both learn. Verify masking, finite gradients, parameter reuse and uninterrupted versus resumed runs. |
| 1 · Depth | Compare fixed and random depth, input anchoring, full and truncated gradients. | Verify the live anchor path. Measure in-range and extrapolated performance with each control. |
| 2 · Geometry | Compare normalized addition, saturation-matched clipping and the bounded Möbius update. | Test FP64 invariants and gradients. Compare paired quality at matched cost, including independent confirmation of any gain. |
| 3 · Rotation | Add fixed, learned and field-aligned rotations in separate experiments. | Compare length and state-tracking generalization with zero rotation and projected Euler. |
| 4 · Rates | Compare learned token-dependent rates with constants and fixed schedules. | Check parameter-matched controls, rate distributions and repeated seeds. |
| 5 · Halting | Test prefix-safe geometric stopping, then a learned stopping head. | Check leakage and oscillation. Compare median and tail latency at matched quality including readouts. |
| 6 · Attention | Evaluate full attention, ordinary 2:1 grouped queries and chiral pairing. | Verify cache parity across depths and measure cache size, quality and decoding latency. |
| 7 · State space | Compare one sphere, per-head spheres and a ball. | Assess whether radial complexity improves held-out hierarchy tasks or text. |

For the first depth sweep, evaluate the same targets at 1, 2, 3, 4, 6, 8, 12 and 16 cycles. Use the [pilot settings](../README.md#first-training-configuration) as starting values. Freeze the protocol in [configs](../configs/README.md), record [provenance](reproducibility.md) and publish the outcome in [reports](../reports/README.md). Treat extensions and optimizations as separate changes after reference parity.
