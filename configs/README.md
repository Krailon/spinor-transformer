# Transformer configurations

## Shared core geometry

Within each row, only `model.core_update` changes. All three settings use Post-RMSNorm, seed 17, training depths 2–7, anchor strength 0.1 and a two-cycle gradient window. The normalized configurations reproduce the corresponding Phase 1 settings.

The [experiment runner](../docs/reproducibility.md#phase-2-experiment-runner) validates each row and expands the files across seeds 17, 42 and 73. It writes a resolved TOML file per job and leaves these templates untouched.

| Task | Normalized addition | Clipped addition | Bounded Möbius boost |
|---|---|---|---|
| Delayed copy | [Normalized](phase2_copy_normalized.toml) | [Clipped](phase2_copy_clipped.toml) | [Möbius](phase2_copy_mobius.toml) |
| Register tracking | [Normalized](phase2_register_normalized.toml) | [Clipped](phase2_register_clipped.toml) | [Möbius](phase2_register_mobius.toml) |
| Bracket depth | [Normalized](phase2_bracket_normalized.toml) | [Clipped](phase2_bracket_clipped.toml) | [Möbius](phase2_bracket_mobius.toml) |

Use a separate checkpoint and sweep file for each task, update and seed. For example, after [setup](../README.md#setup), run

```bash
.venv/bin/python -m geoloop.train --config configs/phase2_copy_mobius.toml \
  --checkpoint runs/copy-mobius-17/last.pt
.venv/bin/python -m geoloop.evaluate --checkpoint runs/copy-mobius-17/last.pt \
  --sweep --jsonl runs/copy-mobius-17/sweep.jsonl
```

The evaluator restores the update from the checkpoint. See the [comparison protocol](../docs/reproducibility.md#shared-core-geometry). Append `--diagnostics-jsonl PATH` to either command to record [per-cycle measurements](../docs/reproducibility.md#geometry-diagnostics) in a separate file.

## Delayed copy

| Training depth | Anchor strength | Full gradients | Final two cycles |
|---|---|---|---|
| Fixed at 3 | 0 | [Pre](phase0_copy_pre.toml) · [Post](phase0_copy_post.toml) | [Pre](phase1_fixed_truncated_copy_pre.toml) · [Post](phase1_fixed_truncated_copy_post.toml) |
| Fixed at 3 | 0.1 | [Pre](phase1_fixed_anchor_copy_pre.toml) · [Post](phase1_fixed_anchor_copy_post.toml) | [Pre](phase1_fixed_anchor_truncated_copy_pre.toml) · [Post](phase1_fixed_anchor_truncated_copy_post.toml) |
| Uniform from 2 through 7 | 0 | [Pre](phase1_random_copy_pre.toml) · [Post](phase1_random_copy_post.toml) | [Pre](phase1_random_truncated_copy_pre.toml) · [Post](phase1_random_truncated_copy_post.toml) |
| Uniform from 2 through 7 | 0.1 | [Pre](phase1_random_anchor_copy_pre.toml) · [Post](phase1_random_anchor_copy_post.toml) | [Pre](phase1_random_anchor_truncated_copy_pre.toml) · [Post](phase1_random_anchor_truncated_copy_post.toml) |

The [pilot configurations](../README.md#first-training-configuration) vary normalization, training depth, anchor strength and gradient window. Moving between columns changes only `training.gradient_cycles`. The unanchored, fixed-depth truncated control leaves the embedding and prelude frozen because every microbatch cuts their only gradient path.

## Register tracking

The [Pre-RMSNorm](phase1_random_anchor_truncated_register_pre.toml) and [Post-RMSNorm](phase1_random_anchor_truncated_register_post.toml) configurations use the same seed, random depth, anchor strength 0.1 and two-cycle gradient window. They differ only in normalization. Each microbatch uses one command count. With the supplied batch size and accumulation, one update scores 16 answers. The delayed-copy byte budget does not apply.

After [setup](../README.md#setup), use a distinct checkpoint for each task and model. For example, these commands train a register model and evaluate a saved checkpoint.

```bash
.venv/bin/python -m geoloop.train --config configs/phase1_random_anchor_truncated_register_pre.toml \
  --checkpoint runs/register-pre/last.pt
.venv/bin/python -m geoloop.evaluate --checkpoint runs/register-pre/last.pt --sweep \
  --jsonl runs/register-pre/sweep.jsonl
```

An unrestricted sweep emits 40 rows across five command counts and eight depths. Add `--commands 64` to evaluate just that difficulty, or use `--cycles 3` in place of `--sweep` for untimed scoring. See the [register evaluation protocol](../docs/reproducibility.md#register-evaluation).

## Bracket depth

The [Pre-RMSNorm](phase1_random_anchor_truncated_bracket_pre.toml) and [Post-RMSNorm](phase1_random_anchor_truncated_bracket_post.toml) configurations use the same settings as the register pair with `task = "bracket"`. Each update scores 16 answers. The [generator](../data/README.md#bracket-depth) samples 8–32 pairs per training microbatch.

```bash
.venv/bin/python -m geoloop.train --config configs/phase1_random_anchor_truncated_bracket_pre.toml \
  --checkpoint runs/bracket-pre/last.pt
.venv/bin/python -m geoloop.evaluate --checkpoint runs/bracket-pre/last.pt --sweep \
  --jsonl runs/bracket-pre/sweep.jsonl
```

The full sweep emits 40 rows across five pair counts and eight model depths. Add `--pairs 64` to restrict the length. For untimed scoring use `--cycles 3 --batches 5` in place of `--sweep` and omit `--jsonl`. See [bracket evaluation](../docs/reproducibility.md#bracket-evaluation).

## Settings

Both TOML tables are required. Omitted fields use the defaults in [config.py](../src/geoloop/config.py). Unknown keys are rejected.

| Table | Settings |
|---|---|
| `model` | `width` must divide evenly into `heads` with even head dimension. `hidden` sets the SwiGLU inner width. `context` counts bytes. `core_blocks` gives the number of distinct shared blocks and `cycles` the default number of passes. |
| `model` anchor | `anchor_strength` is a finite, nonnegative multiplier on the [prelude direction](../src/geoloop/README.md#input-anchoring). Omitting it or setting it to zero disables anchoring. |
| `model` geometry | `core_update` selects the [shared spherical update](../src/geoloop/README.md#sphere-updates). The default `"normalized"` preserves both original baselines. The alternatives `"clipped"` and `"mobius"` require `norm = "post"`. |
| `training` task | `task = "copy"` is the default for older configurations and checkpoints. Only delayed copy uses `delay`. Both `"register"` and `"bracket"` require context ≥ 257. |
| `training` depth | Omit both bounds for fixed `model.cycles`. Set `min_cycles` and `max_cycles` together to draw one integer uniformly per microbatch, including both endpoints. Both must be positive and the minimum cannot exceed the maximum. |
| `training` gradients | Omit `gradient_cycles` for full backpropagation. A positive integer limits gradients to that many final core cycles. Shorter or equal depths retain full gradients. Evaluation ignores this setting. |
| `training` | `seed` controls initialization and sampling. `delay` is the repeated prefix length in bytes. `batch_size` counts sequences per microbatch and `accumulation` counts microbatches per update. `steps` is the total number of optimizer updates. |
| `training` optimizer | `learning_rate` is the peak AdamW rate. `weight_decay` applies to all parameters. `clip_norm` is the global gradient norm limit. |

AdamW uses betas (0.9, 0.95). The first 5% of steps, rounded up, warm up linearly to the peak. Cosine decay reaches 10% of peak on the last update. A one-step budget uses the peak rate.

## Commands for future runs

From the repository root after [setup](../README.md#setup), these commands train a pilot and evaluate its checkpoint. Use a distinct checkpoint path for each configuration.

```bash
.venv/bin/python -m geoloop.train --config configs/phase0_copy_pre.toml --checkpoint runs/pre/last.pt
.venv/bin/python -m geoloop.evaluate --checkpoint runs/pre/last.pt --batches 8
```

For a different depth or anchor setting, use the corresponding config above and a fresh checkpoint path. Evaluation preserves the saved anchor strength. Append `--cycles 12` to override `model.cycles` for one evaluation, or use [`--sweep`](../docs/reproducibility.md#depth-evaluation) to compare multiple fixed depths on the same validation prefix. Both work with Phase 0 checkpoints.

Training saves every 100 optimizer steps and at completion. Change the interval with `--save-every N`. Append `--resume` to the training command to continue from its last save with the same configuration, including depth bounds. The total budget stays fixed. A fresh run refuses an existing checkpoint.

For NVIDIA, use the [CUDA environment](../docs/hardware.md) and append `--device cuda` to both commands. CPU is the default. Hardware selection stays outside the experiment configuration.
