# Training depth, input anchoring and gradient windows

| Training depth | Anchor strength | Full gradients | Final two cycles |
|---|---|---|---|
| Fixed at 3 | 0 | [Pre](phase0_copy_pre.toml) · [Post](phase0_copy_post.toml) | [Pre](phase1_fixed_truncated_copy_pre.toml) · [Post](phase1_fixed_truncated_copy_post.toml) |
| Fixed at 3 | 0.1 | [Pre](phase1_fixed_anchor_copy_pre.toml) · [Post](phase1_fixed_anchor_copy_post.toml) | [Pre](phase1_fixed_anchor_truncated_copy_pre.toml) · [Post](phase1_fixed_anchor_truncated_copy_post.toml) |
| Uniform from 2 through 7 | 0 | [Pre](phase1_random_copy_pre.toml) · [Post](phase1_random_copy_post.toml) | [Pre](phase1_random_truncated_copy_pre.toml) · [Post](phase1_random_truncated_copy_post.toml) |
| Uniform from 2 through 7 | 0.1 | [Pre](phase1_random_anchor_copy_pre.toml) · [Post](phase1_random_anchor_copy_post.toml) | [Pre](phase1_random_anchor_truncated_copy_pre.toml) · [Post](phase1_random_anchor_truncated_copy_post.toml) |

The [pilot configurations](../README.md#first-training-configuration) vary normalization, training depth, anchor strength and gradient window. Moving between columns changes only `training.gradient_cycles`. The unanchored, fixed-depth truncated control leaves the embedding and prelude frozen because every microbatch cuts their only gradient path.

## Settings

Both TOML tables are required. Omitted fields use the defaults in [config.py](../src/geoloop/config.py). Unknown keys are rejected.

| Table | Settings |
|---|---|
| `model` | `width` must divide evenly into `heads` with even head dimension. `hidden` sets the SwiGLU inner width. `context` counts bytes. `core_blocks` gives the number of distinct shared blocks and `cycles` the default number of passes. |
| `model` anchor | `anchor_strength` is a finite, nonnegative multiplier on the [prelude direction](../src/geoloop/README.md#input-anchoring). Omitting it or setting it to zero disables anchoring. |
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
