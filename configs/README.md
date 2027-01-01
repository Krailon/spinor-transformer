# Phase 0 settings

[Pre-RMSNorm](phase0_copy_pre.toml) and [Post-RMSNorm](phase0_copy_post.toml) differ only in `model.norm`. The files describe the [pilot size](../README.md#first-training-configuration). The [correctness tests](../tests/README.md) use much smaller models. Loading a configuration does not start training.

## Settings

Both TOML tables are required. Omitted fields use the defaults in [config.py](../src/geoloop/config.py). Unknown keys are rejected.

| Table | Settings |
|---|---|
| `model` | `width` must divide evenly into `heads` with even head dimension. `hidden` sets the SwiGLU inner width. `context` counts bytes. `core_blocks` gives the number of distinct shared blocks and `cycles` the fixed number of passes. |
| `training` | `seed` controls initialization and sampling. `delay` is the repeated prefix length in bytes. `batch_size` counts sequences per microbatch and `accumulation` counts microbatches per update. `steps` is the total number of optimizer updates. |
| `training` optimizer | `learning_rate` is the peak AdamW rate. `weight_decay` applies to all parameters. `clip_norm` is the global gradient norm limit. |

AdamW uses betas (0.9, 0.95). The first 5% of steps, rounded up, warm up linearly to the peak. Cosine decay reaches 10% of peak on the last update. A one-step budget uses the peak rate.

## Commands for future runs

From the repository root after [setup](../README.md#setup), these commands train a pilot and evaluate its checkpoint. Use a distinct checkpoint path for each configuration.

```bash
.venv/bin/python -m geoloop.train --config configs/phase0_copy_pre.toml --checkpoint runs/pre/last.pt
.venv/bin/python -m geoloop.evaluate --checkpoint runs/pre/last.pt --batches 8
```

Training saves every 100 optimizer steps and at completion. Change the interval with `--save-every N`. Append `--resume` to the training command to continue an interrupted run from its last save. The total budget stays fixed. A fresh run refuses an existing checkpoint.

For NVIDIA, use the [CUDA environment](../docs/hardware.md) and append `--device cuda` to both commands. CPU is the default. Hardware selection stays outside the experiment configuration.
