# Weight-tied baselines

After [setup](../../README.md#setup), uv installs `geoloop` from this directory. Both baselines predict the next byte at each position. The [standalone example](../../examples/tiny_loop.py) remains independent.

## Model

`geoloop.model.LoopedTransformer(ModelConfig)` takes integer IDs of shape `[batch, length]` in 0 through 255. Length must be between one and the configured context. It returns raw logits `[batch, length, 256]`. The data loader shifts the targets once.

The embedding, prelude, coda and output projection are independent. The core is an ordered list of `K` distinct blocks executed `R` times. Each pass recomputes attention and retains the full gradient path. Defaults give four unique blocks and eight block calls. Changing the cycle count leaves the number of parameters unchanged.

Each block computes bias-free QKV projections, applies adjacent-pair RoPE at base 10,000 to queries and keys, and uses causal scaled dot-product attention. Positions depend only on the byte offset. A SwiGLU MLP reads the attention-updated state. Both substeps follow the same residual convention.

- **Pre-RMSNorm** evaluates each field on a learned RMS-normalized input and adds it to the unnormalized residual stream. A final RMSNorm precedes readout.
- **Post-RMSNorm** starts with unit-length embeddings. For a state `s` and width `D`, the field sees `sqrt(D) * s`. The update is `normalize(s + 0.5 * field / sqrt(D))`. Both substeps restore unit length without an affine gain. Readout sees `sqrt(D) * s`.

Call `model(ids, cycles=R)` to select any positive number of cycles for this forward pass. Omitting the override uses `model.config.cycles`. The trainer selects the depth with [training_cycles](loop.py) before each microbatch. Both baselines retain full gradients with no dropout or KV cache.

### Input anchoring

With positive `model.anchor_strength` (λ), the model computes a unit direction `a` for each token by normalizing the prelude output along the feature dimension. It forms `λ * sqrt(D) * a` once per forward pass and adds that same tensor to the MLP output in every shared block on every cycle. Gradients from all these uses flow back to the prelude. Attention, prelude and coda receive no direct injection.

For attention-updated state `s` and MLP output `f`, the two updates are

- Pre-RMSNorm uses `s + f + λ * sqrt(D) * a`.
- Post-RMSNorm uses `normalize(s + 0.5 * (f / sqrt(D) + λ * a))`.

At the default strength of zero, the model skips anchor computation and addition. Anchoring adds no parameters.

## Training and validation

`geoloop.config.Config.load(path)` reads the [TOML settings](../../configs/README.md). `geoloop.train.Trainer(config, device)` seeds Python, NumPy and PyTorch and constructs a fresh FP32 model and optimizer. `train_step()` averages microbatch gradients, clips their global norm, performs one AdamW update and advances the learning rate once. The return value is the mean loss in nats per target byte.

`Trainer.save(path)` replaces the checkpoint atomically at an optimizer boundary. `Trainer.resume(path)` requires matching resolved settings and restores the model, AdamW moments, schedule, completed step count, next microbatch cursor and RNG state. Checkpoints include the Git revision when available. There is no mixed-precision scaler or external dataset in Phase 0. See [reproduction details](../../docs/reproducibility.md).

`geoloop.evaluate.evaluate(model, config, batches, cycles=None)` scores a fixed validation prefix without gradients and restores the model's training mode. The optional keyword `cycles` overrides the depth for every validation batch. It returns total negative log likelihood in nats, scored target count and bits per byte. Every shifted target counts, including the initial unpredictable bytes.
