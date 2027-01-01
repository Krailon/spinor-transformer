# Weight-tied baselines

After [setup](../../README.md#setup), uv installs `geoloop` from this directory. Both baselines predict the next byte at each position. The [standalone example](../../examples/tiny_loop.py) remains independent.

## Model

`geoloop.model.LoopedTransformer(ModelConfig)` takes integer IDs of shape `[batch, length]` in 0 through 255. Length must be between one and the configured context. It returns raw logits `[batch, length, 256]`. [Task selection](data.py) pairs every position with the next byte for delayed copy. For register tracking and bracket depth it selects only the final query logits and one separate answer per sequence.

The embedding, prelude, coda and output projection are independent. The core is an ordered list of `K` distinct blocks executed `R` times. Each pass recomputes attention. Defaults give four unique blocks and eight block calls. Changing the cycle count leaves the number of parameters unchanged.

Each block computes bias-free QKV projections, applies adjacent-pair RoPE at base 10,000 to queries and keys, and uses causal scaled dot-product attention. Positions depend only on the byte offset. A SwiGLU MLP reads the attention-updated state. Both substeps follow the same residual convention.

- **Pre-RMSNorm** evaluates each field on a learned RMS-normalized input and adds it to the unnormalized residual stream. A final RMSNorm precedes readout.
- **Post-RMSNorm** starts with unit-length embeddings. For a state `s` and width `D`, the field sees `sqrt(D) * s`. The update is `normalize(s + 0.5 * field / sqrt(D))`. Both substeps restore unit length without an affine gain. Readout sees `sqrt(D) * s`.

Call `model(ids, cycles=R)` to select any positive number of cycles for this forward pass. Omitting the override uses `model.config.cycles`. The trainer selects the depth with [training_cycles](loop.py) before each microbatch. Neither baseline uses dropout or a KV cache.

### Input anchoring

With positive `model.anchor_strength` (λ), the model computes a unit direction `a` for each token by normalizing the prelude output along the feature dimension. It forms `λ * sqrt(D) * a` once per forward pass and adds that same tensor to the MLP output in every shared block on every cycle. Gradients from differentiable cycles flow back to the prelude. Attention, prelude and coda receive no direct injection.

For attention-updated state `s` and MLP output `f`, the two updates are

- Pre-RMSNorm uses `s + f + λ * sqrt(D) * a`.
- Post-RMSNorm uses `normalize(s + 0.5 * (f / sqrt(D) + λ * a))`.

At the default strength of zero, the model skips anchor computation and addition. Anchoring adds no parameters.

### Truncated backpropagation

In training mode, `model(ids, cycles=R, gradient_cycles=G)` always runs all `R` cycles. If `G` is omitted or covers the full depth, gradients pass through the whole model. Otherwise the first `R - G` cycles run under `torch.no_grad()`. Only their output state is detached. The last `G` cycles use the original live anchor and backpropagate through every block. The coda and readout remain differentiable.

Without anchoring, a truncated microbatch sends no gradients to the embedding or prelude. With gradient accumulation, those parameters can still receive gradients from other microbatches whose depth fits the window. Evaluation uses all requested cycles regardless of the training window.

## Training and validation

`geoloop.config.Config.load(path)` reads the [TOML settings](../../configs/README.md). `geoloop.train.Trainer(config, device)` seeds Python, NumPy and PyTorch and constructs a fresh FP32 model and optimizer. `train_step()` averages microbatch gradients, clips their global norm, performs one AdamW update and advances the learning rate once. The return value is the mean loss in nats per target byte.

`Trainer.save(path)` replaces the checkpoint atomically at an optimizer boundary. `Trainer.resume(path)` requires matching resolved settings and restores the model, AdamW moments, schedule, completed step count, next microbatch cursor and RNG state. Checkpoints include the Git revision when available. There is no mixed-precision scaler or external dataset in Phase 0. See [reproduction details](../../docs/reproducibility.md).

`geoloop.evaluate.evaluate(model, config, batches, *, cycles=None, commands=None, pairs=None)` scores one depth and difficulty without gradients and restores the model's training mode. It returns loss and top-1 accuracy over scored targets. This single-result API defaults to 32 writes for register tracking or 32 pairs for bracket depth. Set `commands` or `pairs` respectively to select another supported length.

`geoloop.evaluate.evaluate_sweep(model, config, batches=20, *, depths=DEFAULT_DEPTHS, warmup=2, commands=None, pairs=None)` returns a list of `DepthMetrics` ordered by length and then by requested depth. Sweeps cover every difficulty unless restricted by `commands` or `pairs`. Each row adds block evaluations, throughput, batch latency and peak CUDA allocation. See the [measurement protocol](../../docs/reproducibility.md#depth-evaluation) for units and CLI examples.
