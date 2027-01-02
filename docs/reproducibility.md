# Reproducing the work

## What can be reproduced today

The [CPU prototype](../README.md#run-the-prototype) is a memorization and causality check. The [evidence section](../README.md#evidence) distinguishes prior local observations from claims in the working paper.

1. Check out the revision under study. Follow the [CPU setup](development.md#select-an-environment) and verify the environment.
2. Run `uv run --locked --extra cpu examples/tiny_loop.py` from the repository root. The [script](../examples/tiny_loop.py) resets the seed before each mode so the initial weights and batch match. To repeat one mode in a fresh process, append `--mode post`, `--mode mobius` or `--mode spin`.
3. Use seed 7, one CPU thread, three loops and 80 optimizer steps. Record the initial and final cross-entropy in nats per symbol and the largest absolute deviation of the final state norms from one.
4. The loss should decrease and maximum norm error should be below `1e-4`. The suffix perturbation must leave the logits at the first eight positions unchanged within `atol=rtol=1e-5`. The rounded observations in the README provide context. Small floating-point differences are expected.

## Fixed and random depth

To isolate anchoring, select [paired configurations](../configs/README.md) with the same normalization and depth policy. Only `model.anchor_strength` changes. Initialization, bytes and sampled depths remain paired. Earlier checkpoints default to zero strength. Resuming requires the same strength, including when the original checkpoint omitted the setting.

To isolate truncation, change only `training.gradient_cycles`. Record both forward depth and the number of differentiable cycles. Earlier checkpoints omit the window and resume with full gradients. A different window requires a new run. Compare gradient values only across identical differentiable windows.

Run `.venv/bin/pytest -m "not gpu"` in the locked CPU environment. With both depth policies, the suite checks that training from a saved optimizer boundary reproduces the same CPU losses, parameters, moments, schedule and RNG draws as uninterrupted execution. It uses one CPU thread and temporary files.

For random training depth, [the sampler](../src/geoloop/loop.py) seeds a local NumPy generator with `[seed, 2, index]`. Streams 0 and 1 supply [training and validation bytes](../data/README.md). The global microbatch index is the saved cursor plus the offset within the current optimizer step. Matching seeds and indices pair depths across architectures without changing the data. Evaluation does not advance the cursor. Phase 0 checkpoints omit the bounds and resume at their original fixed depth.

For replay, retain the original code revision and lockfile with the [configuration](../configs/README.md). The checkpoint contains the resolved configuration and cursor. Synthetic data is regenerated directly from the seed, split and microbatch index. CUDA tests check device execution and restoration of GPU RNG state. Exact replay across different devices, drivers or backends is not guaranteed.

## Shared core geometry

Use the [Phase 2 comparison table](../configs/README.md#shared-core-geometry) to pair runs within each task. With the same seed, the initial weights, input sequences and training depths match. Only the shared blocks change their residual rule. Both bounded updates use the same effective cap of 0.4. Compare Möbius against clipped addition to isolate the effect of the map at matched saturation. Measure cost for each update separately.

Checkpoints and sweep JSON Lines record `config.model.core_update`. An absent setting resolves to `"normalized"`, preserving plain addition for Pre-RMSNorm and normalized addition for Post-RMSNorm. Changing the rule requires a fresh run. A model state dictionary alone cannot identify the rule because all three spherical variants have identical parameter layouts.

## Phase 2 experiment runner

Run from the repository root after [setup](development.md). Preview the matrix first. A dry run validates the selected templates and seeds, lists jobs and exits before device initialization or output creation.

```bash
.venv/bin/python -m geoloop.experiment --dry-run
.venv/bin/python -m geoloop.experiment --tasks register bracket --seeds 17 42 --dry-run
```

The full matrix has three tasks × three updates × three seeds (17, 42, 73). The runner checks that the three [templates](../configs/README.md#shared-core-geometry) for a task differ only in the update. It substitutes each seed and runs normalized, clipped and Möbius in that order. Each training job runs in its own process, followed by a fresh evaluation process. Jobs run sequentially on one device.

### Running and resuming

The following commands perform training. Use the first to start a new experiment. Use the second only to continue or verify that same experiment.

```bash
.venv/bin/python -m geoloop.experiment --device cuda --output runs/phase2-pilot
.venv/bin/python -m geoloop.experiment --device cuda --output runs/phase2-pilot --resume
```

Use the corresponding CUDA environment for GPU work. Defaults are CPU, `runs/phase2`, 100 optimizer steps between checkpoint saves and 20 scored validation batches per difficulty and depth. Set `--save-every` or `--batches` to change those counts. Use `--tasks` and `--seeds` to select subsets or additional independent seeds. Each selection keeps all three geometries. Use a fresh output directory for each distinct protocol.

Repeat the original options with `--resume`. The runner compares the resolved jobs, source and dependency hashes, environment and measurement settings against the manifest. It verifies completed artifacts by SHA-256 and skips those jobs. Training resumes at the last saved optimizer boundary, or starts from the seed if no checkpoint exists. A finished checkpoint needs only evaluation. An incomplete sweep restarts in a new attempt directory. An error stops the queue. Inspect `status.json` and the attempt logs before resuming.

### Artifacts and interpretation

| Path under the experiment directory | Contents |
|---|---|
| `manifest.json`, `source/` | Command, Git revision and status, resolved jobs, runtime details, hashes and a snapshot of package sources, project metadata and lockfile |
| `status.json` | Current job, failure or completion state for the queue |
| `<task>-<update>-<seed>/` | Resolved `config.toml`, atomic `last.pt` checkpoint and a `complete.json` index once the job succeeds |
| `attempt-NNNN/` within a job | Stage status, worker commands and logs, training and validation cycle diagnostics, and sweep JSON Lines |
| `summary.json` | Aggregated results published after every selected job succeeds |
| `matched_cost.json`, `curves/` | Comparisons at shared latency budgets and an SVG plot for each task and difficulty |

Use the file paths and inclusive training step ranges in `complete.json`. A failed attempt can contain diagnostics for steps beyond its last checkpoint. Ignore those abandoned tails when combining segments. Validation diagnostics use the [untimed replay](#geometry-diagnostics) after the eight-depth sweep.

The full pilot produces 88 summary groups, one per task, difficulty and cycle count. Copy has one difficulty. Register and bracket each have five. For each quality or cost metric, `arms` contains individual seed values, the arithmetic mean and the sample standard deviation divided by the square root of the seed count. Standard error is null with one seed. `paired_differences` uses the same statistics **after** subtracting the two measurements for each seed. For example, a negative `mobius_minus_clipped` for bits per byte favors Möbius. A positive difference for exact match favors Möbius.

The fixed-depth summary holds data and cycle count fixed. Equal cycle counts can have different costs. Use the following analysis to compare quality under a common inference budget.

## Matched-cost comparisons

For each task, length, seed and geometry, select the **largest cycle count** whose measured full-batch `p50_ms` fits the budget, including equality. Only latency and depth enter selection. A deeper model can score worse. Ties and out-of-order timings follow the same rule. All selected points are actual measurements. The budget is an upper bound, so actual latencies can differ.

The default grid starts when every geometry and seed has an affordable depth. It includes every measured latency where any selection subsequently changes. Add specific budgets in milliseconds with `--budgets-ms`. If a requested budget is too small for even one pairing, its entry lists the missing geometries and seeds and has null metrics. A budget larger than all measurements keeps the deepest observed runs.

Each group in `matched_cost.json` contains the task, difficulty, plotted metric and budget points. Look up `metrics.cycles.arms` and `metrics.p50_ms.arms` for the selected depths and actual latencies by seed. The other fields use the same units, paired differences and standard errors as `summary.json`. Curves show mean quality as a step function of budget. Markers and bars show changes in selected depths and ±1 standard error across seeds. With one seed, standard errors are null and bars are omitted. These bars do not quantify timing noise.

### Declaring a pilot endpoint

The following example only validates an illustrative protocol. Choose the endpoint and useful gain for the study before inspecting results.

```bash
.venv/bin/python -m geoloop.experiment --dry-run --device cuda \
  --output runs/phase2-pilot --budgets-ms 5 10 20 \
  --primary-task register --primary-length 64 --primary-budget-ms 10 --min-gain 0.02
```

The runner freezes these options in the manifest when training starts. Repeat them when resuming. The primary budget is included automatically for its chosen difficulty. For register or bracket, specify the command or pair count with `--primary-length`. Gain is the increase in exact-match fraction, so 0.02 means two percentage points. For copy, omit the length and use the reduction in bits per byte.

The verdict is `positive_pilot` only if the mean paired gain of Möbius over **each** control strictly exceeds the declared threshold. Equality within floating-point tolerance counts as a tie. Otherwise the status is `threshold_not_met` or `insufficient_coverage`. Without a declaration the verdict is null. This rule screens effect sizes. Confirm a positive result on independent seeds before drawing conclusions.

### Analyzing completed runs

```bash
.venv/bin/python -m geoloop.experiment --output runs/phase2-pilot --analyze-only
.venv/bin/python -m geoloop.experiment --output runs/phase2-pilot --analyze-only --budgets-ms 6 12
```

The first command rebuilds the comparison and curves from the completed manifest and checksum-verified sweeps, including for older experiments without a declared endpoint. It needs the run status, manifest, job completion indexes and sweep files. It launches no workers and requires no GPU. The second command writes a separate report and curves under `exploratory/` with no verdict. Analysis cannot add or change a primary endpoint.

## Geometry diagnostics

Append `--diagnostics-jsonl PATH` to training, single-depth evaluation or a depth sweep. Collection is off by default. Use a new file each time, including when resuming training. Keep the checkpoint, diagnostics and timed sweep outputs at distinct paths.

```bash
.venv/bin/python -m geoloop.train --config configs/phase2_copy_mobius.toml \
  --checkpoint runs/copy-mobius-17/last.pt \
  --diagnostics-jsonl runs/copy-mobius-17/train-cycles.jsonl
.venv/bin/python -m geoloop.evaluate --checkpoint runs/copy-mobius-17/last.pt \
  --sweep 1 4 8 --jsonl runs/copy-mobius-17/sweep.jsonl \
  --diagnostics-jsonl runs/copy-mobius-17/validation-cycles.jsonl
```

Each line covers one complete shared core cycle for a single microbatch. Cycle zero is the prelude output and serves as the reference even when anchor injection is off. Records start at `cycle = 1`. The file includes the resolved configuration, software revision, device, checkpoint path, split, step, zero-based batch index, input length and applicable command or pair count.

Training records the forward and backward passes that produced optimizer update `step`. The global batch index continues from the checkpoint cursor. `cycles` gives the sampled forward depth for that microbatch. Collection adds computation and I/O, so disable it for training speed measurements.

Validation records the saved checkpoint step. After scoring and timing finish, the evaluator regenerates the same validation batches per difficulty and traces one untimed pass at the largest requested depth. All shorter depths share this prefix. For example, the sweep above produces cycles 1–8 once per batch, including intermediate cycles. Warmups produce no records. Match diagnostic `cycle` to sweep `cycles` within the same checkpoint and difficulty.

| Field | Definition |
|---|---|
| `mean_norm_drift`, `max_norm_drift` | Mean and maximum absolute deviation of token state lengths from one. Both are null for Pre-RMSNorm. |
| `angular_step` | Mean cosine distance from the previous cycle. Half the squared distance between unit directions gives the same quantity with better resolution for tiny steps. |
| `two_cycle_distance` | Mean cosine distance to the state two cycles earlier, null on cycle one. Repeated large one-cycle moves with small two-cycle distances suggest oscillation. |
| `anchor_alignment` | Mean cosine similarity to the original prelude direction. |
| `saturation` | Mean effective boost length divided by 0.4 over tokens, blocks and both substeps, including the anchor in the MLP field. Null for unbounded updates. |
| `state_grad_norm` | L2 norm over the entire cycle output gradient for the microbatch loss divided by the accumulation count. Null during validation and for detached cycles. |
| `global_grad_norm` | L2 norm of accumulated parameter gradients immediately before clipping. This one value per optimizer update repeats across its records. Null during validation. |

Geometry means include all token positions, even for tasks scored only at the query. Cosine measurements are null if any contributing vector has zero length. A measured zero gradient is distinct from an unavailable gradient.

## Depth evaluation

Run from the repository root with an existing delayed-copy checkpoint. The first command uses the standard depths of 1, 2, 3, 4, 6, 8, 12 and 16 cycles. The second selects three depths and saves one JSON object per depth in a new file.

```bash
.venv/bin/python -m geoloop.evaluate --checkpoint runs/pre/last.pt --sweep
.venv/bin/python -m geoloop.evaluate --checkpoint runs/pre/last.pt --sweep 3 6 12 \
  --warmup 2 --batches 20 --jsonl runs/pre/depths.jsonl
```

Use `--device cuda` in the [GPU environment](hardware.md) for CUDA measurements. Custom depths must be distinct positive integers. They run in the requested order. For single-depth scoring without timing, use `--cycles N` instead of `--sweep`. Single-depth scoring still defaults to one validation batch at the checkpoint's configured depth.

Each depth starts with two unscored forwards on validation batch zero by default. The evaluator then regenerates the same 20 validation batches at every depth, beginning at index zero. Each batch gets an independent full forward in inference mode. The training depth sampler and gradient window are inactive. Use `--warmup 0` only when cold-start effects are acceptable.

| Field | Definition |
|---|---|
| `bits_per_byte` | Total negative log likelihood in nats divided by scored targets and ln 2. All shifted bytes count. |
| `accuracy` | Fraction of targets whose byte matches the highest logit, including the initial unpredictable bytes. |
| `block_evaluations` | Scored batches × (2 + core blocks × cycles). Each block call processes the full batch. |
| `bytes_per_second` | Scored target bytes divided by total measured forward seconds. |
| `p50_ms`, `p95_ms` | Median and linearly interpolated 95th percentile of full-batch latency, in milliseconds. |
| `peak_cuda_bytes` | Maximum PyTorch memory allocated on the device during any scored forward, including resident model and inputs. CPU records use JSON null. |

The wall clock covers embedding through logits, excluding batch construction, device transfer, warmup and metric computation. CUDA synchronizes before and after each timed forward and resets peak memory statistics before timing. Use an isolated process for memory measurements. This measures teacher-forced full-sequence inference. Autoregressive decoding requires a separate benchmark.

JSON Lines also includes raw counts and totals, checkpoint path and step, resolved configuration, checkpoint and evaluation revisions when available, device, PyTorch build, precision, thread count and sampling settings. Use the same validation seed, shapes, batch count, device and warmup protocol for paired comparisons. Increase the sample count before drawing conclusions about tail latency.

### Register evaluation

The evaluator selects the task saved in the checkpoint. For [register tracking](../data/README.md#register-tracking), the CLI scores 8, 16, 32, 64 and 128 writes separately. The last two lengths are beyond the training range. Use `--commands N` for one of these lengths. Both single-depth scoring and sweeps regenerate identical histories and queries across depths for a given seed, batch size and command count.

Each prompt contributes one answer. `exact_match` is the fraction whose highest logit at the query position selects the correct byte. `nats_per_answer` is the mean cross-entropy over the full vocabulary at those positions. Sweep timing covers the entire prompt and reports `answers_per_second` along with batch latency, block evaluations and CUDA memory. Compare each difficulty separately because longer prompts require more work.

JSON Lines contains one record per command count and depth. The generic fields use the same single-byte answers, so `targets` counts queries, `accuracy` equals `exact_match` and `bytes_per_second` equals `answers_per_second`. Neither throughput field counts prompt bytes. See the [example commands](../configs/README.md#register-tracking).

### Bracket evaluation

The [bracket task](../data/README.md#bracket-depth) measures maximum nesting depth. The CLI reports each length separately at 8, 16, 32, 64 and 128 pairs. Use `--pairs N` to select one. The last two lengths test extrapolation. Model depth (`cycles`) varies independently of the target nesting depth (2–6). Every cycle count sees the same validation prompts for a given seed, batch size and length.

Use a multiple of five examples per length for equal representation of each answer. The default sweep scores 20 batches of two examples with the supplied configurations, giving eight examples per depth label. For untimed scoring, the default is one batch. Use `--batches 5` with the supplied batch size for two examples per label.

Each JSON Lines record describes one `pairs` and `cycles` combination. As in [register evaluation](#register-evaluation), `exact_match` and `nats_per_answer` score the final query over all 256 logits. The timer covers the entire prompt and throughput counts answers per second. See the [example commands](../configs/README.md#bracket-depth).

## Run record for future experiments

Keep local files under `runs/<run_id>/`. Use a unique identifier such as a UTC timestamp, comparison name and seed. Supplement the optional sweep and diagnostic logs with the following run information.

| Record | Minimum information |
|---|---|
| Code | Commit, working tree changes, command, lockfile hash and uv version |
| Environment | OS, CPU, thread count, Python, NumPy, PyTorch build, device, driver and CUDA runtime |
| Execution | Precision, scaling, TF32 and determinism settings, attention backend, compilation, memory and timing method |
| Configuration | Resolved settings including defaults, units, model shape, boost parameterization, anchor location, depth and gradient schedule |
| Data | Manifest and checksums, split rules, example order, offsets, preprocessing revision, target byte count and repeats |
| Randomness | Seeds and generators for Python, NumPy, PyTorch CPU/CUDA, workers, data and depth sampling |
| Outcomes | Per-seed metrics with units and step numbers, failures, deviations and artifact checksums |

Capture the following in the checkout used for the run. Review output for identifying information before publishing it. Preserve a patch or commit for local changes because a dirty status alone cannot reconstruct them.

```bash
git rev-parse HEAD
git status --short
sha256sum uv.lock
uv --version
uv pip freeze
.venv/bin/python -m torch.utils.collect_env
```

Use a resolved TOML config and append-only JSON Lines metrics. Store large checkpoints, logs and profiles outside version control. To verify resumption, persist model, optimizer, scheduler, scaler, RNG states, sampler cursor and configuration at an optimizer boundary. Compare the next examples, depths, losses and parameters with an uninterrupted control.

## Comparisons and interpretation

- Freeze the primary metric, evaluation offsets, useful effect threshold and tuning budget before inspecting test results. Split by document before windowing. Follow the [data conventions](../data/README.md).
- Pair seeds and sample order across arms. Start with 17, 42 and 73 for the pilot. Report individual values, paired differences, uncertainty, failed runs and any exclusions. Use additional independent seeds for confirmation.
- Separate equal-data from equal-compute comparisons. Hold scored targets fixed across depth sweeps. Time warm runs with device synchronization, reporting prefill and decoding separately.
- State numerical tolerances and their rationale before comparing devices. Record any nondeterministic operations. See [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/stable/notes/randomness.html) for limitations across releases and hardware.
- Publish a compact [report](../reports/README.md) linked to the exact revision, data manifest and configuration. Label independent reproductions, local observations and external claims separately.
