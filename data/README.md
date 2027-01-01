# Data and manifests

## Delayed copy

The default [delayed-copy task](../src/geoloop/data.py) starts with `delay` independent uniform bytes and repeats that prefix to fill `context + 1` bytes. The first `delay - 1` targets have no previous occurrence guaranteed by the task. All targets contribute to the loss.

Each microbatch uses a local NumPy generator seeded from the training seed, split (0 for training, 1 for validation) and zero-based microbatch index. Validation starts at index zero on every call. Separate random streams can produce identical examples by chance, especially for short delays.

## Register tracking

Each prompt contains writes to four registers A–D and a single query. For example, `A=3 B=7 C=2 D=0 A=9 C=5 D=4 B=1 ?A` has answer `9`. Later writes to other registers leave A unchanged.

| Element | Encoding in decimal bytes |
|---|---|
| Write | Address 16–19 for A–D followed by a value 0–15 |
| Query | One byte 32–35 for A–D |
| Answer | One target byte 0–15, held outside the prompt |

The first four writes initialize each register once in random order. The remaining addresses and all values are drawn uniformly. The queried register is uniform. Resample the write history until the queried register has been overwritten and its last two values differ. The answer is the value of its last write. Noiseless scoring uses the final query position and all 256 logits.

Training draws one length uniformly from 8 through 32 writes per microbatch, including initialization. Validation uses 8, 16, 32, 64 and 128 writes. Each prompt has `2 * commands + 1` input bytes with no padding. The longest prompt requires a context of at least 257.

The [generator](../src/geoloop/data.py) uses local NumPy generators seeded by `[seed, 3, index]` for length and `[seed, 4, split, index, commands]` for content. The index counts microbatches from zero. Split 0 denotes training and split 1 validation. To guarantee disjoint histories even across seeds and queries, hash the encoded writes alone with SHA-256. Accept a history for validation if the first digest byte is below 128 and for training otherwise. Repeats within a split are possible.

## Bracket depth

The prompt contains a balanced string of ASCII parentheses followed by `?` (bytes 40, 41 and 63 respectively). The answer is the maximum number of simultaneously open parentheses. For example, `(()())?` has answer 2. The target is a single integer byte from 2 through 6, held outside the prompt. Only the query position contributes to loss over all 256 logits.

Training samples 8–32 pairs uniformly per microbatch and a maximum depth uniformly per example. Validation uses 8, 16, 32, 64 and 128 pairs. Each prompt occupies `2 * pairs + 1` bytes without padding. The longest needs context ≥ 257.

The [generator](../src/geoloop/data.py) counts valid completions for each remaining length, current balance, requested maximum and whether that maximum has been reached. It samples an integer rank uniformly among those completions and decodes it with `(` ordered before `)`. This allows even long strings with shallow nesting. Hash the parentheses alone with SHA-256. A first digest byte below 128 assigns the string to validation. Otherwise it belongs to training. Resample the rank until the split matches, keeping the depth fixed. Strings can repeat within a split.

Each stream uses a local Python `random.Random` instance with the following string seed. Indices start at zero.

| Stream | Seed template |
|---|---|
| Training pair count | `bracket/length/{seed}/{index}` |
| Training depth and rank draws, or validation ranks | `bracket/{split}/{seed}/{index}/{pairs}` with split `train` or `validation` |
| Validation depth permutation | `bracket/labels/{seed}/{group}` |

For validation, divide the example number `index * batch_size + row` by five. The quotient selects the group and the remainder selects a position in its shuffled depths. Each complete group covers all five answers once in the same order across lengths.

## Future corpora

Keep raw and processed files local under this directory. Only this guide and files under `manifests/` are eligible for tracking here. Keep manifests small and review them for sensitive data.

For text, record source URLs, retrieval dates, licensing and usage terms, encoding, transformations and SHA-256 checksums of the original and processed bytes. Deduplicate across splits and assign documents to splits before creating windows. Freeze validation and test document IDs and byte offsets in manifests.

Each length-`L` example uses `L+1` contiguous bytes from one document. Feed the first `L` bytes and score the last `L`. Track which offsets were scored so all comparisons use identical targets. Reserve the test split until the protocol is frozen. See the [data plan](../README.md#first-training-configuration).
