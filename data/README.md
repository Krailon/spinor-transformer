# Data and manifests

Phase 0 uses [deterministic delayed copy](../src/geoloop/data.py). Each sequence starts with `delay` independent uniform bytes and repeats that prefix to fill `context + 1` bytes. The first `delay - 1` targets have no previous occurrence guaranteed by the task. All targets contribute to the loss.

Each microbatch uses a local NumPy generator seeded from the training seed, split (0 for training, 1 for validation) and zero-based microbatch index. Validation starts at index zero on every call. Separate random streams can produce identical examples by chance, especially for short delays.

## Future corpora

Keep raw and processed files local under this directory. Only this guide and files under `manifests/` are eligible for tracking here. Keep manifests small and review them for sensitive data.

For text, record source URLs, retrieval dates, licensing and usage terms, encoding, transformations and SHA-256 checksums of the original and processed bytes. Deduplicate across splits and assign documents to splits before creating windows. Freeze validation and test document IDs and byte offsets in manifests.

Each length-`L` example uses `L+1` contiguous bytes from one document. Feed the first `L` bytes and score the last `L`. Track which offsets were scored so all comparisons use identical targets. Reserve the test split until the protocol is frozen. See the [data plan](../README.md#first-training-configuration).
