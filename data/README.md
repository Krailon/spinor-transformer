# Data and manifests

No corpus is included. Begin with deterministic synthetic sequences. Record the generator revision, seed, difficulty settings and split membership. Keep held-out examples disjoint from training examples.

Keep raw and processed files local under this directory. Only this guide and files under `manifests/` are eligible for tracking here. Keep manifests small and review them for sensitive data.

For text, record source URLs, retrieval dates, licensing and usage terms, encoding, transformations and SHA-256 checksums of the original and processed bytes. Deduplicate across splits and assign documents to splits before creating windows. Freeze validation and test document IDs and byte offsets in manifests.

Each length-`L` example uses `L+1` contiguous bytes from one document. Feed the first `L` bytes and score the last `L`. Track which offsets were scored so all comparisons use identical targets. Reserve the test split until the protocol is frozen. See the [data plan](../README.md#first-training-configuration).
