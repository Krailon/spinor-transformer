# Experiment configurations

Reserve this directory for versioned TOML inputs once a configuration loader exists. The [pilot table](../README.md#first-training-configuration) is the current design. There is no active training configuration yet.

Name files by phase, task and comparison arm. Define model dimensions, update convention, optimizer, batch and accumulation, training budget, depth schedule, seed and data manifest. State units for every budget. Keep machine paths, credentials and device selection outside shared configs.

For a controlled comparison, identify the baseline and list the settings that differ. Preserve the resolved configuration with each [run record](../docs/reproducibility.md#run-record-for-future-experiments).
