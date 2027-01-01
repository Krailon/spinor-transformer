# Planned model package

This directory reserves the `geoloop` namespace. No Python package is installed yet. See the [module plan](../../README.md#proposed-repository-layout) and [Phase 0](../../docs/roadmap.md) for the first implementation.

Keep field computation independent of the state update. Share the same core parameter objects across cycles and keep the original anchor accessible. Separate attention, loop policy, data sampling and optimization so each can be tested independently.

Document tensor shapes, units, precision and gradient paths at module boundaries. Use typed public interfaces and avoid import-time device selection, data loading and random initialization. Add packaging metadata when the package is ready to install.
