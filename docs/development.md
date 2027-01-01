# Development environment

The repository includes the [Phase 0 package](../src/geoloop/README.md) and an independent [CPU example](../examples/tiny_loop.py). A locked sync installs the package in editable mode through uv_build.

## Install uv

Use Git, a recent glibc-based Linux x86-64 distribution (including WSL2), and uv 0.14.0. The Linux PyTorch wheels require glibc 2.28 or later. The commands below keep uv in an ignored directory inside this checkout and leave your system Python and shell profile alone. Skip installation if `uv --version` already reports 0.14.0.

```bash
git clone https://github.com/Krailon/spinor-transformer.git
cd spinor-transformer
mkdir -p .tools
curl -fsSL https://astral.sh/uv/0.14.0/install.sh -o .tools/install-uv.sh
UV_UNMANAGED_INSTALL="$PWD/.tools/bin" sh .tools/install-uv.sh
export PATH="$PWD/.tools/bin:$PATH"
uv --version
```

In new shells repeat the `export` from the project root, or invoke `.tools/bin/uv` directly. See [uv installation options](https://docs.astral.sh/uv/getting-started/installation/) for other installation methods.

## Select an environment

Run one sync command from the root. uv downloads the interpreter pinned in [`.python-version`](../.python-version) if needed. The default `dev` group includes Ruff, mypy, pytest and Hypothesis.

| Purpose | Command |
|---|---|
| CPU development and CI | `uv sync --locked --extra cpu` |
| NVIDIA development | `uv sync --locked --extra cu132` |
| CPU with plots and TensorBoard | `uv sync --locked --extra cpu --extra experiments` |
| Minimal NVIDIA runtime | `uv sync --locked --extra cu132 --no-dev` |

The [lockfile](../uv.lock) covers both PyTorch builds. Plain `uv sync` omits PyTorch. Selecting both backends is an error. Each sync reconciles `.venv` with the requested extras, so repeat `--extra experiments` to keep those tools. To retain two environments side by side, use `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra cu132` and run `.venv-gpu/bin/python` for GPU work.

Use executables under `.venv/bin/` after syncing. With `uv run`, repeat `--locked` and the selected extras or use `uv run --no-sync` against an already verified environment.

## Check the setup

```bash
uv lock --check
uv pip check
uv pip freeze | grep '^torch=='
.venv/bin/python --version
.venv/bin/ruff check pyproject.toml examples src tests
.venv/bin/ruff format --check examples src tests
.venv/bin/mypy examples src tests
.venv/bin/pytest --version
uv sync --locked --dry-run --extra cu132
```

Expect Python 3.12.16 and either `torch==2.16.0+cpu` or `torch==2.16.0+cu132`. A CUDA dry run lists changes without modifying the environment. See [hardware checks](hardware.md) for device access.

[CI](../.github/workflows/ci.yml) checks all Python files, runs all three CPU example modes and executes the fast CPU test suite on pushes and pull requests. To reproduce those runtime checks locally, use the CPU environment.

```bash
.venv/bin/python examples/tiny_loop.py
.venv/bin/pytest --hypothesis-profile=ci -m "not gpu and not slow"
```

Use `.venv/bin/ruff format src tests` to apply formatting. See [test conventions](../tests/README.md) for markers, replaying failures and longer checks.

## Change dependencies deliberately

1. Edit [`pyproject.toml`](../pyproject.toml). Keep PyTorch builds on their explicit indexes. Keep analysis tools in `experiments` and quality tools in `dev`.
2. Run `uv lock` to resolve the change. For a targeted dependency refresh use `uv lock --upgrade-package NAME`. Review the lockfile diff for unrelated changes, unexpected sources and missing wheels.
3. Repeat the locked CPU install and checks above. Check the CUDA dry run and any affected extras. Record which hardware you exercised.
4. Include the manifest and lockfile changes together. For a Python or uv change, align the version pins, CI and installation guide. For a PyTorch change, update the CPU build check, verify the architecture list and preserve the original baseline's version in historical results.

## Troubleshooting

- **Wrong uv or Python version.** Check `command -v uv`, `uv --version` and `uv python find 3.12.16`. Run `uv python install 3.12.16` if automatic downloads are disabled. Check for shell overrides such as `UV_PYTHON`.
- **Stale lockfile.** Confirm the manifest and lockfile came from the same revision. Resolve intentional changes using the procedure above.
- **Missing PyTorch or unexpected backend.** Repeat the exact sync command with one backend. Check `uv pip freeze` and the path of the interpreter you are running.
- **Restricted network.** First setup needs the Python distribution, PyPI and the selected PyTorch wheel host. Once cached, try `uv sync --offline --locked --extra cpu`. An incomplete cache requires a connected setup.
- **Missing geoloop import.** Sync the selected environment again after switching branches. Use its Python interpreter and pytest executable.
