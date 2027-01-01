# Hardware compatibility

The reference environment is CPU on Linux x86-64. The same lockfile targets NVIDIA GPUs on Linux x86-64, including supported WSL2 installations. Other platforms can run the standalone [README example](../README.md#run-the-prototype) in a separately documented environment.

## What has been verified

| Environment | Setup check |
|---|---|
| CPython 3.12.16, NumPy 2.6.0, PyTorch 2.16.0+cpu | Locked installation, dependency consistency and PyTorch import on Linux x86-64 |
| GeForce RTX 2080 Ti, 11 GiB, driver 620.70.06, PyTorch 2.16.0+cu132 | Locked installation with experiment tools, dependency consistency, GPU detection and a single-element tensor allocation and readback |

These checks establish environment availability only. Training, memory budgets, speed and numerical agreement across GPUs remain unmeasured.

## NVIDIA targets

The installed CUDA wheel reported `sm_75`, `sm_80`, `sm_86`, `sm_90`, `sm_100` and `sm_120`. The table combines this observation with the [PyTorch release matrix](https://github.com/pytorch/pytorch/blob/v2.16.0/RELEASE.md) and [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus). Only the RTX 2080 Ti was exercised during setup.

| Family | Examples | Compatibility basis |
|---|---|---|
| Turing | RTX 2080 Ti | 7.5 |
| Ampere | A100, RTX 30 series | 8.0, 8.6 |
| Ada Lovelace | RTX 40 series | 8.9 via [8.6 binary compatibility](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html) |
| Hopper | H100 | 9.0 |
| Blackwell | B200, RTX 50 series | 10.0, 12.0 |

Check the exact device, wheel and operator support before a long run. A newer GPU generation may require a newer wheel. Preserve the CPU comparison and record any dependency change.

## Verify an NVIDIA host

Install a driver appropriate for the GPU and CUDA 13.2. NVIDIA lists driver branch 580 as the floor for [CUDA 13.x minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html). Some features require a newer driver. Prefer a current driver with full 13.2 support. Under [WSL2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), use the Windows host driver.

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
uv sync --locked --extra cu132
uv pip check
.venv/bin/python -m torch.utils.collect_env
```

Check for `2.16.0+cu132`, CUDA build 13.2, `Is CUDA available: True` and the expected device. The CUDA version shown by `nvidia-smi` describes driver support. The installed PyTorch build determines the packaged runtime. A separate CUDA compiler is unnecessary for this wheel-based setup.

If the driver cannot see a GPU, check device access in the host, container or WSL2 session before changing Python packages. If PyTorch cannot see a GPU that the driver detects, check the selected wheel and `CUDA_VISIBLE_DEVICES`. Use the CPU setup for reference work while resolving access.

## Portable comparisons

- Start with FP32 and record the TF32 policy, attention backend and any reduced-precision reductions. Use FP64 for small numerical references.
- On Turing, evaluate FP16 with gradient scaling if memory or throughput warrants it. Only enable BF16 after confirming native support on the target device. Keep geometric reductions in FP32 for mixed-precision trials.
- Measure peak allocated memory over a complete optimizer step. Reduce the microbatch and compensate with accumulation to preserve the target byte count. Record both settings. Changing context length changes the experiment.
- Keep the model, data and seed schedule independent of hardware selection. Compare latency on the same device under the same warmup and synchronization protocol. Follow the [run record](reproducibility.md) when reporting hardware differences.
