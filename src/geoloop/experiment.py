"""Run the matched Phase 2 pilot sequentially, with isolated training and evaluation."""

import argparse
import fcntl
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .aggregate import UPDATES, Row, read_sweep, summarize
from .checkpoint import load_checkpoint, revision
from .config import Config
from .curves import curve_svg
from .evaluate import DEFAULT_BATCHES, DEFAULT_DEPTHS, DEFAULT_WARMUP
from .matched_cost import analyze, policy

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
TASKS = ("copy", "register", "bracket")
SEEDS = (17, 42, 73)


def matrix(tasks: Sequence[str], seeds: Sequence[int]) -> dict[str, Config]:
    """Load the actual pilot files and ensure only the intended factors vary."""
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError("expected distinct Phase 2 tasks")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct seeds")
    jobs = {}
    for task in tasks:
        control = Config.load(CONFIGS / f"phase2_{task}_normalized.toml")
        if control.training.task != task or control.model.norm != "post":
            raise ValueError(f"wrong Phase 2 control for {task}")
        arms = []
        for update in UPDATES:
            cfg = Config.load(CONFIGS / f"phase2_{task}_{update}.toml")
            if cfg != replace(control, model=replace(control.model, core_update=update)):
                raise ValueError(f"unmatched configuration for {task}/{update}")
            arms.append(cfg)
        for seed in seeds:
            for cfg in arms:
                jobs[f"{task}-{cfg.model.core_update}-{seed}"] = replace(
                    cfg, training=replace(cfg.training, seed=seed)
                )
    return jobs


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _sources() -> dict[str, str]:
    files = [
        ROOT / "uv.lock",
        ROOT / "pyproject.toml",
        *sorted((ROOT / "src/geoloop").glob("*.py")),
    ]
    return {str(p.relative_to(ROOT)): _sha256(p) for p in files}


def _save(path: Path, value: object) -> None:
    """Publish a complete JSON file or leave the previous generation intact."""
    contents = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def _read(path: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def _command(*args: str) -> str | None:
    try:
        return subprocess.check_output(args, cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _environment(device: str) -> Row:
    cuda = device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in this environment")
    uv = shutil.which("uv") or str(ROOT / ".tools/bin/uv")
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "uv": _command(uv, "--version"),
        "threads": torch.get_num_threads(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "driver": _command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
        if cuda
        else None,
        "cuda_build": torch.version.cuda,
        "precision": "float32",
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _toml(config: Config) -> str:
    # Both config tables contain only TOML scalars. Omitted None fields use their defaults.
    lines = []
    for section, values in asdict(config).items():
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {json.dumps(v)}" for key, v in values.items() if v is not None)
        lines.append("")
    return "\n".join(lines)


def _worker(command: list[str], log: Path) -> None:
    with log.open("x", encoding="utf-8") as stream:
        print(json.dumps(command), file=stream, flush=True)
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"worker exited with code {exc.returncode}, see {log}") from exc


def _training_parts(directory: Path, steps: int) -> list[Row]:
    """Index only the committed steps of each attempt, excluding any abandoned tail."""
    starts = [
        (p.parent, _read(p)["start_step"]) for p in sorted(directory.glob("attempt-*/status.json"))
    ]
    parts = []
    for i, (attempt, start) in enumerate(starts):
        stop = starts[i + 1][1] if i + 1 < len(starts) else steps
        if stop < start or (i == 0 and start != 0):
            raise ValueError(f"inconsistent training history in {directory}")
        if stop > start:
            parts.append(
                {
                    "file": f"{attempt.name}/train-cycles.jsonl",
                    "first_step": start + 1,
                    "last_step": stop,
                }
            )
    return parts


def _completed_sweep(
    directory: Path, cfg: Config, device: str, batches: int, *, sweep_only: bool = False
) -> list[Row]:
    record = _read(directory / "complete.json")
    sweep = record["sweep"]
    hashes = record["sha256"]
    if sweep not in hashes:
        raise ValueError(f"missing sweep checksum: {directory}")
    for name in [sweep] if sweep_only else hashes:
        if _sha256(directory / name) != hashes[name]:
            raise ValueError(f"artifact checksum mismatch: {directory / name}")
    return read_sweep(directory / sweep, cfg, device, batches)


def _run_job(directory: Path, cfg: Config, args: argparse.Namespace) -> list[Row]:
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "last.pt"
    settings = directory / "config.toml"
    complete = directory / "complete.json"
    if complete.exists():
        return _completed_sweep(directory, cfg, args.device, args.batches)

    if settings.exists() and Config.load(settings) != cfg:
        raise ValueError(f"incompatible saved config: {settings}")
    if not settings.exists():
        temp = settings.with_suffix(".tmp")
        temp.write_text(_toml(cfg), encoding="utf-8")
        temp.replace(settings)
    start = 0
    if checkpoint.exists():
        state = load_checkpoint(checkpoint)
        if Config.from_dict(state["config"]) != cfg or not 0 <= state["step"] <= cfg.training.steps:
            raise ValueError(f"incompatible checkpoint: {checkpoint}")
        start = state["step"]
        del state
    attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:04d}"
    attempt.mkdir()
    status: Row = {"start_step": start, "status": "running", "stage": "training"}
    progress = attempt / "status.json"
    _save(progress, status)
    common = ["--checkpoint", str(checkpoint), "--device", args.device]
    try:
        if start < cfg.training.steps:
            command = [
                sys.executable,
                "-u",
                "-m",
                "geoloop.train",
                *common,
                "--config",
                str(settings),
                "--save-every",
                str(args.save_every),
                "--diagnostics-jsonl",
                str(attempt / "train-cycles.jsonl"),
            ]
            if checkpoint.exists():
                command.append("--resume")
            _worker(command, attempt / "train.log")

        status["stage"] = "evaluation"
        _save(progress, status)
        sweep = attempt / "sweep.jsonl"
        diagnostics = attempt / "validation-cycles.jsonl"
        _worker(
            [
                sys.executable,
                "-u",
                "-m",
                "geoloop.evaluate",
                *common,
                "--sweep",
                *map(str, DEFAULT_DEPTHS),
                "--batches",
                str(args.batches),
                "--warmup",
                str(DEFAULT_WARMUP),
                "--jsonl",
                str(sweep),
                "--diagnostics-jsonl",
                str(diagnostics),
            ],
            attempt / "evaluate.log",
        )
        rows = read_sweep(sweep, cfg, args.device, args.batches)
        parts = _training_parts(directory, cfg.training.steps)
        files = [settings, checkpoint, sweep, diagnostics, *(directory / p["file"] for p in parts)]
        _save(
            complete,
            {
                "sweep": str(sweep.relative_to(directory)),
                "validation": str(diagnostics.relative_to(directory)),
                "training": parts,
                "sha256": {str(path.relative_to(directory)): _sha256(path) for path in files},
            },
        )
    except (Exception, KeyboardInterrupt) as exc:
        status.update(
            status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
            error=repr(exc),
        )
        _save(progress, status)
        raise
    _save(progress, {**status, "status": "complete"})
    return rows


def _write_comparisons(output: Path, rows: list[Row], seeds: Sequence[int], settings: Row) -> None:
    report = analyze(rows, seeds, settings)
    curves = output / "curves"
    curves.mkdir(parents=True, exist_ok=True)
    for group in report["groups"]:
        path = curves / group["curve"]
        temp = path.with_suffix(".tmp")
        temp.write_text(curve_svg(group, len(seeds)), encoding="utf-8")
        temp.replace(path)
    _save(output / "matched_cost.json", report)


def _analyze_only(output: Path, budgets: Sequence[float]) -> None:
    """Replay a completed manifest, even on a host without the original device."""
    manifest = output / "manifest.json"
    with manifest.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if _read(output / "status.json")["status"] != "complete":
            raise ValueError("analysis requires a completed experiment")
        protocol = _read(manifest)["protocol"]
        jobs = {name: Config.from_dict(cfg) for name, cfg in protocol["jobs"].items()}
        seeds = list(dict.fromkeys(cfg.training.seed for cfg in jobs.values()))
        settings = protocol.get("matched_cost", policy([]))
        target = output
        if budgets:
            # Post-hoc budgets cannot change a registered endpoint or award a verdict.
            settings = policy([], budgets)
            target = output / "exploratory"
        rows = []
        for name, cfg in jobs.items():
            rows.extend(
                _completed_sweep(
                    output / name,
                    cfg,
                    protocol["environment"]["device"],
                    protocol["batches"],
                    sweep_only=True,
                )
            )
        _write_comparisons(target, rows, seeds, settings)
        print(target / "matched_cost.json")


def _execute(args: argparse.Namespace, jobs: dict[str, Config]) -> None:
    output: Path = args.output
    manifest = output / "manifest.json"
    protocol = {
        "jobs": {name: asdict(cfg) for name, cfg in jobs.items()},
        "depths": list(DEFAULT_DEPTHS),
        "batches": args.batches,
        "warmup": DEFAULT_WARMUP,
        "save_every": args.save_every,
        "matched_cost": args.matched_cost,
        "environment": _environment(args.device),
        "hashes": _sources(),
    }
    if args.resume:
        if not manifest.exists() or _read(manifest)["protocol"] != protocol:
            raise ValueError("missing or incompatible experiment manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
        # Keep an exact local copy even when the checkout has uncommitted changes.
        for path in protocol["hashes"]:
            target = output / "source" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        _save(
            manifest,
            {
                "protocol": protocol,
                "commit": revision(),
                "command": sys.orig_argv,
                "git_status": _command("git", "status", "--short"),
            },
        )

    with manifest.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = []
        status = output / "status.json"
        name = "setup"
        try:
            for i, (name, cfg) in enumerate(jobs.items(), 1):
                if _sources() != protocol["hashes"]:
                    raise ValueError("source or dependency files changed during the experiment")
                directory = output / name
                action = "verify" if (directory / "complete.json").exists() else "run"
                _save(status, {"status": "running", "job": name})
                print(f"[{i}/{len(jobs)}] {action} {name}", flush=True)
                rows.extend(_run_job(directory, cfg, args))
            name = "aggregation"
            _save(output / "summary.json", summarize(rows, args.seeds))
            _write_comparisons(output, rows, args.seeds, args.matched_cost)
        except (Exception, KeyboardInterrupt) as exc:
            _save(
                status,
                {
                    "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    "job": name,
                    "error": repr(exc),
                },
            )
            raise
        _save(status, {"status": "complete", "jobs": len(jobs)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/phase2"),
        help="Experiment directory (default runs/phase2)",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=SEEDS, help=f"Paired seeds (default {SEEDS})"
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=DEFAULT_BATCHES,
        help="Validation batches per difficulty and depth",
    )
    parser.add_argument("--save-every", type=int, default=100, help="Optimizer steps per save")
    parser.add_argument(
        "--budgets-ms",
        nargs="+",
        type=float,
        default=[],
        help="Additional full-batch median latency ceilings in milliseconds",
    )
    parser.add_argument("--primary-task", choices=TASKS, help="Predeclare one pilot endpoint")
    parser.add_argument("--primary-length", type=int, help="Register commands or bracket pairs")
    parser.add_argument("--primary-budget-ms", type=float, help="Primary latency ceiling")
    parser.add_argument(
        "--min-gain",
        type=float,
        help="Required reduction in bits/byte or increase in exact-match fraction",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--analyze-only", action="store_true", help="Read completed sweeps without running workers"
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="Validate and list jobs without writing files"
    )
    mode.add_argument(
        "--resume", action="store_true", help="Verify and continue the same experiment"
    )
    args = parser.parse_args()
    if args.batches < 1 or args.save_every < 1:
        parser.error("--batches and --save-every must be positive")
    try:
        if args.analyze_only:
            if any(
                v is not None
                for v in (
                    args.primary_task,
                    args.primary_length,
                    args.primary_budget_ms,
                    args.min_gain,
                )
            ):
                parser.error("analysis cannot change predeclared success criteria")
            _analyze_only(args.output, args.budgets_ms)
            return
        args.matched_cost = policy(
            args.tasks,
            args.budgets_ms,
            task=args.primary_task,
            length=args.primary_length,
            budget_ms=args.primary_budget_ms,
            min_gain=args.min_gain,
        )
        jobs = matrix(args.tasks, args.seeds)
        if args.dry_run:
            print(f"{len(jobs)} jobs on {args.device}, depths {DEFAULT_DEPTHS}")
            print(*jobs, sep="\n")
            return
        _execute(args, jobs)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"experiment stopped: {exc}\n")


if __name__ == "__main__":
    main()
