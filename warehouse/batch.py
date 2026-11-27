"""Helpers for experiment scripts: build training commands, run several at once, read their logs."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


def train_command(out: Path, **options) -> List[str]:
    """The command that trains the run in ``out``, or resumes it when it has already started.

    ``options`` are command-line options of ``warehouse.train`` with underscores, for example
    ``task="B", method="implicit", seed=101, steps=1_000_000``. A ``curriculum`` is given as a list.
    """
    command = [sys.executable, "-m", "warehouse.train", "--out", str(out)]
    if (Path(out) / "config.json").exists():
        return command + ["--resume"]
    for name, value in options.items():
        text = json.dumps(value) if name == "curriculum" else str(value)
        command += ["--" + name.replace("_", "-"), text]
    return command


def run_all(jobs: Sequence[Tuple[Path, List[str]]], workers: int, cwd: Path, label_root: Optional[Path] = None) -> None:
    """Run the commands, ``workers`` at a time, and report each run as it finishes."""
    print(f"{len(jobs)} runs to train, {workers} at a time", flush=True)

    def launch(job):
        out, command = job
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{out} failed:\n{result.stderr[-2000:]}")
        rate = json.loads((Path(out) / "summary.json").read_text())["steps_per_second"]
        name = Path(out).relative_to(label_root) if label_root else out
        print(f"  finished {name}  {rate:,.0f} steps/s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(launch, jobs))


def read_metrics(out: Path, kind: str) -> List[dict]:
    rows = [json.loads(line) for line in (Path(out) / "metrics.jsonl").read_text().splitlines()]
    return [row for row in rows if row["kind"] == kind]


def validation_curve(out: Path, budget: Optional[int] = None) -> List[Tuple[int, float]]:
    """Validation success at every checkpoint, optionally only up to ``budget`` environment steps."""
    curve = [(row["env_steps"], row["success"]) for row in read_metrics(out, "eval")]
    return [point for point in curve if budget is None or point[0] <= budget]


def selected_checkpoint(curve: Iterable[Tuple[int, float]]) -> Tuple[int, float]:
    """The checkpoint with the highest validation success, taking the earliest in a tie."""
    best = None
    for step, value in curve:
        if best is None or value > best[1]:
            best = (step, value)
    return best
