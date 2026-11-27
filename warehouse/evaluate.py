"""Evaluate a saved policy on maps the run did not train on.

    python -m warehouse.evaluate --run runs/A/implicit/seed0 --split validation --maps 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .core import success_rate
from .maps import TASKS, sample_maps
from .train import evaluate, load_map, load_policy


def evaluate_run(
    run_dir: str,
    split: str = "validation",
    maps: int = 100,
    seed: int = 0,
    greedy: bool = False,
    step: Optional[int] = None,
) -> dict:
    """Score a run's saved policy. ``step`` selects a saved policy; the default is the latest."""
    config = json.loads((Path(run_dir) / "config.json").read_text())["config"]
    model = load_policy(run_dir, step)
    if config["map_file"]:
        specs = [load_map(config["map_file"])] * maps
    else:
        specs = sample_maps(TASKS[config["task"]], split, maps, seed).maps
    records = evaluate(model, specs, seed, greedy)
    solved = [record for record in records if record.success]
    return {
        "run": str(run_dir),
        "task": config["task"],
        "method": config["method"],
        "policy_step": step,
        "split": "fixed map" if config["map_file"] else split,
        "maps": len(records),
        "seed": seed,
        "actions": "greedy" if greedy else "sampled",
        "success": success_rate(records),
        "timeouts": sum(record.stats.timed_out for record in records),
        "mean_steps_when_solved": sum(r.stats.steps for r in solved) / len(solved) if solved else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved policy.")
    parser.add_argument("--run", required=True, help="run directory written by warehouse.train")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--maps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--greedy", action="store_true", help="take the most likely action instead of sampling")
    parser.add_argument("--step", type=int, help="evaluate the policy saved at this environment step")
    parser.add_argument("--unlock-test", action="store_true", help="required for --split test")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.unlock_test:
        parser.error("the test split stays locked until checkpoint selection and analysis choices are final; pass --unlock-test")
    result = evaluate_run(args.run, args.split, args.maps, args.seed, args.greedy, args.step)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
