"""Run one side of the ten local tasks with the configured vLLM backend."""
import argparse
import json
import os
from pathlib import Path

from formal_eval_protocol import REPO, engine_options, model_configuration
from paired_eval_results import validate_coverage
from paired_eval_state import atomic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "hif8"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", help="Run only this local task")
    args = parser.parse_args()
    summary = json.loads((REPO / "results/summary.json").read_text())
    config = json.loads((REPO / "configs/models" / summary["id"] / "config.json").read_text())
    tasks = [t for t in summary["tasks"] if not args.task or t["task"] == args.task]
    if not tasks:
        parser.error(f"Unknown task: {args.task}")
    if os.getenv("HIF8_KV_CACHE") != str(int(args.precision == "hif8")):
        parser.error(f"First source scripts/env_formal.sh {config['family']} {args.precision}")
    if Path.cwd().resolve() != REPO:
        parser.error("Run from the project root so the local datasets can be resolved")

    import torch_npu  # noqa: F401
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager
    from paired_eval_backend import PairedVLLM

    options = engine_options(config, args.precision)
    options["pretrained"] = options.pop("model")
    model = PairedVLLM(family=config["family"], precision=args.precision,
                       batch_size=4, max_gen_toks=256, **options)
    manager = TaskManager(include_path=str(REPO / "local_tasks"), include_defaults=False)
    for item in tasks:
        task = item["task"]
        directory = args.root / args.precision / task
        directory.mkdir(parents=True, exist_ok=False)
        contract = dict(model=model_configuration(config), task=task, batch_size=4, seed=42)
        model.begin_task(directory, contract)
        result = evaluator.simple_evaluate(
            model=model, tasks=[task], task_manager=manager, batch_size=4, bootstrap_iters=0,
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
            log_samples=True, confirm_run_unsafe_code=True,
        )
        coverage = validate_coverage(result, task, item["samples"])
        score = float(result["results"][task][item["metric"]])
        atomic(directory / "result.json", dict(task=task, metric=item["metric"], score=score,
                                              coverage=coverage, audit=model.finish_task()))
        print(f"{task}  {args.precision}  {score:.3%}")


if __name__ == "__main__":
    main()
