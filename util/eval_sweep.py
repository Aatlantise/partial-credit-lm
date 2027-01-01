"""Run lm-eval (BLiMP by default) on every checkpoint of one or more run folders.

Replaces lm-evaluation-harness/run-eval.sh. The lm_eval call is the same
(hf model, add_bos_token=True, tokenizer=gpt2), so numbers stay comparable with earlier results.

  # one run (e.g. one Slurm array task)
  python util/eval_sweep.py /home/scratch/jm3743/partial-credit-lm/results/partial_eps0.1_seed42

  # every run under the results root
  python util/eval_sweep.py --all

Writes one JSON per checkpoint and task to <eval_root>/<run_name>/step-<NNNNN>_<task>.json.
Checkpoints that already have a result are skipped, so a job that timed out can just be resubmitted.
Checkpoints still being written (no weights yet) are skipped too.
"""
import argparse
import gc
import json
import os
import re
import sys
import time

SCRATCH = "/home/scratch/jm3743/partial-credit-lm"
# Eval results are small: keep them out of scratch, which may purge old files
PERSIST = "/home/jm3743/partial_credit_lm"
CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def find_checkpoints(run_dir):
    """[(step, path)] sorted by step, only for checkpoints whose weights are fully written."""
    ckpts = []
    for name in os.listdir(run_dir):
        m = CKPT_RE.match(name)
        path = os.path.join(run_dir, name)
        if m and os.path.isfile(os.path.join(path, "config.json")) and \
                any(os.path.isfile(os.path.join(path, w)) for w in WEIGHT_FILES):
            ckpts.append((int(m.group(1)), path))
    return sorted(ckpts)


def output_file(eval_root, run_name, step, task, limit):
    suffix = f"_limit{limit}" if limit else ""
    return os.path.join(eval_root, run_name, f"step-{step:05d}_{task}{suffix}.json")


def lm_eval_version():
    try:
        from importlib.metadata import version
        return version("lm_eval")
    except Exception:
        return "unknown"


def evaluate_checkpoint(ckpt_path, tasks, batch_size, device, limit):
    import torch
    from lm_eval import simple_evaluate

    results = simple_evaluate(
        model="hf",
        model_args=f"pretrained={ckpt_path},add_bos_token=True,tokenizer=gpt2",
        tasks=tasks,
        batch_size=batch_size,
        device=device,
        limit=limit,
        log_samples=False,
    )
    out = results["results"]
    del results
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def sweep_run(run_dir, args):
    run_dir = os.path.abspath(run_dir)
    run_name = os.path.basename(run_dir.rstrip("/"))
    ckpts = find_checkpoints(run_dir)
    if args.steps:
        wanted = set(args.steps)
        ckpts = [(s, p) for s, p in ckpts if s in wanted]
    print(f"== {run_name}: {len(ckpts)} checkpoints")

    run_config = {}
    cfg_path = os.path.join(run_dir, "run_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            run_config = json.load(f)

    for step, ckpt_path in ckpts:
        for task in args.tasks:
            out_path = output_file(args.eval_root, run_name, step, task, args.limit)
            if os.path.isfile(out_path):
                print(f"   step {step:5d} {task}: done, skipping")
                continue

            t0 = time.time()
            print(f"   step {step:5d} {task}: evaluating {ckpt_path}", flush=True)
            results = evaluate_checkpoint(ckpt_path, [task], args.batch_size, args.device, args.limit)

            record = {
                "run": run_name,
                "step": step,
                "task": task,
                "limit": args.limit,
                "checkpoint": ckpt_path,
                "run_config": run_config,
                "lm_eval_version": lm_eval_version(),
                "eval_seconds": round(time.time() - t0, 1),
                "results": results,
            }
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(record, f, indent=1, default=str)
            os.replace(tmp, out_path)  # atomic: a killed job never leaves a half-written result
            print(f"   step {step:5d} {task}: {record['eval_seconds']}s -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate every checkpoint of one or more runs")
    parser.add_argument("run_dirs", nargs="*", help="Run folders (each containing checkpoint-N/ folders)")
    parser.add_argument("--all", action="store_true", help="Evaluate every run folder under --results_root")
    parser.add_argument("--results_root", default=os.path.join(SCRATCH, "results"))
    parser.add_argument("--eval_root", default=os.path.join(PERSIST, "eval_results"))
    parser.add_argument("--tasks", nargs="+", default=["blimp"])
    parser.add_argument("--batch_size", default="64")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None,
                        help="Items per subtask (for quick checks; results get a _limitN suffix)")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="Only these checkpoint steps (default: all)")
    args = parser.parse_args()

    run_dirs = list(args.run_dirs)
    if args.all:
        run_dirs += sorted(
            os.path.join(args.results_root, d) for d in os.listdir(args.results_root)
            if os.path.isdir(os.path.join(args.results_root, d)))
    if not run_dirs:
        parser.error("give one or more run folders, or --all")

    for run_dir in run_dirs:
        if not os.path.isdir(run_dir):
            print(f"Not a directory: {run_dir}", file=sys.stderr)
            continue
        sweep_run(run_dir, args)


if __name__ == "__main__":
    main()
