"""Collect lm-eval sweep results and held-out loss into one long CSV.

  python util/collect_results.py
  python util/collect_results.py --out my_results.csv

Columns: run, mode, epsilon, seed, eps_window, epochs, warmup_steps, run_tag, dataset, model, lr, class_map,
         credit_positions,
         step, benchmark, task, metric, value, stderr
  benchmark = "blimp" (or another lm-eval task): one row per subtask and metric. The row with
              task == "blimp" is lm-eval's aggregate over all subtasks.
  benchmark = "heldout": metric "gold_ce" (plain next-token cross-entropy on the held-out split,
              whatever the training mode) and "perplexity" = exp(gold_ce), at every checkpoint step.

Mode, epsilon and seed come from each run's run_config.json.
"""
import argparse
import csv
import glob
import json
import math
import os
import re

SCRATCH = "/home/scratch/jm3743/partial-credit-lm"
# Eval results are small: keep them out of scratch, which may purge old files
PERSIST = "/home/jm3743/partial_credit_lm"
RUN_FIELDS = ["run", "mode", "epsilon", "seed", "eps_window", "epochs", "warmup_steps", "run_tag", "dataset",
              "model", "lr", "class_map", "credit_positions"]
FIELDS = RUN_FIELDS + ["step", "benchmark", "task", "metric", "value", "stderr"]
# Fields lm-eval stores next to the metrics (sample_len = number of items in the subtask)
NON_METRIC_KEYS = {"alias", "sample_len", "samples", "name"}
RESULT_RE = re.compile(r"^step-(\d+)_(.+?)(_limit\d+)?\.json$")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def run_info(results_root, run_name, fallback=None):
    path = os.path.join(results_root, run_name, "run_config.json")
    cfg = load_json(path) if os.path.isfile(path) else (fallback or {})
    # Runs from before these options existed get the values they actually used
    return {
        "run": run_name,
        "mode": cfg.get("mode"),
        "epsilon": cfg.get("epsilon"),
        "seed": cfg.get("seed"),
        "eps_window": f"{cfg.get('eps_start_frac', 0.0):g}-{cfg.get('eps_end_frac', 1.0):g}",
        "epochs": cfg.get("epochs"),
        "warmup_steps": cfg.get("warmup_steps_used", cfg.get("warmup_steps", 500)),
        "run_tag": cfg.get("run_tag", ""),
        "dataset": os.path.basename(str(cfg.get("dataset_path", "")).rstrip("/")),
        "model": cfg.get("model_config", "gpt2"),
        "lr": cfg.get("lr"),
        "class_map": os.path.basename(str(cfg.get("vocab_map_path", "vocab_pos_map.pt"))),
        "credit_positions": cfg.get("credit_positions", "all"),
    }


def as_number(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def lm_eval_rows(eval_root, results_root, include_limited):
    rows = []
    for path in sorted(glob.glob(os.path.join(eval_root, "*", "step-*.json"))):
        m = RESULT_RE.match(os.path.basename(path))
        if not m or (m.group(3) and not include_limited):
            continue
        rec = load_json(path)
        info = run_info(results_root, rec["run"], rec.get("run_config"))
        for task, metrics in rec["results"].items():
            for key, value in metrics.items():
                # lm-eval keys look like "acc,none" and "acc_stderr,none"
                if key in NON_METRIC_KEYS or "_stderr" in key:
                    continue
                name, _, filt = key.partition(",")
                value = as_number(value)
                if value is None:
                    continue
                stderr_key = f"{name}_stderr,{filt}" if filt else f"{name}_stderr"
                rows.append({**info, "step": rec["step"], "benchmark": rec["task"], "task": task,
                             "metric": name, "value": value, "stderr": as_number(metrics.get(stderr_key))})
    return rows


def heldout_rows(results_root):
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(results_root, "*"))):
        if not os.path.isdir(run_dir):
            continue
        info = run_info(results_root, os.path.basename(run_dir))
        evals = {}

        step0 = os.path.join(run_dir, "eval_step0.json")
        if os.path.isfile(step0):
            evals[0] = load_json(step0)["eval_loss"]

        # The latest checkpoint's trainer_state.json holds the whole log history up to that step
        states = glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json"))
        if states:
            latest = max(states, key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)))
            for entry in load_json(latest)["log_history"]:
                if "eval_loss" in entry:
                    evals[entry["step"]] = entry["eval_loss"]

        for step, loss in sorted(evals.items()):
            base = {**info, "step": step, "benchmark": "heldout", "task": "heldout", "stderr": None}
            rows.append({**base, "metric": "gold_ce", "value": loss})
            rows.append({**base, "metric": "perplexity", "value": math.exp(loss)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Collect sweep results into one long CSV")
    parser.add_argument("--results_root", default=os.path.join(SCRATCH, "results"))
    parser.add_argument("--eval_root", default=os.path.join(PERSIST, "eval_results"))
    parser.add_argument("--out", default=os.path.join(PERSIST, "all_results.csv"))
    parser.add_argument("--include_limited", action="store_true",
                        help="Also include quick-check results run with --limit")
    args = parser.parse_args()

    rows = lm_eval_rows(args.eval_root, args.results_root, args.include_limited) + heldout_rows(args.results_root)
    rows.sort(key=lambda r: (r["run"], r["benchmark"], r["task"], r["metric"], r["step"]))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Short summary: checkpoints covered per run and benchmark
    coverage = {}
    for r in rows:
        coverage.setdefault((r["run"], r["benchmark"]), set()).add(r["step"])
    print(f"Wrote {len(rows)} rows to {args.out}")
    for (run, bench), steps in sorted(coverage.items()):
        print(f"  {run:32s} {bench:8s} {len(steps):3d} steps (max {max(steps)})")


if __name__ == "__main__":
    main()
