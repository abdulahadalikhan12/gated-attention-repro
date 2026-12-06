"""Run a list of experiments with N parallel workers, resumably, inside a fixed time budget.

Each queue entry is one (config, seed, overrides) run. Finished runs (final.json) are skipped,
partially finished runs resume from their checkpoint. When the time budget ends, every worker
saves a checkpoint and exits, so the same command can simply be launched again.

Usage:  python scripts/run_queue.py queues/all.yaml --workers 2 --threads 2 --budget_min 110
"""
import argparse
import os
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_name(entry):
    for s in entry.get("set", []):
        if s.startswith("name="):
            return s.split("=", 1)[1]
    with open(os.path.join(ROOT, entry["config"])) as f:
        return yaml.safe_load(f)["name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--budget_min", type=float, default=110)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    with open(a.queue) as f:
        queue = yaml.safe_load(f)
    deadline = time.time() + a.budget_min * 60
    todo = [e for e in queue
            if not os.path.exists(os.path.join(ROOT, a.out, f"{run_name(e)}_s{e['seed']}", "final.json"))]
    print(f"{len(queue) - len(todo)} of {len(queue)} runs already done; {len(todo)} to go", flush=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    running = []
    while todo or running:
        running = [(p, n) for p, n in running if p.poll() is None]
        remaining = (deadline - time.time()) / 60
        while todo and len(running) < a.workers and remaining > 3:
            e = todo.pop(0)
            name = f"{run_name(e)}_s{e['seed']}"
            cmd = [sys.executable, "-m", "src.train", "--config", e["config"], "--seed", str(e["seed"]),
                   "--out", a.out, "--time_budget_min", f"{remaining - 1:.1f}",
                   "--set", f"train.threads={a.threads}", *e.get("set", [])]
            log = open(os.path.join(ROOT, "logs", f"{name}.log"), "a")
            running.append((subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), name))
            print(f"started {name}", flush=True)
        if not running:
            break
        time.sleep(10)
    left = [e for e in queue
            if not os.path.exists(os.path.join(ROOT, a.out, f"{run_name(e)}_s{e['seed']}", "final.json"))]
    print(f"queue pass finished: {len(queue) - len(left)}/{len(queue)} runs done", flush=True)


if __name__ == "__main__":
    main()
