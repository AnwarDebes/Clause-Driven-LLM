#!/usr/bin/env python
"""Run the full training sweep in parallel.

Each Tsetlin Machine training process saturates only about ten cores, so on a
many-core host the sweep is run as several concurrent processes (each capped to a
few numba threads) rather than one at a time. This turns a two-hour serial sweep
into roughly twenty minutes without changing any result.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Locked hyperparameters (see paper Appendix). Lexical features are presence
# encoded (n_bins=2), embeddings use an 8-bin thermometer reduced to 4 for speed.
NB_SBERT = 8
NB_LEXICAL = 2
NC = 4000
T = 4000
S = 8.0
EPOCHS = 40
BATCH = 128
BACKEND = "auto"  # GPU (torch) if available, else numba CPU

SEEDS = [42, 123, 456, 789, 1337]


def build_jobs(full: bool) -> list[list[str]]:
    jobs: list[list[str]] = []
    py = sys.executable
    for dataset in ["clinc150", "banking77"]:
        for seed in SEEDS:
            jobs.append(
                [py, str(ROOT / "scripts" / "train_controller.py"),
                 "--dataset", dataset, "--featurizer", "sbert", "--seed", str(seed),
                 "--n-bins", str(NB_SBERT), "--n-clauses", str(NC), "--T", str(T),
                 "--s", str(S), "--epochs", str(EPOCHS), "--batch-size", str(BATCH), "--backend", BACKEND]
            )
        # Lexical ablation: seed 42 only unless --full.
        lex_seeds = SEEDS if full else [42]
        for seed in lex_seeds:
            jobs.append(
                [py, str(ROOT / "scripts" / "train_controller.py"),
                 "--dataset", dataset, "--featurizer", "lexical", "--seed", str(seed),
                 "--n-bins", str(NB_LEXICAL), "--n-clauses", str(NC), "--T", str(T),
                 "--s", str(S), "--epochs", str(EPOCHS), "--batch-size", str(BATCH), "--backend", BACKEND]
            )
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--concurrency", type=int, default=7)
    ap.add_argument("--threads-per-job", type=int, default=12)
    ap.add_argument("--full", action="store_true", help="5 seeds for lexical too")
    ap.add_argument("--log-dir", default=str(ROOT / "results" / "sweep_logs"))
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args.full)
    print(f"{len(jobs)} jobs, concurrency {args.concurrency}, {args.threads_per_job} threads each")

    env = os.environ.copy()
    env["NUMBA_NUM_THREADS"] = str(args.threads_per_job)
    env["OMP_NUM_THREADS"] = str(args.threads_per_job)
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["PYTHONPATH"] = str(ROOT / "src")

    running: list[tuple[subprocess.Popen, str, float]] = []
    queue = list(jobs)
    done = 0
    failed = []
    t0 = time.time()

    def launch(job):
        tag = "__".join([job[job.index("--dataset") + 1], job[job.index("--featurizer") + 1], "seed" + job[job.index("--seed") + 1]])
        lf = open(log_dir / f"{tag}.log", "w")
        p = subprocess.Popen(job, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return (p, tag, time.time())

    while queue or running:
        while queue and len(running) < args.concurrency:
            running.append(launch(queue.pop(0)))
        time.sleep(2)
        still = []
        for p, tag, st in running:
            if p.poll() is None:
                still.append((p, tag, st))
            else:
                done += 1
                status = "ok" if p.returncode == 0 else f"FAIL({p.returncode})"
                if p.returncode != 0:
                    failed.append(tag)
                print(f"[{done}/{len(jobs)}] {tag} {status} in {time.time()-st:.0f}s")
        running = still

    print(f"sweep done in {time.time()-t0:.0f}s; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
