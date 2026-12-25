#!/usr/bin/env bash
# Step 7: alternatives to finite injection on the same stored successes, and the reuse probe.
#   Table 3 (lower)  no injection at 88.8k calls (E2), ReLIFT-style (E4a), LUFFY-style (E4b), self-replay (E5),
#                    E2 seeds 601 and 603; E4a/E4b/E5 seeds 601-603; same weak start and recipe as step 6
#   Table 8          target and source episodes (k=4) on 40 held-out validation tasks per environment (E3)
# scripts/jobs_spec.py writes the jobs of the reported runs; the queue runs them on the free GPUs of this host and
# exits when all are done. Needs steps 0-2.
source "$(dirname "$0")/common.sh"

if [[ ${1:-} == --extra-e2-602 && $# == 1 ]]; then
    "$PY" -B scripts/jobs_spec.py --extra-e2-602
    "$PY" -B scripts/gpu_queue.py --jobs logs/queue/spec_20261117/jobs_extra_e2_602.jsonl --exit-when-done
    summary results/eval/e2-tel-s602.log
elif (( $# == 0 )); then
    "$PY" -B scripts/jobs_spec.py
    "$PY" -B scripts/gpu_queue.py --jobs logs/queue/spec_20261117/jobs.jsonl --exit-when-done
    summary results/eval/e[245]*.log results/probe/*.log
else
    echo "Usage: bash experiments/07_alternatives_probe.sh [--extra-e2-602]" >&2
    exit 2
fi
