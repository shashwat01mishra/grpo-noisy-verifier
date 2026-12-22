#!/bin/bash
# Run C replicates, one after another: seed 2, then seed 3. Each seed starts when the previous process exits
# (whatever its exit code; the code is logged). Launch from the repo root under nohup + caffeinate:
#   nohup caffeinate -is experiments/llm_check_C_seeds/queue.sh > results/llm_check_C_seeds/queue.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=experiments/l1/.venv/bin/python
for S in 2 3; do
  mkdir -p results/llm_check_C_seeds/seed$S
  echo "$(date '+%F %T') seed $S start"
  $PY -I experiments/llm_check_C_seeds/run_seed.py --seed $S > results/llm_check_C_seeds/seed$S/stdout.txt 2>&1
  echo "$(date '+%F %T') seed $S exit $?"
done
echo "$(date '+%F %T') queue done"
