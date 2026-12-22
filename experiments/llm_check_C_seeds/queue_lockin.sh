#!/bin/bash
# Preregistered lock-in test (notes/prereg_lockin.md, Amendment 1): Run C at seeds 4-11, one after another, each with
# its own independent step-0 draw (--indep-step0). Each seed starts when the previous process exits (whatever its exit
# code; the code is logged). A failed seed is resumed by hand from its checkpoint (prereg: running and stopping).
# Launch from the repo root:
#   nohup caffeinate -is experiments/llm_check_C_seeds/queue_lockin.sh > results/llm_check_C_seeds/queue_lockin.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=experiments/l1/.venv/bin/python
SEEDS="4 5 6 7 8 9 10 11"
STUDY=4,5,6,7,8,9,10,11
for S in $SEEDS; do
  mkdir -p results/llm_check_C_seeds/seed$S
  echo "$(date '+%F %T') seed $S start"
  $PY -I experiments/llm_check_C_seeds/run_seed.py --seed $S --indep-step0 --study-seeds $STUDY \
    > results/llm_check_C_seeds/seed$S/stdout.txt 2>&1
  echo "$(date '+%F %T') seed $S exit $?"
done
echo "$(date '+%F %T') queue done"
