#!/bin/bash
# EXPLORATORY PILOT 3 (not preregistered; results/exploratory_vp/README.md): arm A1 (seed 201, --vp, no flag) then arm
# A2 (seed 202, --vp-drop). A2 starts when A1's process exits, whatever its exit code (logged). A failed arm is resumed
# by hand from its checkpoint with --resume.
# Launch from the repo root:
#   nohup caffeinate -is experiments/llm_check_C_seeds/queue_vp.sh > results/exploratory_vp/queue_vp.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
PY=experiments/l1/.venv/bin/python
STUDY=4,5,6,7,8,9,10,11,101,102,201,202
for ARM in "201 --vp" "202 --vp-drop"; do
  set -- $ARM
  mkdir -p results/exploratory_vp/seed$1
  echo "$(date '+%F %T') seed $1 ($2) start"
  $PY -I experiments/llm_check_C_seeds/run_seed.py --seed $1 $2 --indep-step0 --study-seeds $STUDY \
    > results/exploratory_vp/seed$1/stdout.txt 2>&1
  echo "$(date '+%F %T') seed $1 ($2) exit $?"
done
echo "$(date '+%F %T') queue done"
