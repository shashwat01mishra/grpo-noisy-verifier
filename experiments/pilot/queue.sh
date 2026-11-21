#!/bin/zsh
# Queue for items 2-4, one GPU job at a time, all resumable. Start (or resume) with:
#   cd <repo>/experiments/pilot && nohup caffeinate -dimsu ./queue.sh > /dev/null 2>&1 &
# Deadline: 2026-11-21 14:00 local (override with the first argument, YYYY-MM-DDTHH:MM).
# Progress: experiments/pilot/queue.log (which item is running) and each run's own run.log.
cd "$(dirname "$0")"
PY=../l1/.venv/bin/python
DEADLINE=${1:-2026-11-21T14:00}
LR=$($PY -c "import json; print(json.load(open('stage1.json'))['chosen_lr'])")
QLOG=queue.log

before_deadline() { $PY -c "import datetime as d,sys; sys.exit(0 if d.datetime.now() < d.datetime.fromisoformat('$DEADLINE') else 1)"; }

push_retry() {
  for i in 1 2 3 4 5 6; do
    git push -q origin main >> experiments/pilot/$QLOG 2>&1 && { echo "pushed $(date)" >> experiments/pilot/$QLOG; return 0; }
    echo "push failed (try $i) $(date)" >> experiments/pilot/$QLOG; sleep 60
  done
  return 1
}

run_item() {   # folder methods seed
  local F=$1 M=$2 S=$3
  if ! before_deadline; then echo "skip $F: past deadline $(date)" >> $QLOG; return; fi
  mkdir -p $F
  echo "start $F methods=$M seed=$S lr=$LR $(date)" >> $QLOG
  $PY pilot.py train --lr "$LR" --deadline "$DEADLINE" --root "$F/ckpt" --log "$F/run.log" --methods "$M" --seed "$S" >> "$F/run_stdout.txt" 2>&1
  echo "train $F exited $? $(date)" >> $QLOG
  $PY report.py "$F" >> $QLOG 2>&1
  (cd ../.. && git add "experiments/pilot/$F/results.md" "experiments/pilot/$F/figures" "experiments/pilot/$F/run.log" && \
     git commit -q -m "Pilot $F results" >> experiments/pilot/$QLOG 2>&1; push_retry)
}

echo "queue start $(date) deadline $DEADLINE pid $$" >> $QLOG
run_item seed2 "DrGRPO-LOO,Neutral" 2
run_item penalise_s1 "Penalise-LOO" 1
run_item oracle_s1 "Oracle-LOO" 1
echo "queue done $(date)" >> $QLOG
