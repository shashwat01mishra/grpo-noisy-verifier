#!/bin/zsh
# Phase 2 launcher. Start (or resume) with:
#   cd <repo>/experiments/pilot && nohup caffeinate -dimsu ./launch.sh [YYYY-MM-DDTHH:MM] > /dev/null 2>&1 &
# The optional argument is the deadline (default: 21:00 today, local time).
# Progress: experiments/pilot/run.log (one JSON line per step / opener / held-out measurement).
# When training stops (250 steps per method, or the deadline), it builds results.md + figures and
# commits and pushes them. Stop early with:  kill <PID of the python process>; then run report.py.
cd "$(dirname "$0")"
PY=../l1/.venv/bin/python
LR=$($PY -c "import json; print(json.load(open('stage1.json'))['chosen_lr'])")
GO=$($PY -c "import json; print(json.load(open('stage1.json'))['gates']['go'])")
if [[ "$GO" != "True" ]]; then
  echo "stage1 says NO-GO; not launching" >> run_stdout.txt
  exit 1
fi
if [[ -n "$1" ]]; then DL=(--deadline "$1"); else DL=(); fi
echo "launch $(date) lr=$LR $DL" >> run_stdout.txt
$PY pilot.py train --lr "$LR" $DL >> run_stdout.txt 2>&1
echo "train exited $? at $(date)" >> run_stdout.txt
$PY report.py >> run_stdout.txt 2>&1
cd ../.. && git add experiments/pilot/results.md experiments/pilot/figures && \
  git commit -q -m "Pilot phase 2 results (DrGRPO-LOO vs Neutral under S1)" >> experiments/pilot/run_stdout.txt 2>&1 && \
  git push -q origin main >> experiments/pilot/run_stdout.txt 2>&1
echo "launcher done $(date)" >> experiments/pilot/run_stdout.txt
