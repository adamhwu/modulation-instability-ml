#!/bin/bash
# usage: run_round.sh NAME MODE MINUTES B [extra args]  -- restarts (resumes) on crash, up to 3 times
cd "/c/Users/areeb/OneDrive/Desktop/ML4SCIENCE Project"
PY="/c/Users/areeb/AppData/Local/Python/pythoncore-3.12-64/python.exe"
NAME=$1; MODE=$2; MIN=$3; B=$4; shift 4
for try in 1 2 3; do
  "$PY" src/train_v3.py --name $NAME --mode $MODE --minutes $MIN --B $B "$@" >> results_v3/logs/$NAME.out 2>&1
  [ -f results_v3/$NAME/final.json ] && break
  echo "restart $try" >> results_v3/logs/$NAME.out
done
