#!/bin/sh
# Trains NAME for MINUTES, restarting from the last checkpoint after a crash. Usage: overnight.sh NAME MINUTES
cd "$(dirname "$0")"
for try in 1 2 3 4 5 6; do
  caffeinate -is uv run python train.py "$1" --width 4 --minutes "$2" --resume >> "runs/$1.log" 2>&1 && { echo finished; exit 0; }
  echo "stopped, restart $try" >> "runs/$1.log"; sleep 20
done
echo "gave up"; tail -5 "runs/$1.log"; exit 1
