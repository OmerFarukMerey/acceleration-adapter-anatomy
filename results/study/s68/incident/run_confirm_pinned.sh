#!/bin/bash
# Study 68 confirmation chain, second execution under the same lock.
# Every process is kept off the faulty CPU core of this host (logical CPUs 6 and 134); child processes inherit the mask.
source /workspace/setup/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOCK="$1"
CPUS="0-5,7-133,135-254"
LOG=/workspace/logs/confirm2.log
taskset -pc "$CPUS" $$ > /dev/null || { echo "=== could not set CPU affinity, not starting" >> $LOG; exit 1; }
echo "=== affinity $(taskset -pc $$ | sed 's/.*: //') $(date -u '+%F %T')" >> $LOG
for c in run score analyze report; do
  echo "=== $c started $(date -u '+%F %T')" >> $LOG
  .venv/bin/python -B scripts/study/s68/main.py $c --root runs/direction-study --lock "$LOCK" > /workspace/logs/confirm2_$c.log 2>&1
  rc=$?
  echo "=== $c exit $rc $(date -u '+%F %T')" >> $LOG
  [ $rc -eq 0 ] || break
done
echo "=== chain ended $(date -u '+%F %T')" >> $LOG
