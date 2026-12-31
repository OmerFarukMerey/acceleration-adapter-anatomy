#!/bin/bash
# Run coretest.py on every CPU core this container may use, all at once, each pinned to its own core.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/workspace/aaa/.venv/bin/python
OUT=/workspace/logs/coretest_$1.log
: > $OUT
for c in $($P -c "import os; print(' '.join(map(str, sorted(os.sched_getaffinity(0)))))"); do
  $P -I /workspace/setup/coretest.py $c $2 >> $OUT 2>&1 &
done
wait
echo "=== finished $(date -u +%T)" >> $OUT
