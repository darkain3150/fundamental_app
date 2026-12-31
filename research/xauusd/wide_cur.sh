#!/bin/bash
# T038 広い探索の続き。決済の水準を「入った日の値」と「今の値」の半々にし、1分足の代わりに30分足を使う。前の束の続きから足す(消さない)。引数=秒。
cd "$(dirname "$0")"; . $HOME/xenv.sh; export WTAG=wideg XAU_TF=60 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>$XAU_WORK/hunt.lock; flock -n 9 || { echo 既に動いている; exit 3; }
pids=()
for w in 5 15 30 60; do XAU_TF=$w $PY -W ignore wide_free.py $1 > $XAU_WORK/wideg_$w.log 2>&1 9>&- & pids+=($!); done
wait "${pids[@]}"; tail -qn 1 $XAU_WORK/wideg_*.log; $PY -W ignore wide_free_an.py | tee $XAU_WORK/wideg_an.txt; echo 終了
