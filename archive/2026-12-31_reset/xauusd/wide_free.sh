#!/bin/bash
# 共通の決まり=指標前後の停止だけ(R35)の広い探索。1・5・15・60分足を並列で動かし、判定と逆算を書く。引数=秒。
cd "$(dirname "$0")"; . $HOME/xenv.sh; export XAU_TF=60 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>$XAU_WORK/hunt.lock; flock -n 9 || { echo 既に動いている; exit 3; }
rm -f $XAU_WORK/widef_*.pkl; pids=()
for w in 1 5 15 60; do XAU_TF=$w $PY -W ignore wide_free.py $1 > $XAU_WORK/widef_$w.log 2>&1 9>&- & pids+=($!); done
wait "${pids[@]}"; tail -qn 1 $XAU_WORK/widef_*.log; $PY -W ignore wide_free_an.py | tee $XAU_WORK/widef_an.txt; echo 終了
