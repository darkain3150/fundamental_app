#!/bin/bash
echo "T031(R36): この探索は当日全決済と、日で入れ替わる水準の決済を使うので動かさない。wide_free.sh を使う。"; exit 4
# 広い探索を4並列で動かし、最後に判定と逆算を書く。引数=秒。同時に2つは動かさない。
cd "$(dirname "$0")"; . $HOME/xenv.sh; export XAU_TF=60 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>$XAU_WORK/hunt.lock; flock -n 9 || { echo 既に動いている; exit 3; }
rm -f $XAU_WORK/wide_[0-3].pkl; pids=()
for w in 0 1 2 3; do $PY -W ignore wide.py $w 4 $1 > $XAU_WORK/wide_$w.log 2>&1 9>&- & pids+=($!); done
wait "${pids[@]}"; tail -qn 1 $XAU_WORK/wide_[0-3].log; $PY -W ignore wide_an.py | tee $XAU_WORK/wide_an.txt; echo 終了
