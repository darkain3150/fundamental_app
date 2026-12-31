#!/bin/bash
echo "T031(R36): この探索は当日全決済と、日で入れ替わる水準の決済を使うので動かさない。wide_free.sh を使う。"; exit 4
# 4期間の探索を同時に動かし、15分ごとに判定する。引数=秒。候補が出たら探索を止めて終わる。同時に2つは動かさない。
cd "$(dirname "$0")"; . $HOME/xenv.sh; export XAU_TF=60 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 9>$XAU_WORK/hunt.lock; flock -n 9 || { echo 既に動いている; exit 3; }
end=$((SECONDS+$1)); pids=()
for k in 0 1 2 3; do $PY -W ignore hunt.py $k $1 > $XAU_WORK/hunt_$k.log 2>&1 9>&- & pids+=($!); done
while [ $SECONDS -lt $end ]; do
  for ((i=0;i<90 && SECONDS<end;i++)); do sleep 10; done
  $PY -W ignore hunt_check.py > $XAU_WORK/hunt_check.log 2>&1; if [ $? -eq 9 ]; then kill "${pids[@]}"; break; fi
done
wait "${pids[@]}"; tail -n 3 $XAU_WORK/hunt_[0-3].log; $PY -W ignore hunt_check.py; echo 終了 $?
