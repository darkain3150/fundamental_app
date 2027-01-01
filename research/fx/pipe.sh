#!/bin/bash
# 主要7組の2005〜2024年がそろうのを待ち、点検と測定を順に動かす
cd "$(dirname "$0")"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; F=$XAU_WORK/fxm5
ready(){ for c in eurusd usdjpy gbpusd audusd usdcad usdchf nzdusd; do for y in $(seq $1 $2); do [ -f $F/${c}_$y.npz ] || return 1; done; done; }
until ready 2014 2024; do sleep 10; done; $PY check.py look B > $XAU_WORK/fxd/lookB.txt 2>&1 &
until ready 2005 2024; do sleep 10; done; wait
$PY check.py data > $XAU_WORK/fxd/data.txt 2>&1 & $PY check.py look A > $XAU_WORK/fxd/lookA.txt 2>&1 & wait
$PY run1.py A > $XAU_WORK/fxd/r1A.txt 2>&1 & $PY run1.py B > $XAU_WORK/fxd/r1B.txt 2>&1 & wait
$PY book.py > $XAU_WORK/fxd/book.txt 2>&1; echo 測定終わり
