#!/bin/bash
# 探索ループの見張り役。(201巡目からの直近の期間)落ちたら起動し直す。同時に2つは動かない(loop.py の鍵)。使い方: setsid run.sh 3 &
. $HOME/xenv.sh; export OPENBLAS_NUM_THREADS=1; D=$XAU_WORK/loop_now; mkdir -p $D; cd "$(dirname "$0")"
exec 9>$D/run.lock; flock -n 9 || { echo 既に動いている; exit 0; }
n=0
while [ ! -e $D/STOP ]; do
  s=$(date +%s); nice -n 5 $PY -u now.py run ${1:-3} >>$D/log.txt 2>&1 9>&-; c=$?
  [ $(( $(date +%s)-s )) -gt 600 ] && n=0 || n=$((n+1))
  echo "$(date '+%m-%d %H:%M') 終了コード $c、起動し直す($n)" >>$D/log.txt
  [ $n -ge 5 ] && { echo "$(date '+%m-%d %H:%M') 続けて5回落ちたので止める" >>$D/log.txt; exit 1; }
  sleep 15
done
