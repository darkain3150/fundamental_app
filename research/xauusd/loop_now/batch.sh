#!/bin/bash
# 探索ループの1回分。決めた分だけ動いて自分で終わる(続きは記録から)。毎時の自動再開が次の回を起こす(F025)。使い方: batch.sh 分 並列数
. $HOME/xenv.sh; export OPENBLAS_NUM_THREADS=1; D=$XAU_WORK/loop_now; cd "$(dirname "$0")"
exec 9>$D/run.lock; flock -n 9 || { echo 既に動いている; exit 0; }
a=$(wc -l < $D/ledger.jsonl); end=$(( $(date +%s)+${1:-65}*60 )); n=0
while [ $(date +%s) -lt $end ] && [ ! -e $D/STOP ] && [ $n -lt 5 ]; do
  timeout $(( end-$(date +%s) )) nice -n 5 $PY -u now.py run ${2:-3} >>$D/log.txt 2>&1 9>&-; c=$?
  [ $c -eq 124 ] && break; n=$((n+1)); echo "$(date '+%m-%d %H:%M') 終了コード $c、起動し直す($n)" >>$D/log.txt; sleep 5
done
echo "1回分の終わり。研究 $a → $(wc -l < $D/ledger.jsonl)、★ $([ -e $D/STAR.json ] && echo あり || echo なし)、起動し直し $n"
