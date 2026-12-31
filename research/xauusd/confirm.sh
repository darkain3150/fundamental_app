#!/bin/bash
set -e  # 途中の失敗で止める(空の週で変換が止まったのに、終了コード0で終わったため)
# 2023〜2025年の取得(引数のプロセス番号)が終わるのを待ち、固定した「人の増加・売」を1回だけ確かめる。出力は $XAU_WORK/duka/confirm.txt
. $HOME/xenv.sh; cd "$(dirname "$0")"; while [ -e /proc/$1 ]; do sleep 10; done
D=$XAU_WORK/duka; $PY ticks.py tick2325 > $D/check2325.txt 2>&1; ls $D/tick2325 | wc -l
$PY r2.py 2023-01-01 2026-01-01 r2conf > $D/r2conf.txt 2>&1
(grep "人の増加" $D/r2conf.txt; $PY acct2.py 人の増加 売 r2conf) > $D/confirm.txt 2>&1; echo 終了
