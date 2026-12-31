#!/bin/bash
set -e  # 途中の失敗で止める(空の週で変換が止まったのに、終了コード0で終わったため)
# confirm.sh(引数のプロセス番号)の後に、固定した「多く付いた値・売」と、2つを合わせた口座(各0.25%)を2023〜2025年で1回だけ確かめる
. $HOME/xenv.sh; cd "$(dirname "$0")"; while [ -e /proc/$1 ]; do sleep 5; done
D=$XAU_WORK/duka; $PY r3.py 2023-01-01 2026-01-01 r3conf > $D/r3conf.txt 2>&1
(grep "多く付いた値" $D/r3conf.txt; $PY acct3.py r2conf,r3conf 0.25 人の増加:売 多く付いた値:売) > $D/confirm2.txt 2>&1; echo 終了
