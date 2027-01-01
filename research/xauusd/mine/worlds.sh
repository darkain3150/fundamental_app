#!/bin/bash
# 本物1つと無作為の世界を、同じ評価数で回す。使い方: worlds.sh 評価数 種 世界の数
cd "$(dirname "$0")"; . $HOME/xenv.sh
seq 0 $3 | xargs -P 4 -I{} $PY loop.py {} $1 $2
echo 終了
