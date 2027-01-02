#!/bin/bash
# 228巡目: 2版の設定値を1つずつ動かす。決めごとは TICK_RESULTS.md
cd "$(dirname "$0")"; one(){ V2_SET="$1" $PY -W ignore v2.py neg 0 2>&1 | tail -1 | sed "s/^/$1 /"; }; export -f one
python3 - <<'P' | nice xargs -P2 -d '\n' -I{} bash -c 'one "$1"' _ {}
import json
for k,v in {'揺れ':[18,16,17,19,20],'群の守り%':[-1.9,-2.3],'日の守り倍':[.96,.97],'見送る広がり(前の週の中央の倍)':[2.2,2.6],'注文_今の倍':[.975,.985],'注文_日の基準の倍':[.955,.9625],'注文_底':[91.,92.],'注文_群の損%':[2.6,2.9],'注文_上下の比':[.95,.96]}.items():
    for x in v: print(json.dumps({k:x},ensure_ascii=False))
P
