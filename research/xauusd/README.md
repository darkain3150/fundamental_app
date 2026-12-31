# XAUUSD 検証(2026-12-31 リセット後)

ロジックは0本。残したのは、考え方を含まない道具だけ。
- load.py / prep.py: 受領した価格データの読み込みと点検、UTC付け
- fetch_regime.py: 公表日程などの取得
- events.py: 指標前後の新規停止(R14)
- why/: 候補が出なかった理由の逆算(R33)を置く場所

要件は docs/work/rules_trading.md と rules.md。以前のロジックと結果は archive/2026-12-31_reset/ に保管(使わない。R38)。
