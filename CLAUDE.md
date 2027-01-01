# 作業ルール(入口)

以下は厳守事項。会話の圧縮後・新しいセッションでも必ず従う。

@docs/work/rules.md

## 作業前(必須。フックが強制する)
1. `docs/work/` の `rules.md`、`rules_trading.md`、`findings.md`、`wiki.md`、`data_profiles.md` を Read で全文読む。続けて、フックが示す `docs/materials/` の資料の原文も全文読む(R48)
2. `docs/work/task_log.md` の先頭に着手記録を書く。使う指摘(F)・知見(W)の番号を引用し、知見に基づく推論と新規の推論を分ける
3. 着手記録に「逆算した理由の使い方」を書く。`research/xauusd/why/` の逆算文書のどの理由に当てるか(R33。検証でなければ「該当なし」と理由)
4. 着手記録に「記事の点検」を書く(系統=◯◯/数値だけ=はい・いいえ/問い=測る前の問いと答え)。巡の決めごとは、結果を見る前に単独でコミットする(F022。対応表は `docs/work/articles_map.md`)
5. データを検証に使うときは、先に `data_profiles.md` の台帳を作る(R12)

会話の要約に残っている内容で代用せず、必ずファイル本体を読む。

## 作業後(必須。フックが確認する)
1. 指摘を受けていれば `findings.md` に起票/更新する
2. 得られた知見を `wiki.md` に追記する
3. ユーザーが新たに指定したルール・数値を `rules.md` に追記する
4. `task_log.md` に「結果」と「記録」(更新した番号)を書き、コミットして作業ブランチへプッシュする
5. 巡を1つ終えたら `research/xauusd/ROUNDS.md` に1行足す(F022)
6. 候補が出なかった検証は、理由を逆算して `research/xauusd/why/` に残し、着手記録に「候補が出なかった理由」と文書名(why/◯◯.md)を書く(R33)

フックの本体は `.claude/hooks/rules_gate.py`、点検は `python3 .claude/hooks/test_rules_gate.py`。
