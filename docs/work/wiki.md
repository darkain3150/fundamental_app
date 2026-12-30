# 知見wiki

1件ごとに W001 から連番で追記する。後から誤りと分かった知見は消さず、「無効」とその理由を追記する。

## 一覧

| ID | 分類 | 表題 | 状態(有効/要再確認/無効) |
|---|---|---|---|
| W001 | 作業環境 | ルールを会話の圧縮後も残すには、直下の CLAUDE.md を入口にする | 有効 |

## 記入テンプレート

```md
## W000 表題
- 日付 / 状態:
- 知見:
- 根拠(実測): コマンドと結果、URLと取得日
- なぜそうなるか: 複数の視点から
- 本質:
- 適用条件 / 適用できない場合:
- 未確認の点:
- 関連: F番号 / R番号
```

## 記録

## W001 ルールを会話の圧縮後も残すには、直下の CLAUDE.md を入口にする
- 日付 / 状態: 2026-12-30(UTC) / 有効
- 知見: プロジェクト直下の CLAUDE.md は、圧縮後にディスクから読み直される。`@相対パス` で取り込んだファイルは CLAUDE.md と一緒に読み込まれる。
- 根拠: 公式ドキュメントを2026-12-30に取得して確認
  - https://code.claude.com/docs/en/memory 「Project-root CLAUDE.md survives compaction: after `/compact`, Claude re-reads it from disk and re-injects it into the session.」「Imported files are expanded and loaded into context alongside the CLAUDE.md that references them.」
  - https://code.claude.com/docs/en/context-window 圧縮後に残るものの表
- なぜそうなるか
  - 保存の視点: ファイルにあるだけでは内容が残るだけで、Claude の文脈に戻る保証はない。
  - 読込の視点: 作業中に Read した内容や、サブディレクトリの CLAUDE.md は会話履歴に入るため、圧縮で要約され得る。
  - 運用の視点: 取り込みファイルも文脈を消費する。同ドキュメントは CLAUDE.md を200行未満にするよう勧めている。
- 本質: 「物理的に残す」と「必ず読み直される」は別の条件で、両方が必要。そのためルールは自動で取り込み、増え続ける指摘と知見は作業前に Read する構成にした。
- 適用できない場合: CLAUDE.md を含まないブランチから始めたセッションでは読み込まれない。
- 未確認の点: このセッションで実際に圧縮が起きた後の再読込は未実測(根拠はドキュメントの記載)。
- 関連: R04, R05, R06, R07
