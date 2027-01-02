#!/usr/bin/env python3
"""独立した監査(R59)。使い方: audit.py brief(監査役に渡す利用者の原文を作る) / audit.py check(返事のもれと、次の監査までの巡数)
監査役に渡すのは、利用者の原文(解釈なし)と、書き手の理由を含まない事実の表(docs/work/audit/facts.md)だけ。"""
import os, re, sys
ROOT = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
W = os.path.join(ROOT, "docs/work"); A = os.path.join(W, "audit"); EVERY = 5   # 監査の間隔(巡)。Claude が置いた値
def text(p):
    try: return open(p, encoding="utf-8").read()
    except OSError: return ""
def brief():
    t = text(W + "/rules_trading.md"); t = t[t.index("## 原文"):t.index("## 解釈と未確定点")]
    r = text(W + "/rules.md"); live = r[:r.index("### 廃止したルール")]
    q = [m.group(0) for m in re.finditer(r"^- R(\d+) .*(?:\n  - .*)*", live, re.M) if int(m.group(1)) >= 14]
    q = [re.sub(r"\n  - .*", "", x) for x in q]                          # 下の段の補足は Claude が書いた行なので外す
    return "# 利用者の原文(機械で抜き出した。書き手の解釈は含まない)\n\n" + t.replace("## 原文", "## 最初の依頼") + "\n## その後の発言(古い順。後のものが優先)\n" + "\n".join(q) + "\n"
def problems():
    out = []
    for f in sorted(os.listdir(A)) if os.path.isdir(A) else []:
        if not re.fullmatch(r"A\d{3}\.md", f): continue
        if not re.search(r"^- 監査した時点の巡: \d+", text(f"{A}/{f}"), re.M): out.append(f"監査 {f} に「- 監査した時点の巡: 番号」の行がない")
        for x in re.split(r"^(?=### 指摘)", text(f"{A}/{f}"), flags=re.M)[1:]:
            if not re.search(r"^- 返事: (採用|不採用|利用者へ).{5,}", x, re.M): out.append(f"監査 {f} の「{x.splitlines()[0][4:40]}」に返事がない(- 返事: 採用/不採用/利用者へ と理由)")
    return out
def since():
    n = [int(x) for x in re.findall(r"^\| (\d+) \|", text(ROOT + "/research/xauusd/ROUNDS.md"), re.M)]
    a = [int(x) for x in re.findall(r"^- 監査した時点の巡: (\d+)", "\n".join(text(f"{A}/{f}") for f in (os.listdir(A) if os.path.isdir(A) else []) if re.fullmatch(r"A\d{3}\.md", f)), re.M)]
    return (max(n, default=0) - max(a)) if a else None
if __name__ == "__main__":
    if sys.argv[1:] == ["brief"]:
        os.makedirs(A, exist_ok=True); open(A + "/brief.md", "w", encoding="utf-8").write(brief()); print("書いた", len(brief()), "字")
    else: print("返事のもれ:", problems() or "なし", "/ 前の監査からの巡:", since())
