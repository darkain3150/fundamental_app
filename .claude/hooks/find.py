#!/usr/bin/env python3
"""知見・指摘・データ台帳から、要る所だけを出す(R60)。全文を読む代わりに使う。
使い方: find.py W091 F023 …(本文) / find.py 語 …(題名に語を全部含む番号の一覧) / find.py 台帳(データ台帳の見出し) / find.py 台帳 206巡目(その節の本文)
出した番号は、着手記録の引用の点検に使う(出していない番号は引用できない)。"""
import json, os, re, sys, tempfile, time
ROOT = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = os.path.join(ROOT, "docs/work")
def shown_path():
    d = os.path.join(tempfile.gettempdir(), f"claude-rules-gate-{os.getuid()}"); os.makedirs(d, mode=0o700, exist_ok=True)
    return os.path.join(d, re.sub(r"\W", "_", ROOT) + ".shown.json")
def shown():
    try: return json.load(open(shown_path()))
    except (OSError, ValueError): return {}
def text(n):
    try: return open(os.path.join(WORK, n), encoding="utf-8").read()
    except OSError: return ""
def sections(t): return [x for x in re.split(r"^(?=## )", t, flags=re.M)[1:]]
def main(a):
    if not a: return print(__doc__)
    s = shown(); now = time.time()
    if a[0] == "台帳":
        for x in sections(text("data_profiles.md")):
            h = x.splitlines()[0]
            if len(a) == 1: print(h)
            elif all(w in h for w in a[1:]): print(x.rstrip()); s["台帳"] = now
    elif all(re.fullmatch(r"[FW]\d{3}", x) for x in a):
        for i in a:
            hit = [x for x in sections(text("findings.md" if i[0] == "F" else "wiki.md")) if x.startswith(f"## {i} ")]
            print(hit[0].rstrip() if hit else f"{i} の本文はない"); 
            if hit: s[i] = now
    else:
        for l in (text("findings.md") + text("wiki.md")).splitlines():
            if re.match(r"\| [FW]\d{3} ", l) and all(w in l for w in a): print(l)
    json.dump(s, open(shown_path(), "w"))
if __name__ == "__main__": main(sys.argv[1:])
