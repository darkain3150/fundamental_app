#!/usr/bin/env python3
"""渡された資料の原文を、読み直せる形に分ける。使い方: materials.py 抽出済みテキストのフォルダ
出力: docs/materials/(git に入れない)と、台帳 docs/work/materials.json。R48。"""
import hashlib, json, os, re, sys
ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
OUT, LIST = os.path.join(ROOT, "docs/materials"), os.path.join(ROOT, "docs/work/materials.json")
SIZE, WIDTH = 33000, 400   # 1回に読む字数の目安と、Read が行を切らない1行の長さ


def wrap(t):
    t = re.sub(r"\n\s*\n+", "\n", t)
    return [l[i:i + WIDTH] for l in t.splitlines() for i in range(0, max(len(l), 1), WIDTH)]


def main(src):
    """src/index.tsv: 番号, 毎回|順番, 元の名前の先頭(カンマ区切り), 題名, 抽出済みテキスト"""
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for row in open(os.path.join(src, "index.tsv"), encoding="utf-8").read().splitlines():
        mid, when, ups, title, path = row.split("\t")
        raw = open(os.path.join(src, path), encoding="utf-8").read()
        parts, n = [[]], 0
        for l in wrap(raw):
            if n + len(l) > SIZE:
                parts.append([]); n = 0
            parts[-1].append(l); n += len(l) + 1
        assert re.sub(r"\s", "", "".join("".join(p) for p in parts)) == re.sub(r"\s", "", raw), title   # 1字も落とさない
        names = []
        for i, p in enumerate(parts):
            f = f"{mid}.txt" if len(parts) == 1 else f"{mid}-{i + 1}.txt"
            open(os.path.join(OUT, f), "w", encoding="utf-8").write("\n".join(p) + "\n"); names.append(f)
        rows.append({"id": mid, "when": when, "uploads": ups.split(","), "title": title, "chars": len(raw), "sha256": hashlib.sha256(raw.encode()).hexdigest()[:16], "files": names})
    json.dump(rows, open(LIST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows: print(r["id"], r["when"], r["chars"], len(r["files"]), r["title"])


if __name__ == "__main__":
    main(sys.argv[1])
