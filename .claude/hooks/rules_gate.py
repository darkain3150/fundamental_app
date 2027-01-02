#!/usr/bin/env python3
"""ルール・指摘・知見の参照と記録を義務付けるフック。仕様は docs/work/rules.md の R13。

SessionStart     既読を消し、指摘と知見の一覧と、読み直す資料(R48)を提示する(開始・再開・圧縮後)。
                 読んでいる途中か、読み終えて作業を始める前の圧縮では、既読を残して読み残しから続ける
UserPromptSubmit 依頼ごとに着手記録を求める状態へ戻す
PostToolUse      Read で実際に読んだ行を記録する
PreToolUse       全文既読と着手記録がそろうまで、作業系ツールを拒否する
Stop             結果の記録とコミットがなければ終了を差し戻す
"""
import fcntl, hashlib, json, os, re, shlex, subprocess, sys, tempfile

ROOT = os.path.realpath(os.environ.get("CLAUDE_PROJECT_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
WORK = os.path.join(ROOT, "docs/work")
REQUIRED = ["rules.md", "rules_trading.md", "findings.md", "wiki.md", "articles_map.md"]
# トークンを抑える決まり(R60): 二度読みと全文読みをやめる。代わりに、引用する番号は find.py で本文を出してからでないと使えない
MATSIZE = 12000   # 1回の圧縮ごとに読み直す資料の字数(以前は36000)
LOG = os.path.join(WORK, "task_log.md")
MAT, MATLIST = os.path.join(ROOT, "docs/materials"), os.path.join(WORK, "materials.json")   # 渡された資料の原文(R48)
UPLOADS = os.environ.get("RULES_GATE_UPLOADS") or os.path.expanduser("~/.claude/uploads")
START = ["知見に基づく推論", "知見にない新規の推論", "枝分け"]
READONLY = {"ls", "cat", "head", "tail", "grep", "rg", "wc", "pwd", "echo", "file", "stat", "date"}
GIT_READONLY = {"status", "log", "diff", "show"}


def text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def digest(path):
    return hashlib.sha256(text(path).encode()).hexdigest()


def state_path(sid):
    d = os.path.join(tempfile.gettempdir(), f"claude-rules-gate-{os.getuid()}")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return os.path.join(d, re.sub(r"[^\w-]", "_", sid) + ".json")


def fresh():
    return {"read": {}, "log": digest(LOG), "worked": False}


def load(sid):
    try:
        with open(state_path(sid)) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return fresh()


def save(sid, st):
    tmp = f"{state_path(sid)}.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, state_path(sid))


def materials():
    try:
        return json.loads(text(MATLIST) or "[]")
    except ValueError:
        return []


def assign(turn):
    """今回読む資料: 「毎回」は全部。「順番」はMATSIZE 字ずつの組を、読み終えて作業した後の読み直しのたびに1つ進める。"""
    ms, rest, n = materials(), [[]], 0
    for m in ms:
        if m["when"] == "順番":
            k = m["chars"] // len(m["files"])   # 原文が消えても組み分けが変わらないよう、台帳の字数で分ける
            for f in m["files"]:
                if rest[-1] and n + k > MATSIZE:
                    rest.append([]); n = 0
                rest[-1].append(f); n += k
    return [f for m in ms if m["when"] == "毎回" for f in m["files"]] + rest[turn % len(rest)]


def covered(ranges, total):
    got = set()
    for a, b in ranges:
        got.update(range(a, b + 1))
    return set(range(1, total + 1)) <= got


def unread_mat(st):
    """まだ読んでいない割り当て。原文のファイルがないものは止めず、missing で知らせる。"""
    out = []
    for f in st.get("mat", []):
        t = text(os.path.join(MAT, f))
        if t and not covered(st.get("matread", {}).get(f, []), len(t.splitlines())):
            out.append(f)
    return out


def loaded(n):
    """CLAUDE.md の @ 読み込みで、圧縮の後も自動で全文が渡る文書か(渡るなら Read を求めない)。"""
    a, b = "@docs/work/rules.md" in text(os.path.join(ROOT, "CLAUDE.md")), "@rules_trading.md" in text(os.path.join(WORK, "rules.md"))
    return n == "rules.md" and a or n == "rules_trading.md" and a and b


def lines_needed(n):
    """読む行数。wiki は一覧まで(本文は find.py で要る番号だけ)。"""
    t = text(os.path.join(WORK, n)).splitlines()
    return next((i for i, l in enumerate(t) if l.startswith("## W")), len(t)) if n == "wiki.md" else len(t)


def unseen(ids, st):
    """この文脈(前の開始・圧縮より後)で、find.py で本文を出していない番号。findings は全文を読むので F は除く。"""
    import find
    s = find.shown()
    return sorted(i for i in ids if i[0] == "W" and s.get(i, 0) < st.get("since", 0))


def missing(st):
    return [f for f in st.get("mat", []) if not text(os.path.join(MAT, f))]


def unregistered():
    """渡されたのに台帳へ登録していない文書(PDF・md・txt・docx)。価格データは data_profiles.md で扱う。"""
    known = {u for m in materials() for u in m["uploads"]}
    return sorted(f for _, _, fs in os.walk(UPLOADS) for f in fs
                  if f.lower().endswith((".pdf", ".md", ".txt", ".docx")) and not f.startswith(".") and f.split("-")[0] not in known)


def known_ids():
    return set(re.findall(r"^\| ([FW]\d{3}) ", text(os.path.join(WORK, "findings.md")) + "\n" + text(os.path.join(WORK, "wiki.md")), re.M))


HOWTO = "指摘・知見を探す: python3 .claude/hooks/find.py 語(一覧)/W091 F023(本文)/台帳 語(データ台帳)。W番号は本文を出してから引用する。"



def unread(st):
    out = []
    for n in REQUIRED:
        if loaded(n):
            continue
        total = lines_needed(n)
        got = set()
        for a, b in st["read"].get(n, []):
            got.update(range(a, b + 1))
        # 既読後に自分で追記した行まで読み直しを求めないよう、既読時点の行数で判定する
        need = min(total, st.get("total", {}).get(n, total))
        if not set(range(1, need + 1)) <= got:
            out.append(f"docs/work/{n}")
    return out


def entry():
    """task_log.md の先頭(最新)の記録"""
    parts = re.split(r"^(?=## T\d{3} )", text(LOG), flags=re.M)
    return parts[1] if len(parts) > 1 else ""


def field(e, name):
    m = re.search(rf"^- {re.escape(name)}[ \t]*[::][ \t]*(.*(?:\n[ \t]+.*)*)", e, re.M)
    return m.group(1).strip() if m else ""


def log_problems(st):
    if digest(LOG) == st["log"]:
        return ["今回の依頼の着手記録が docs/work/task_log.md にない(先頭に追加する)"]
    e = entry()
    bad = [f"最新の着手記録に「{n}」がない" for n in START if not field(e, n)]
    cited = set(re.findall(r"[FW]\d{3}", field(e, START[0])))
    if known_ids() and not cited & known_ids():
        bad.append("「知見に基づく推論」に、実在する F番号・W番号の引用がない(該当がなければ最も近い番号と、使えない理由を書く)")
    if cited - known_ids():
        bad.append("存在しない番号を引用している: " + ", ".join(sorted(cited - known_ids())))
    new = unseen(cited & known_ids(), st)
    if new:
        bad.append(f"本文を見ずに引用している: {' '.join(new)}(python3 .claude/hooks/find.py {' '.join(new)} で読む。R60)")
    if why_files() and not (cites_why(e, USE) or field(e, USE).startswith("該当なし")):
        bad.append(f"最新の着手記録に「{USE}」がない(R33。research/xauusd/why/ の逆算文書を挙げ、どの理由に当てる検証かを書く。検証でない作業は「該当なし」と理由)")
    return bad + article_problems(e)


ROUNDS = os.path.join(ROOT, "research/xauusd/ROUNDS.md")   # 巡ごとの系統と、数値だけの変更か(記事 M03 の決まりを数える。F022)
ARTICLE = "記事の点検"


def rounds():
    return [[x.strip() for x in l.strip("| \n").split("|")] for l in text(ROUNDS).splitlines() if re.match(r"\| \d+ \|", l)]


def article_problems(e):
    """記事の決まり: 同じ系統は3回まで、数値だけの変更は2割まで、測る前の問いに答える(M03・M04)。"""
    if not text(ROUNDS):
        return []
    v = field(e, ARTICLE)
    if re.match(r"該当なし.{3,}", v):
        return []
    fam, num = re.search(r"系統=([^/\n]+)", v), re.search(r"数値だけ=(はい|いいえ)", v)
    if not (fam and num and re.search(r"問い=\S", v)):
        return [f"最新の着手記録に「{ARTICLE}」がない(書式: 系統=◯◯/数値だけ=はい・いいえ/問い=測る前の問いと答え。検証でない作業は「該当なし」と理由。F022)"]
    r, out = rounds(), []
    if len(r) >= 3 and all(x[1] == fam.group(1).strip() for x in r[-3:]) and "利用者の依頼" not in v:
        out.append(f"「{fam.group(1).strip()}」が3回続いている。別の系統にする(ROUNDS.md、M03)")
    if num.group(1) == "はい" and sum(x[2] == "はい" for x in r[-9:]) >= 2:
        out.append("数値だけの変更が直近10巡の2割を超える。新しい考え方にする(ROUNDS.md、M03)")
    import audit   # 独立した監査(R59)
    n = audit.since()
    if n is not None and n >= audit.EVERY and "監査" not in fam.group(1):
        out.append(f"前の監査から{n}巡たった。先に独立した監査を受ける(docs/work/audit/README.md。R59)")
    return out + audit.problems()


def unfixed():
    """187巡目から: 決めごとと結果が同じコミットに入った巡と、一覧にない巡。"""
    f, out = "research/xauusd/TICK_RESULTS.md", []
    done = {int(n) for n in re.findall(r"^#+ (\d+)巡目の結果", text(os.path.join(ROOT, f)), re.M) if int(n) >= 187}
    for n in sorted(done)[-3:]:
        first = [git("log", "--reverse", "--format=%H", "-G", p, "--", f).stdout.split()[:1] for p in (f"^## {n}巡目", f"^##+ {n}巡目の結果")]
        if first[0] and first[0] == first[1]:
            out.append(f"{n}巡目: 決めごとと結果が同じコミットに入っている(決めごとは結果の前にコミットする)。取り消せないので、ROUNDS.md の「先に固定」に「確かめられない」と書く")
        if not any(x[0] == str(n) for x in rounds()):
            out.append(f"{n}巡目が ROUNDS.md にない")
    return [x for x in out if not any(r[0] == x.split("巡目")[0] and r[3] == "確かめられない" for r in rounds())]


USE, WHYNOT = "逆算した理由の使い方", "候補が出なかった理由"
NOCAND = re.compile(r"候補(?:は|が|:|:)?[^。\n]{0,12}?(?:0|0|なし|ない|無し|ありません|出な)")


NOCAND49 = re.compile(r"(?:候補|基準を満た(?:した|す)[^。\n]{0,8})(?:は|が|も)?(?:まだ|1つも|ひとつも|現時点では|、)*(?:0件|0本|なし|ない|無し|いません|ありません|出て(?:い)?ません|見つかって(?:い)?ません)")
RESULT = re.compile(r"(?:候補|基準を満た|合格)[^。\n]{0,20}?(?:0本|0件|なし|ない|無し|ありません|出ていません|出ません|いません)|シャープ|マイナス月|勝率|月平均|黒字|赤字")


def why_files():
    d = os.path.join(ROOT, "research/xauusd/why")
    return {f for f in os.listdir(d) if f.endswith(".md")} if os.path.isdir(d) else set()


def cites_why(e, name):
    """項目が、実在する逆算の文書(why/◯◯.md)を挙げているか。"""
    return bool(set(re.findall(r"why/([\w-]+\.md)", field(e, name))) & why_files())


def readonly(cmd):
    if re.search(r"[`>]|\$\(|<\(", re.sub(r"2>(&1|/dev/null)", "", cmd)):
        return False
    try:
        lex = shlex.shlex(cmd.replace("\n", ";"), posix=True, punctuation_chars="|&;")
        lex.whitespace_split = True
        words = list(lex)
    except ValueError:
        return False
    seg, segs = [], []
    for w in words + [";"]:
        if set(w) <= set("|&;"):
            segs.append(seg)
            seg = []
        else:
            seg.append(w)
    for s in filter(None, segs):
        if s[0] == "cd" and len(s) == 2:
            continue
        if s[0] == "git" and len(s) > 1 and s[1] in GIT_READONLY and not any(a.startswith("--output") for a in s):
            continue
        if s[0] == "python3" and len(s) > 1 and os.path.realpath(os.path.join(ROOT, s[1])) == os.path.join(ROOT, ".claude/hooks/find.py"):
            continue
        if s[0] not in READONLY or (s[0] == "rg" and any(a.startswith("--pre") for a in s)):
            return False
    return True


def exempt(tool, ti):
    if tool == "Bash":
        return readonly(ti.get("command", ""))
    if tool in ("Edit", "Write", "NotebookEdit"):
        p = os.path.realpath(ti.get("file_path") or ti.get("notebook_path") or "")
        return p.startswith(WORK + os.sep)
    return False


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=15)


def emit(event, **kw):
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, **kw}}, ensure_ascii=False))


PROMISE = re.compile(r"(次は|次に|これから|このあと|この後|続けて|引き続き|続いて|今から)[^。\n]{0,80}?(試し|試して|進め|始め|書き足し|増やし|検証し|測り|作り|作成し|実施し|確認し|調べ|やり|行い|着手し|続け|近づけ)(ます|ていきます|いきます)")


def last_text(d):
    """最後の返答の本文。入力に無ければ会話の記録から読む。"""
    if d.get("last_assistant_message"):
        return d["last_assistant_message"]
    try:
        for x in reversed(open(d["transcript_path"], encoding="utf-8").read().splitlines()[-40:]):
            r = json.loads(x)
            if r.get("type") == "user":
                return ""
            if r.get("type") == "assistant":
                t = "".join(b.get("text", "") for b in r["message"]["content"] if b.get("type") == "text")
                if t:
                    return t
    except (KeyError, OSError, ValueError, TypeError):
        pass
    return ""


def too_long(d):
    """途中報告とみなす長さ(200字超)か、表を含むか。"""
    t = last_text(d)
    return len(t) > 200 or bool(re.search(r"^\|.*\|\s*$", t, flags=re.M))


ASK = re.compile(r"(?:よいですか|いいですか|よろしいですか|よろしいでしょうか|しましょうか|進めますか|続けますか|許可をいただけ)")


def plain(d):
    return re.sub(r"「[^」]*」|`[^`]*`|^>.*$", "", last_text(d), flags=re.M)   # 引用は除く


def promises(d):
    t = plain(d)
    return [m.group(0) for m in PROMISE.finditer(t)]


def main():
    d = json.load(sys.stdin)
    ev, sid = d.get("hook_event_name", ""), d.get("session_id", "none")
    sub = bool(d.get("agent_id"))
    # 並列の Read が同時に状態を書き換えると既読が消えるため、終了まで排他にする
    lock = open(state_path(sid) + ".lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    if ev == "SessionStart":
        st = load(sid); st["since"] = __import__("time").time()
        if not (d.get("source") == "compact" and st.get("passed") is False and "mat" in st):
            st["read"], st["total"] = {}, {}
            if not st.get("mat"):
                st["mat"], st["matread"] = assign(st.get("turn", 0)), {}
            elif not unread_mat(st):   # 前回の割り当てを読み終えた時だけ次へ進める。読み残しは飛ばさず、読んだ行も残す
                st["turn"] = st.get("turn", 0) + 1
                st["mat"], st["matread"] = assign(st["turn"]), {}
        st["passed"] = False   # 次に作業系ツールを許可した時に True になる
        save(sid, st)
        docs, mats = [os.path.basename(p) for p in unread(st)], unread_mat(st)
        emit(ev, additionalContext="【作業ルール】作業の前に" + (" docs/work の " + "、".join(docs) + " を Read で読み(wiki.md は「## W000」の前の一覧まで)、" if docs else "(必読の文書は読み終えていて、作業はまだ始めていない)") + "docs/work/task_log.md の先頭に着手記録を書くこと。そろうまで作業系ツールは拒否される。" +
             (f"\n【渡された資料(R48)】次の原文も Read で全文読む(docs/materials/): {'、'.join(mats)}" if mats else "") +
             (f"\n【原文が見つからない資料】{'、'.join(missing(st))} は読めない。要約で代用せず、利用者に再送を頼む。" if missing(st) else "") + "\n" + HOWTO)
    elif ev == "SubagentStart" and d.get("agent_type") == "Explore":
        return   # 監査役(R59)には、書き手の知見・指摘の一覧を見せない
    elif ev == "SubagentStart":
        emit(ev, additionalContext="このリポジトリの規則: docs/work/rules.md を Read で読んで従う。推測で答えず、確認していないことは未確認と書く。関係する指摘(F)と知見(W)は docs/work の findings.md と wiki.md を読む。\n" + HOWTO)
    elif ev == "UserPromptSubmit" and not sub:
        st = load(sid)
        st["log"], st["worked"] = digest(LOG), False
        save(sid, st)
        emit(ev, additionalContext="【作業ルール】この依頼で作業するなら、先に task_log.md の先頭へ着手記録(知見に基づく推論/知見にない新規の推論/枝分け)を書く。指摘を受けた場合は findings.md に起票する。未読: " +
             ("、".join(unread(st)) or "なし") + "。" + HOWTO)
    elif ev == "PostToolUse" and d.get("tool_name") == "Read" and not sub:
        p = os.path.realpath(d["tool_input"].get("file_path", ""))
        n = os.path.basename(p)
        if os.path.dirname(p) == WORK and n in REQUIRED:
            total = lines_needed(n)
            resp = d.get("tool_response")
            f = (resp.get("file") if isinstance(resp, dict) else None) or {}
            a = f.get("startLine") or d["tool_input"].get("offset") or 1
            cnt = f.get("numLines") or d["tool_input"].get("limit") or len(text(p).splitlines())
            st = load(sid)
            st["read"].setdefault(n, []).append([a, a + cnt - 1])
            st.setdefault("total", {})[n] = total
            save(sid, st)
        elif os.path.dirname(p) == os.path.realpath(MAT):
            total = len(text(p).splitlines())
            resp = d.get("tool_response")
            f = (resp.get("file") if isinstance(resp, dict) else None) or {}
            a = f.get("startLine") or d["tool_input"].get("offset") or 1
            cnt = f.get("numLines") or d["tool_input"].get("limit") or total
            st = load(sid)
            st.setdefault("matread", {}).setdefault(n, []).append([a, a + cnt - 1])
            save(sid, st)
    elif ev == "PreToolUse" and not sub:
        if exempt(d.get("tool_name"), d.get("tool_input") or {}):
            return
        st = load(sid)
        bad = [f"未読: {p}(Read で全文を読む)" for p in unread(st)] + [f"未読の資料: docs/materials/{f}(Read で全文を読む。R48)" for f in unread_mat(st)] + log_problems(st)
        if bad:
            emit(ev, permissionDecision="deny", permissionDecisionReason="作業ルール R07/R13 により停止。\n- " + "\n- ".join(bad))
        elif not (st["worked"] and st.get("passed")):
            st["worked"] = st["passed"] = True
            save(sid, st)
    elif ev == "Stop" and not sub:
        st = load(sid)
        quiet = d.get("stop_hook_active") or d.get("background_tasks")
        why = field(entry(), "会話で報告する理由")
        # 途中経過(R46)の中でも「候補なし」とは書かない(R49)。質問への回答や誤りの訂正は除く
        if st.get("worked") and not d.get("stop_hook_active") and why.startswith("R46") and NOCAND49.search(plain(d)):
            print(json.dumps({"decision": "block", "reason": "作業ルール R49: 途中経過に「候補なし」と書かない。今動いていることと、次の作業を書く。"}, ensure_ascii=False))
            return
        # 結果への言及は、裏で検証が動いていても報告にあたる(F013)
        if st.get("worked") and not d.get("stop_hook_active") and not why and RESULT.search(plain(d)):
            print(json.dumps({"decision": "block", "reason": "作業ルール R31/R34: 基準を満たすまで、結果を会話に書かない。「候補なし」の一文も報告にあたる。結果に触れた文を消す。"}, ensure_ascii=False))
            return
        if st.get("worked") and not d.get("stop_hook_active") and NOCAND.search(field(entry(), "結果")) and not cites_why(entry(), WHYNOT):
            print(json.dumps({"decision": "block", "reason": f"作業ルール R33: 候補が出なかった検証なのに「{WHYNOT}」がない。理由を逆算し、文書 why/◯◯.md と、直接・検知・仕組みの視点の理由を書く。"}, ensure_ascii=False))
            return
        if st.get("worked") and not quiet and not why and NOCAND.search(field(entry(), "結果")):
            print(json.dumps({"decision": "block", "reason": "作業ルール R34: 基準を満たした候補がないのに、検証が動いていない。次の検証をこの手番で始める。"}, ensure_ascii=False))
            return
        if not quiet and st.get("worked") and too_long(d) and not field(entry(), "会話で報告する理由"):
            print(json.dumps({"decision": "block", "reason": "作業ルール R31: 会話での報告は基準を満たした時だけ。途中の成績や表は文書に残し、返答は短い一文にする。基準クリア・質問への回答・続行不能・誤りの訂正なら、着手記録に「- 会話で報告する理由:」を書く。"}, ensure_ascii=False))
            return
        ask = [] if quiet or field(entry(), "会話で報告する理由") else ASK.findall(plain(d))
        if ask:
            print(json.dumps({"decision": "block", "reason": "作業ルール R27/R32: 検証とその継続に許可は不要。尋ねずに実行する。本番の売買・プルリクエスト・支払い・環境の設定変更の確認なら、着手記録に「- 会話で報告する理由:」を書く。"}, ensure_ascii=False))
            return
        hit = [] if quiet else promises(d)
        if hit:
            print(json.dumps({"decision": "block", "reason": "作業ルール R30: 始めていない作業を「やります」と書いて終わろうとしている。今その作業を始めるか、約束の文を取り消して未着手と書く。\n- " + "\n- ".join(hit[:3])}, ensure_ascii=False))
            return
        if not st["worked"] or d.get("stop_hook_active") or d.get("background_tasks"):
            return
        e, bad = entry(), []
        for n in ("結果", "記録"):
            if not field(e, n):
                bad.append(f"task_log.md の最新の記録に「{n}」がない(記録には更新した F/W/R 番号、なければ「なし」と理由)")
        if git("status", "--porcelain", "--", "docs/work", "research/xauusd/why").stdout.strip():
            bad.append("docs/work か research/xauusd/why に未コミットの記録がある")
        if unregistered():
            bad.append("渡された資料が台帳にない(.claude/hooks/materials.py で登録する。R48): " + "、".join(unregistered()[:5]))
        bad += unfixed()
        up = git("rev-list", "--count", "@{u}..HEAD")
        if up.returncode or up.stdout.strip() != "0":
            bad.append("未プッシュのコミットがある、または追跡先ブランチがない")
        if bad:
            print(json.dumps({"decision": "block", "reason": "作業ルール R08/R13: 作業後の記録が未完了。\n- " + "\n- ".join(bad)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
