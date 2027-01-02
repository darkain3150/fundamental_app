#!/usr/bin/env python3
"""rules_gate.py の点検。一時フォルダの複製に対して実行し、本物の記録には触れない。"""
import json, os, shutil, subprocess, sys, tempfile, uuid
SRC = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
T = tempfile.mkdtemp(); R = os.path.join(T, "repo"); W = os.path.join(R, "docs/work")
shutil.copytree(os.path.join(SRC, "docs/work"), W); os.path.exists(W + "/materials.json") and os.remove(W + "/materials.json")   # 逆算文書(why/)は複製しない。あとの項目で別に作る
run = lambda *a: subprocess.run(a, cwd=R, check=True, capture_output=True)
subprocess.run(["git", "init", "-q", "--bare", T + "/remote"], check=True)
run("git", "init", "-q", "-b", "t"); run("git", "remote", "add", "origin", T + "/remote")
def push():
    run("git", "add", "-A"); run("git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "t"); run("git", "push", "-qu", "origin", "t")
push()
sid = "test-" + uuid.uuid4().hex; fails = 0
def hook(ev, **kw):
    p = subprocess.run([sys.executable, os.path.join(SRC, ".claude/hooks/rules_gate.py")], input=json.dumps({"hook_event_name": ev, "session_id": sid, **kw}),
                       capture_output=True, text=True, env={**os.environ, "CLAUDE_PROJECT_DIR": R, "RULES_GATE_UPLOADS": T + "/up"})
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout) if p.stdout.strip() else {}
def denied(tool="Bash", **ti): return hook("PreToolUse", tool_name=tool, tool_input=ti).get("hookSpecificOutput", {}).get("permissionDecision") == "deny"
def check(name, ok):
    global fails; fails += not ok; print("OK  " if ok else "NG  ", name)
def read(n, **k): hook("PostToolUse", tool_name="Read", tool_input={"file_path": f"{W}/{n}", **k}, tool_response={})
def log(body):
    p = W + "/task_log.md"; s = open(p).read(); i = s.index("## T"); open(p, "w").write(s[:i] + body + "\n" + s[i:])
FILES = ["rules.md", "rules_trading.md", "findings.md", "wiki.md", "articles_map.md"]
def find(*a): return subprocess.run([sys.executable, os.path.join(SRC, ".claude/hooks/find.py"), *a], capture_output=True, text=True, env={**os.environ, "CLAUDE_PROJECT_DIR": R}).stdout
hook0 = hook
def hook(ev, **kw):
    o = hook0(ev, **kw)
    if ev == "SessionStart": find("W002")   # 点検で引用する番号の本文を出しておく
    return o
c = hook("SessionStart", source="startup")["hookSpecificOutput"]["additionalContext"]; check("開始時は一覧でなく探し方だけを渡す", "find.py" in c and len(c) < 1500)
hook("UserPromptSubmit", prompt="x")
check("未読なら実行を拒否", denied(command="python3 a.py")); check("未読ならコード編集を拒否", denied("Edit", file_path=R + "/app.py")); check("未読ならサブエージェント起動を拒否", denied("Agent", prompt="x"))
check("閲覧だけのコマンドは許可", not denied(command="cat a.md | head -3 && git status"))
for x in ("cat a > b", "echo $(rm x)", "ls; rm x", "git push", "ls\nrm x", "ls & rm x", "git diff --output=x"): check(f"閲覧に見せた変更を拒否: {x!r}", denied(command=x))
check("記録ファイルの編集は許可", not denied("Edit", file_path=W + "/task_log.md"))
for n in FILES[:-1]: read(n)
read(FILES[-1], offset=1, limit=2); check("一部だけの読みは未読扱い", denied(command="python3 a.py")); read(FILES[-1])
check("全文既読でも着手記録がなければ拒否", denied(command="python3 a.py"))
B = "## T998 t\n- 知見に基づく推論: {}\n- 知見にない新規の推論: b\n- 枝分け: c\n"
log(B.format("引用なし")); check("番号の引用がなければ拒否", denied(command="python3 a.py"))
log(B.format("W999 を使う")); check("実在しない番号なら拒否", denied(command="python3 a.py"))
find("ルール"); log(B.format("W010 を使う")); check("本文を出していない知見の引用を拒否(R60)", denied(command="python3 a.py")); find("W010"); check("本文を出せば引用できる", not denied(command="python3 a.py"))
hook("UserPromptSubmit", prompt="x"); check("探す道具は、そろう前でも使える", not denied(command="python3 .claude/hooks/find.py W001")); check("探す道具に続けた変更は拒否", denied(command="python3 .claude/hooks/find.py W001; rm x"))
log(B.format("W002 と F001 を使う")); check("そろえば許可", not denied(command="python3 a.py"))
check("記録なしの終了を差し戻す", hook("Stop").get("decision") == "block"); check("差し戻しは繰り返さない", not hook("Stop", stop_hook_active=True))
log(B.format("W002") + "- 結果: d\n- 記録: W002\n"); check("未コミットの終了を差し戻す", hook("Stop").get("decision") == "block")
push(); check("記録とプッシュ後は終了できる", not hook("Stop"))
hook("UserPromptSubmit", prompt="y"); check("次の依頼では新しい着手記録を要求", denied(command="python3 a.py")); check("作業のない会話は止めない", not hook("Stop"))
log(B.format("W002")); check("既読は依頼をまたいで有効", not denied(command="python3 a.py"))
hook("SessionStart", source="compact"); check("圧縮後は読み直しを要求", denied(command="python3 a.py"))
stop = lambda m, **k: hook("Stop", last_assistant_message=m, **k).get("decision") == "block"
hook("UserPromptSubmit", prompt="z")
for m in ("次は、入り口も決済も別々の仮説を増やし、同じ測り方で試していきます。", "これからやります。", "続けて検証します"): check(f"始めていない約束での終了を差し戻す: {m[:12]}", stop(m))
for m in ("98本を測り終えました。残りは未着手です。", "「これからやります。」を厳禁にしました。", "この測り方は続けます。"): check(f"約束でない文は止めない: {m[:12]}", not stop(m))
check("約束の差し戻しは繰り返さない", not stop("これからやります。", stop_hook_active=True))
tp = T + "/t.jsonl"; open(tp, "w").write(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "次は残りを試します。"}]}}, ensure_ascii=False))
check("会話の記録からも約束を見つける", hook("Stop", transcript_path=tp).get("decision") == "block")
for n in FILES: read(n)
hook("UserPromptSubmit", prompt="q"); log(B.format("W002") + "- 結果: d\n- 記録: W002\n"); denied(command="python3 a.py"); push()
check("基準クリアでない長い返答を差し戻す", stop("途中の成績です。" * 40)); check("途中の表を差し戻す", stop("| a | b |\n|---|---|\n| 1 | 2 |"))
check("許可の質問を差し戻す", stop("自動で再開する設定を入れてよいですか?")); check("引用した質問は止めない", not stop("「入れてよいですか」と尋ねたのは誤りでした。"))
check("短い一文は止めない", not stop("検証を記録しました。"))
log(B.format("W002") + "- 結果: d\n- 記録: W002\n- 会話で報告する理由: 基準クリア\n"); push(); check("理由があれば長い報告も通す", not stop("候補の成績です。" * 40))
Y=R+"/research/xauusd/why"; os.makedirs(Y); open(Y+"/T900.md","w").write("x"); push(); hook("UserPromptSubmit", prompt="w")
E0=B.format("W002"); U="- 逆算した理由の使い方: why/T900.md の1番に当てる\n"; Z="- 結果: 基準を満たした候補は0。\n- 記録: W002\n"
log(E0); check("逆算文書があるのに使い方がなければ拒否", denied(command="python3 a.py"))
log(E0+"- 逆算した理由の使い方: why/T999.md\n"); check("実在しない逆算文書なら拒否", denied(command="python3 a.py"))
log(E0+"- 逆算した理由の使い方: 該当なし(文書の修正だけ)\n"); check("該当なしと理由があれば許可", not denied(command="python3 a.py"))
log(E0+U); check("逆算の使い方があれば許可", not denied(command="python3 a.py"))
log(E0+U+Z); push(); check("候補0で理由がない終了を差し戻す", "候補が出なかった理由" in hook("Stop").get("reason",""))
log(E0+U+Z+"- 候補が出なかった理由: 重なり\n"); push(); check("逆算文書を挙げない理由は差し戻す", hook("Stop").get("decision")=="block")
log(E0+U+Z+"- 候補が出なかった理由: 重なり(why/T900.md)\n"); push(); check("候補0で検証が動いていなければ差し戻す", "R34" in hook("Stop").get("reason","")); check("検証が動いていれば終了できる", not hook("Stop", background_tasks=[1]))
F13="理由に当てた追加検証も終えましたが、基準を満たした候補はありません。"
check("候補なしの一文を差し戻す(F013の実際の文)", stop(F13)); check("検証が動いていても候補なしの報告は差し戻す", stop(F13, background_tasks=[1])); check("結果に触れない短い返答は通す", not stop("ルール違反でした。", background_tasks=[1]))
log(E0+U+"- 結果: d\n- 記録: W002\n- 会話で報告する理由: R46(作業の切り替わり)\n"); push(); check("途中経過でも候補なしの文は差し戻す(R49)", "R49" in hook("Stop", last_assistant_message="ループは動いています。候補はまだありません。", background_tasks=[1]).get("reason","")); check("動きだけの途中経過は通す(R49)", not hook("Stop", last_assistant_message="ループは動いています。候補2に足す形を探しています。", background_tasks=[1]))
log(E0+U+"- 結果: 候補あり\n- 記録: W002\n"); push(); check("候補がある時は理由を求めない", not hook("Stop"))
# ---- 渡された資料の読み直し(R48)
MD=R+"/docs/materials"; os.makedirs(MD); os.makedirs(T+"/up"); X=lambda i,w,fs,u: {"id":i,"when":w,"uploads":[u],"title":i,"files":fs,"chars":30000*len(fs)}
for f in ("A","W1","W2","B","C"): open(f"{MD}/{f}.txt","w").write(("あ"*100+"\n")*250)
json.dump([X("M01","順番",["W1.txt","W2.txt"],"u1"),X("M02","毎回",["A.txt"],"u2"),X("M03","順番",["B.txt"],"u3"),X("M04","順番",["C.txt"],"u4")],open(W+"/materials.json","w")); open(R+"/.gitignore","w").write("docs/materials/\n"); push()
def mread(n,**k): hook("PostToolUse",tool_name="Read",tool_input={"file_path":f"{MD}/{n}",**k},tool_response={})
def reset():
    c=hook("SessionStart",source="compact")["hookSpecificOutput"]["additionalContext"]; [read(n) for n in FILES]; hook("UserPromptSubmit",prompt="m"); log(E0+U+"- 結果: d\n- 記録: W002\n"); return c
c=reset(); check("圧縮後に、毎回読む資料と順番の資料を示す", all(x in c for x in ("A.txt","W1.txt")) and "W2.txt" not in c and len(c) < 10000); check("資料が未読なら拒否", denied(command="python3 a.py"))
mread("A.txt"); mread("W1.txt",offset=1,limit=249); check("資料の一部だけの読みは未読扱い", denied(command="python3 a.py"))
c=reset(); check("読み残したら次へ進まない", "W1.txt" in c)
for n in ("A","W1"): mread(n+".txt")
check("資料も読めば許可", not denied(command="python3 a.py")); c=reset(); check("読み終えたら次の資料へ進む", all(x in c for x in ("A.txt","W2.txt")) and "W1.txt" not in c)
# 読む途中・直後の圧縮では、読み残しから続ける(R48 の運用変更)
S=lambda src="compact": hook("SessionStart",source=src)["hookSpecificOutput"]["additionalContext"]
c=S(); check("読み終えた直後の圧縮では必読の既読を残す", "rules_trading.md" not in c and "W2.txt" in c and len(c)<10000)
mread("A.txt"); mread("W2.txt",offset=1,limit=100); c=S(); check("読む途中の圧縮では残りだけを示す", "W2.txt" in c and "A.txt" not in c); check("読み残しがあれば拒否", denied(command="python3 a.py"))
mread("W2.txt",offset=101,limit=150); check("残りを読めば許可", not denied(command="python3 a.py"))
c=S(); check("作業した後の圧縮では必読を最初から、資料は次の組", "rules_trading.md" in c and "B.txt" in c and "W2.txt" not in c); check("作業した後の圧縮では拒否", denied(command="python3 a.py"))
[read(n) for n in FILES]; mread("B.txt",offset=1,limit=100); c=S("startup"); check("新しい開始では必読を読み直し、資料は同じ組を続ける", "rules_trading.md" in c and "B.txt" in c)
[read(n) for n in FILES]; mread("B.txt",offset=101,limit=150); check("資料の読んだ行は残る", denied(command="python3 a.py")); mread("A.txt"); check("全部そろえば許可", not denied(command="python3 a.py"))
os.remove(MD+"/C.txt"); c=reset(); check("原文がない時は再送を頼むよう知らせる", "原文が見つからない" in c and "再送" in c)
for n in ("A",): mread(n+".txt")
check("原文がない資料で作業を止め続けない", not denied(command="python3 a.py")); push()
open(T+"/up/zzz-new.pdf","w").write("x"); check("登録していない資料があれば終了を差し戻す", "台帳にない" in hook("Stop").get("reason","")); os.remove(T+"/up/zzz-new.pdf"); check("登録済みなら終了できる", not hook("Stop"))
RD=R+"/research/xauusd/ROUNDS.md"; rd=lambda rows: open(RD,"w").write("".join(f"| {n} | {f} | {k} | {c} |  |\n" for n,f,k,c in rows))
base=B.format("W002")+"- 逆算した理由の使い方: 該当なし(点検)\n"; A="- 記事の点検: 系統={}/数値だけ={}/問い=独立か→いいえ{}\n"
rd([(181,"甲","いいえ","はい"),(182,"乙","はい","はい"),(183,"乙","いいえ","はい"),(184,"乙","いいえ","はい")])
log(base); check("記事の点検がなければ拒否", denied(command="python3 a.py"))
log(base+"- 記事の点検: 系統=甲/数値だけ=いいえ\n"); check("問いがなければ拒否", denied(command="python3 a.py"))
log(base+A.format("乙","いいえ","")); check("同じ系統の4回目を拒否", denied(command="python3 a.py"))
log(base+A.format("乙","いいえ","/利用者の依頼")); check("利用者の依頼なら同じ系統も許可", not denied(command="python3 a.py"))
log(base+A.format("甲","はい","")); check("数値だけの2回目は許可", not denied(command="python3 a.py"))
rd([(181,"甲","はい","はい"),(182,"乙","はい","はい"),(183,"丙","いいえ","はい")])
log(base+A.format("甲","はい","")); check("数値だけの3回目を拒否", denied(command="python3 a.py"))
log(base+"- 記事の点検: 該当なし(文書の修正だけ)\n"); check("該当なしと理由があれば記事の点検も許可", not denied(command="python3 a.py"))
TR=R+"/research/xauusd/TICK_RESULTS.md"; fin=base+"- 記事の点検: 該当なし(文書の修正だけ)\n- 結果: d\n- 記録: W002\n"
log(fin); open(TR,"w").write("## 187巡目: x\n### 187巡目の結果\n"); rd([(187,"甲","いいえ","はい")]); push(); check("決めごとと結果が同じコミットなら差し戻す", "同じコミット" in hook("Stop").get("reason",""))
rd([(187,"甲","いいえ","確かめられない")]); push(); check("確かめられないと書けば通す", not hook("Stop"))
open(TR,"a").write("## 188巡目: x\n"); push(); open(TR,"a").write("### 188巡目の結果\n"); push(); check("一覧にない巡を差し戻す", "188巡目が" in hook("Stop").get("reason",""))
rd([(187,"甲","いいえ","確かめられない"),(188,"乙","いいえ","はい")]); push(); check("先に固定した巡は通す", not hook("Stop"))
# CLAUDE.md が自動で読み込む文書は、読み直しを求めない(R60)
need=lambda c: c.split(" を Read")[0]; n0=next(i for i,l in enumerate(open(W+"/wiki.md").read().splitlines()) if l.startswith("## W"))
open(R+"/CLAUDE.md","w").write("@docs/work/rules.md\n"); c=S("startup"); check("自動で渡る文書の二度読みを求めない", "rules" not in need(c) and "findings.md" in need(c))
read("findings.md"); read("articles_map.md"); read("wiki.md",offset=1,limit=n0-1); check("wiki を一覧の途中まででは未読", "wiki.md" in need(S()))
read("wiki.md",offset=1,limit=n0); check("wiki は一覧まで読めば既読", "wiki.md" not in need(S()))
shutil.rmtree(T); print("失敗", fails); sys.exit(bool(fails))
