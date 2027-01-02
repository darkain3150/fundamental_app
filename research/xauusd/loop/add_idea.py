"""案の登録口。標準入力の1行1案を点検し、通ったものだけ ideas.jsonl に足す(W195 と I016・I018・I020 の誤りの再発防止)
点検: 番号の重なり / 名前が部品に当たる / 合図が前半・後半とも30回以上 / 場面がきっかけの時の7割未満でだけ成立する(両側とも7割以上なら落とす) / 子を100回作れる。1つでも落ちたら、全部足さない"""
import sys,json,tempfile,os,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../loop_now');_a=sys.argv;sys.argv=_a[:1];import now;sys.argv=_a   # 合図は、今のループと同じ直近の期間で数える(T192。以前は古い期間で数えていた)
import loop
MIN=30
def check(new):
    """落ちた理由の一覧(空なら合格)"""
    old=loop.H;bad=[];ids=[a['id'] for a in loop.jl(old+'/ideas.jsonl')]
    for a in new: ids.count(a['id']) and bad.append(a['id']+' 番号が既にある')
    with tempfile.TemporaryDirectory() as d:
        open(d+'/ideas.jsonl','w').write(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in new));loop.H=d
        try: I=loop.ideas()
        except Exception as e: return bad+['名前か書式の誤り: '+repr(e)]
        finally: loop.H=old
    r=np.random.default_rng(0)
    for a in new:
        if a['id'] not in I: bad.append(a['id']+' 読めない(名前が部品にない)');continue
        g,c=I[a['id']]
        for x in g:
            n=[len(S.spots(x)) for S in(loop.A,loop.B)];print(a['id'],c['系統'],'合図(前半,後半)',n);min(n)<MIN and bad.append(f"{a['id']} 合図が足りない {n}")
            for f in x['c']:                                                # 選んでいない場面を落とす(215巡目、W251)
                q=[round(float(S.F[f][S.TI[x['t']]].mean()),2) if len(S.TI[x['t']]) else 0. for S in(loop.A,loop.B)];min(q)>=.7 and bad.append(f"{a['id']} 場面が選んでいない {loop.J['F'][f][0]} 成立 {q}")
            try: [loop.child(r,c,x) for _ in range(100)]
            except Exception as e: bad.append(a['id']+' 子を作れない '+repr(e))
    return bad
if __name__=='__main__':
    new=[json.loads(l) for l in sys.stdin if l.strip()];loop.setup();b=check(new)
    if b: print('登録しない:',*b,sep='\n  ');sys.exit(1)
    open(loop.H+'/ideas.jsonl','a').write(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in new));print('登録した',[a['id'] for a in new])
