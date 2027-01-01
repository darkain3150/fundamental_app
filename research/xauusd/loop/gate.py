"""関門2(伏せた 2023〜2024年)と関門3(封印)。決めごとは README.md。返すのは合否だけで、値は W/HIDDEN/ と mine/SEALED/ に書き、開かない(固定)"""
import os,sys,json,time,numpy as np
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../mine',H+'/..']
import engine
from engine import W,Side
D=W+'HIDDEN/'
def position(S,book):
    """組の持ち高。book: [(形の一覧, 揺れの一覧, 重さ)]、幅 m は選んだ側で決めた値"""
    w=np.zeros(len(S.x))
    for F,sd,k in book['members']:
        for g,s in zip(F,sd): S.run(g,True);w+=S.w_/s*k
    return engine.band(w,S.N,S.st,S.b,book['m'])
def confirm(book):
    os.makedirs(D,exist_ok=True);p=D+'log.jsonl';used=sum(1 for _ in open(p)) if os.path.exists(p) else 0
    if used>=20: return None
    S=Side(W+'C.npz');o=[]
    for late in(False,True): S.world(0,late);y=S.net(position(S,book));o.append([S.whole(S.resid(y,book['beta'])),S.gain(y,book['sd'])])
    ok=bool(o[0][0]>0 and o[0][1]>0 and o[1][1]>0);open(p,'a').write(json.dumps(dict(t=time.time(),v=o,ok=ok,key=book['key']))+'\n');return ok
def sealed(book):
    import rb_path,judge
    from prep import small
    M=rb_path.M;p=judge.S+'log.jsonl';used=sum(json.loads(x)['open'] for x in open(p)) if os.path.exists(p) else 0;f=W+'seal_tmp.npz';Z=np.load(M+'lex_seal.npz');o={k:Z[k] for k in Z.files};o['c2']=judge.cand2(small('lex_seal.npz'));np.savez(f,**o);S=Side(f);os.remove(f);y=S.net(position(S,book));c=S.c/book['sd'][0];z=c+.5*y/book['sd'][1];a,u,v=S.parts(y),S.parts(c),S.parts(z);ok=lambda i:bool(a[i]>0 and v[i]>u[i]);g=ok(0) and ok(1);op=g and used<10;star=op and ok(2);k=3 if op else 2
    open(p,'a').write(json.dumps(dict(t=time.time(),loop=book['key'],E=a[:k].tolist(),C=u[:k].tolist(),CE=v[:k].tolist(),open=int(op),star=star))+'\n');return star
