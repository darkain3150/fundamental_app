"""173巡目の答え合わせ。決めごとは ../xauusd/TICK_RESULTS.md。画面には取引の数と合否だけを出す。1回だけ"""
import os,sys,json,time,numpy as np,pandas as pd,month173 as m,add173
from add173 import M,judge,cells
S=judge.S;P=[('2021-10-01','2022-12-31'),('2025-01-01','2025-12-31'),('2026-01-01','2026-11-30')]
def series(B,c):
    w=judge.cand2(B);g,k=np.zeros(B.nd),np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,c,g,k);x=pd.Series(g-k,index=pd.to_datetime(np.unique(B.day),unit='D'));return x[x.index.dayofweek<5]
def legs(F,a,b): return m.month(F,a,b),m.fix(F[1],a,b)
def main():
    p=S+'log.jsonl';L=[json.loads(x) for x in open(p)] if os.path.exists(p) else []
    assert not any(x.get('arg')=='173' for x in L),'173巡目の答え合わせは済んでいる'
    m.stops('lex_past.npz','lex_select.npz');a,b,yr=m.PER['B'];F=[m.Px(j,yr) for j in range(7)];C=add173.c2('B');t=[m.daily(x,a,b).reindex(C.index).fillna(0.) for x in legs(F,a,b)];k=[x.std() for x in t];s0=(t[0]/k[0]+t[1]/k[1]).std();kc=C.std();assert abs(m.sr(C)-1.313)<.002
    m.stops('seal.npz');B=judge.Box(M+'seal.npz');C=series(B,.0086);F=[m.Px(j,range(2021,2027)) for j in range(7)];v=[]
    for a,b in P:
        t=legs(F,a,b);print(a,'取引の数 月末',len(t[0]),'仲値',len(t[1]),flush=True);c=C[a:b];e=sum(m.daily(x,a,b).reindex(c.index).fillna(0.)/q for x,q in zip(t,k))/s0;assert len(c)>200;v.append((m.sr(e),m.sr(c/kc),m.sr(c/kc+.5*e)))
    ok=lambda i:bool(v[i][0]>0 and v[i][2]>v[i][1]);g=ok(0) and ok(1);used=sum(x['open'] for x in L);op=g and used<10;star=op and ok(2);n=3 if op else 2
    open(p,'a').write(json.dumps(dict(t=time.time(),arg='173',v=v[:n],open=int(op),star=star))+'\n');print('★ 合格の形あり' if star else '記録した(中身は見せない)')
if __name__=='__main__': main()
