"""25巡目: 公開情報にある日中の決まり。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r23,r21,r15,r22,port9
from concurrent.futures import ProcessPoolExecutor
O,H,L,C,TS,ST=r23.O,r23.H,r23.L,r23.C,r23.TS,r23.ST;ny=r23.ny;HM=ny.hour.values*100+ny.minute.values;DAY=ny.normalize();NN=r23.NN;SG=port9.SEG;sh=port9.sh
IX={d:g for d,g in pd.Series(np.arange(len(TS))).groupby(DAY.values)}
def first(g,hm,upto):   # その時刻以降で最初の足(upto より前)
    q=g[(HM[g]>=hm)&(HM[g]<upto)];return q[0] if len(q) else None
def ideas():
    """考え方ごとに [(判断の時刻, 入る足, 向き, 損切りの値, 出る足)]"""
    T={k:[] for k in('寄り付きの幅と窓','夜に買い昼に売る','夜の向きを昼の最後に','荒い日の最初の30分を最後に','夜の幅の両側')};pc=pe=None;rg=[]
    for d,g in IX.items():
        g=g.values
        if pd.Timestamp(d).weekday()>4: continue
        a820,a850,a1300,a1330,a1630=first(g,820,830),first(g,850,900),first(g,1300,1310),first(g,1330,1340),first(g,1630,1700)
        r=g[(HM[g]>=845)&(HM[g]<905)];w=g[(HM[g]>=905)&(HM[g]<1600)];x=a1630 if a1630 is not None else g[HM[g]<1700][-1] if (HM[g]<1700).any() else None
        if len(r)==4 and pc and len(w) and x is not None:
            s=np.sign(O[r[0]]-pc);h,l=H[r].max(),L[r].min();q=w[(C[w]>h) if s>0 else (C[w]<l)] if s else []
            if len(q) and q[0]+1<x: T['寄り付きの幅と窓'].append((q[0]+1,s,l if s>0 else h,x))
        if a820 is not None and a1330 is not None: T['夜に買い昼に売る'].append((a820,-1,np.nan,a1330))
        if pe is not None and a820 is not None: T['夜に買い昼に売る'].append((pe,1,np.nan,a820))
        if pe is not None and None not in(a820,a1300,a1330):
            s=np.sign(O[a820]-O[pe]);T['夜の向きを昼の最後に'].append((a1300,s,np.nan,a1330)) if s else None
        if None not in(a820,a850,a1300,a1330):
            s=np.sign(O[a850]-O[a820])
            if s and len(rg)>=20 and rg[-1]>np.median(rg[-20:]): T['荒い日の最初の30分を最後に'].append((a1300,s,np.nan,a1330))
        if len(w) and x is not None:
            t0=pd.Timestamp(d).value-6*3600*10**9;n=np.arange(max(0,g[0]-90),w[0]);v=ny[n].values.astype('datetime64[ns]').astype('int64');n=n[(v>=t0)&(v<pd.Timestamp(d).value+8*3600*10**9)];z=g[(HM[g]>=800)&(HM[g]<1600)]
            if len(n)>=120:
                h,l=H[n].max(),L[n].min();q=z[(C[z]>h)|(C[z]<l)]
                if len(q) and q[0]+1<x: s=1 if C[q[0]]>h else -1;T['夜の幅の両側'].append((q[0]+1,s,l if s>0 else h,x))
        y=g[HM[g]<1700]
        if len(y): pc=C[y[-1]];rg.append(H[y].max()-L[y].min())
        pe=a1330
    return T
def path(T,k=0,late=0,cost=400.):
    """5分足ごとの損益(20日の値幅あたり)。k=後ろへずらす営業日(足の本数で276本ずつ)。"""
    r=np.zeros(len(C));n=0;skip=0
    for i,s,sl,x in T:
        w=x-i;d0=abs(O[i]-sl) if sl==sl else np.nan;i=i+late if k==0 else i+276*k;x=x if k==0 else i+w
        if x>=len(C) or x<=i or ST[i] or not NN[i]>0: skip+=1;continue
        n+=1;lv=(sl if k==0 else O[i]-s*d0);e=O[i];p=np.empty(x-i+1);p[:-1]=C[i:x];p[-1]=O[x]
        if lv==lv:
            q=np.where((L[i:x]<=lv) if s>0 else (H[i:x]>=lv))[0]
            if len(q): j=q[0];f=min(O[i+j],lv) if s>0 else max(O[i+j],lv);p[j:]=f
        v=np.diff(np.append(e,p))*s;v[0]-=cost/2
        if lv==lv and len(q): v[q[0]]-=cost/2
        else: v[-1]-=cost/2
        r[i:x+1]+=v/NN[i]
    assert n+skip==len(T);return r,n
def day(r): y=pd.Series(r).groupby(r23.UD).sum()[:'2026-11-30'];return y[y.index.weekday<5]
cut=lambda y:pd.concat([y[q:v] for q,v in(SG['選1'],SG['選2'])])
def one(x):
    k,T=x;r,n=path(T);y=day(r);f=lambda y:{s:round(float(sh(y[q:v])),2) for s,(q,v) in SG.items()};N=np.array([sh(cut(day(path(T,j)[0]))) for j in range(1,101)]);return k,r,n,len(T),f(y),(N<sh(cut(y))).mean(),f(day(path(T,0,1)[0])),f(day(path(T,cost=0.)[0]))
if __name__=='__main__':
    b=r15.day(r22.total(r22.bases())[0]);ok=[]
    with ProcessPoolExecutor(4) as P:
        for k,r,n,m,g,pc,l,z in P.map(one,ideas().items()):
            s=g['選1']>0 and g['選2']>0 and pc>=.95;print(k,'合図',m,'入った',n,g,'順位',round(pc*100),'元の組との相関',round(cut(day(r)).corr(cut(b)),2),'\n   5分遅れ',l,'\n   費用0',z,'★選' if s else '',flush=True)
    print('終了')
