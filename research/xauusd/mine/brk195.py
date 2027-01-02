"""195巡目: 前の抜けが失敗した後の、次の抜けの買い。決めごとは ../TICK_RESULTS.md。使い方: brk195.py mat / look / (なし) / fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,case188 as k8
import numba as nb
m=k8.m
@nb.njit(cache=True)
def events(c,hi,N,w):
    """5日の高値を終値で上に抜けた所を1つずつ数える。結果(+1N が先=1、-1N が先=-1)が決まるまで次を数えない。戻り: 合図の時点で分かっている前回の結果(0=前回なし)"""
    L=len(c);g=np.zeros(L,np.int64);last=0;on=False;lv=0.;u=0.
    for i in range(w,L):
        if on:
            if c[i]>=lv+u: last=1;on=False
            elif c[i]<=lv-u: last=-1;on=False
            continue
        if not(N[i]>0): continue
        if c[i]>hi[i] and c[i-1]<=hi[i-1]:
            g[i]=last;on=True;lv=hi[i];u=N[i]
    return g
def rec(B):
    T,sv=B.tf(15);e=T.e.values;c=T.c.values.astype(float);h=T.h.values.astype(float);N=B.N[e];hi=pd.Series(h).shift().rolling(460).max().values;hi=np.where(np.isfinite(hi),hi,1e18);g=events(c,hi,N,462)
    sz=(c-np.r_[np.full(920,np.nan),c[:-920]])/np.where(N>0,N,np.nan);a=dict(e=e,c=c,sv=sv[T.s.values],sd=1.5*N,tm=1,mA=1.5,A=N,mb=460,force=np.zeros(len(B.ms),bool));return {k:dict(a,sg=np.where(v&np.isfinite(sz),1,0).astype(np.int64)) for k,v in(('失',g==-1),('成',g==1))},sz,g
BK=[-np.inf,2,np.inf]
def job(a):
    S,j=a;B=k8.load(S,15,j);o={};Rs,sz,g=rec(B)
    for k,R in Rs.items():
        y,t,bl=k8.go(B,R);p=np.searchsorted(R['e'],t.E.values-1);t['z']=np.digitize(sz[p],BK)-1;t['f']=B.kc[t.E]+B.kc[t.X]
        t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;o[k]=(y,t,bl)
        o[k+'ず']=[]
        for w in range(1,25): u,v,_=k8.go(B,R,shift=w);o[k+'ず'].append((u,len(v),(v.p+B.kc[v.E]+B.kc[v.X]).sum()))
    return a,o
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'mat' in ARG:
        for S in'AB':
            B=k8.load(S,15);Rs,sz,g=rec(B);e=Rs['失']['e'];ok=(B.ms[e]>=B.lo)&(B.ms[e]<B.hi)
            for k,R in Rs.items(): q=ok&(R['sg']!=0);print(S,k,'回数',q.sum(),'上げの大きさN 中央',round(float(np.median(sz[q])),2),'大きさ2組の回数(〜2・2〜)',np.bincount(np.digitize(sz[q],BK)-1,minlength=2))
        sys.exit()
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A=k8.Base('A',d,g);B=k8.Base('A',d.iloc[:400001].copy().reset_index(drop=True),g);x=rec(A)[0];y=rec(B)[0]
        for k in x:
            a,b=x[k],y[k];z=len(b['e'])-2;lim=b['e'][z-1];u,v=k8.go(A,a)[1],k8.go(B,b)[1];u,v=u[u.X<lim],v[v.X<lim];K=['D','E','X','e','x'];print(k,'合図',int((b['sg'][:z]!=0).sum()),'食い違い',int((a['sg'][:z]!=b['sg'][:z]).sum()),'取引',len(u),len(v),int((np.abs(u[K].values-v[K].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
            Y,t,bl=k8.go(A,a);o,h,l,c=A.a;E=set(a['e']);bad=0
            for r in t.itertuples():
                i=r.E;S=a['c'][np.searchsorted(a['e'],i-1)]-1.5*A.N[i-1];hi=-1e18;n=0;pc=False
                while True:
                    if pc: out=(i,o[i]);break
                    if l[i]<=S: out=(i,min(S,o[i]));break
                    hi=max(hi,h[i])
                    if i in E: n+=1;S=max(S,hi-1.5*A.N[i]);pc=n>=460
                    i+=1
                    if i>=len(o): out=(len(o)-1,c[-1]);break
                bad+=out[0]!=r.X or abs(out[1]-r.x)>1e-6
            print('  別計算との食い違い',bad,'/',len(t),'取引の合計と日の合計の差',round(abs(t.p.sum()-Y.sum()),9),'建てた時',pd.Series(pd.to_datetime(A.ms[t.E],unit='ms',utc=True).tz_convert('America/New_York').strftime('%H:%M')).value_counts().head(2).to_dict())
        sys.exit()
    import sunday192 as s9
    from sunday189 import te,gain
    J=range(7) if 'fx' in ARG else [-1];G,D=s9.S,s9.D
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(s,j) for s in'AB' for j in J]))
    import pickle;pickle.dump(R,open(m.M+('brk195fx.pkl' if 'fx' in ARG else 'brk195.pkl'),'wb'));pre={};bz={}
    for k in('失','成'):
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];ys=[s9.fold(a,d) for a,d in zip(y,D)];pre[k]=np.array([(a.p+a.f).mean() for a in t]);bz[k]=np.array([[(a.p+a.f)[a.z==i].mean() for i in range(2)] for a in t])
        print(k,'回数',[len(a) for a in t],'N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',f([g.whole(a) for a,g in zip(y,G)],2),'÷誤差',te(y),'差',gain(y),'| 日曜込み',f([g.whole(a) for a,g in zip(ys,G)],2),te(ys),gain(ys),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0))
        sy=np.array([[g.whole(s9.fold(sum(R[s,j][k+'ず'][q][0] for j in J)/len(J),d)) for q in range(24)] for s,g,d in zip('AB',G,D)]);print('  ずらしの位置(日曜込み)',[round(float((sy[i]<g.whole(ys[i])).mean()*100)) for i,g in enumerate(G)],'中央',f(np.median(sy,1),2),'大きさ別 費用前',[f(a) for a in bz[k]],'回数',[np.bincount(a.z,minlength=2).tolist() for a in t])
        if k=='失': print('  年ごと',{int(a):(len(b),round(float(b.p.sum()),1)) for a,b in pd.concat(t).groupby('yr')})
    print('大きさをそろえた差(失-成、費用前。2組の単純平均)',f((bz['失']-bz['成']).mean(1),4),'組ごと',[f(a) for a in bz['失']-bz['成']])
