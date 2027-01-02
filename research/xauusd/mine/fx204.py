"""204巡目: 188巡目の形を通貨7組・直近の期間へ。決めごとは ../TICK_RESULTS.md。使い方: fx204.py look / fx204.py run"""
import sys,os;ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop',H+'/../../fx',H+'/../fx']
import numpy as np,pandas as pd,recent as r
m=r.patch();import case188 as k8,mtf184 as M,fx
T=r.T;YR=dict(A=range(2020,2024),B=range(2023,2026));G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB'];KS=[k for k in k8.CASES if k not in(4,7)];CUT=dict(A=T('2024-01-01'),B=T('2026-01-01'));PX=dict(A=1870.,B=2900.)
_raw=fx.raw
def pair(j,S):
    c=fx.PAIR[j];t,b,a=_raw(c,YR[S]);k=t*60000<CUT[S];t,b,a=t[k],b[k],a[k];q=(b+a)/2;d=pd.DataFrame(dict(o=q[:,0],h=q[:,1],l=q[:,2],c=q[:,3],ms=t*60000));u,N=M.width(d);d['N']=np.nan_to_num(N);sp=a[:,0]-b[:,0];yr=pd.to_datetime(d.ms,unit='ms').dt.year.values;p=pd.Series(sp).groupby(yr).transform(lambda z:z.quantile(.9)).values;cost=np.maximum(sp,p)/2+.5*fx.PIP[j];d['kc']=np.where(d.N>0,cost/np.where(d.N>0,d.N,1),0.)
    Z=r.all_();zs=Z.ms.values;st=Z.st.values.astype(bool);i=np.minimum(np.searchsorted(zs,d.ms.values),len(st)-1);d['st']=np.where(zs[i]==d.ms.values,st[i],False)
    us=fx.asof(*fx.fred(fx.RATE['USD'],1),d.ms.values);ot=fx.asof(*fx.fred(fx.RATE[fx.CUR[j]],60),d.ms.values);base,quo=(us,ot) if fx.INV[j] else (ot,us);gap=np.r_[np.diff(u.values).astype('timedelta64[D]').astype(int),0];x=np.nan_to_num((quo-base)/100/365*gap)*d.c.values;d['fin']=np.maximum(x,0);d['fs']=np.maximum(-x,0);return d
def job(a):
    j,S=a;d=pair(j,S);g=m.engine.Side(m.engine.W+S+'.npz');rr=np.nanmedian(d.c)/PX[S];B=k8.Base(S,d,g,tk=.1*rr,px=rr);d0=d.copy();d0['kc']=0.;d0['fin']=0.;d0['fs']=0.;B0=k8.Base(S,d0,g,tk=.1*rr,px=rr);o={}
    for k in KS:
        for n in k8.CASES[k]:
            R=k8.sig(B,k,n);y,q,bl=k8.go(B,R);o[k,n]=(y,len(q),float(q.p.mean()) if len(q) else 0.,float(q.p.std()) if len(q) else 0.,bl,k8.go(B0,R)[0],[k8.go(B,R,shift=w)[0] for w in range(1,25)])
    return a,o,float(np.median(B.kc[B.N>0])),int(B.halt.sum())
if __name__=='__main__':
    if ARG==['look']:
        for S in'AB':
            for j in range(7): d=pair(j,S);k=d.N>0;print(S,fx.PAIR[j],len(d),pd.to_datetime(d.ms.iloc[[0,-1]],unit='ms').dt.date.tolist(),'費用/N 片道',round(float(d.kc[k].median()),4),'停止の足',int(d.st.sum()),'0.35%/N',round(float((d.c*.0035/d.N)[k].median()),2),'金利差の欠け',int(d.fin.isna().sum()),flush=True)
        sys.exit()
    from concurrent.futures import ProcessPoolExecutor;import functools
    with ProcessPoolExecutor(3) as E: L=list(E.map(job,[(j,S) for S in'AB' for j in range(7)]))
    R={a:o for a,o,_,_ in L};wh=lambda ys:[round(float(g.whole(y)),2) for y,g in zip(ys,G)]
    def te(ys): v=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);return round(float(v.mean()/(v.std()+1e-12)*len(v)**.5),2)
    def gain(ys):
        o=[]
        for i in(0,1): z=G[1-i];o.append(round(float(G[i].gain(ys[i],(z.c[z.wk].std(),ys[1-i][z.wk].std()+1e-12))),3))
        return o
    for k in KS:
        ns=k8.CASES[k];bk=lambda f:[sum(f(R[j,S][k,n]) for n in ns for j in range(7))/len(ns)/7 for S in'AB'];y=bk(lambda x:x[0]);rot=np.array([wh(bk(lambda x:x[6][w])) for w in range(24)]);w=wh(y);pos=[int((rot[:,i]<w[i]).mean()*100) for i in(0,1)];g=gain(y);t=te(y);ok=min(w)>0 and t>=2 and min(pos)>90 and min(g)>=.2
        print(f'案{k}','回数',[sum(R[j,S][k,n][1] for n in ns for j in range(7)) for S in'AB'],'1回N',[round(float(np.average([R[j,S][k,n][2] for n in ns for j in range(7)],weights=[R[j,S][k,n][1]+1e-9 for n in ns for j in range(7)])),4) for S in'AB'],'費用前',wh(bk(lambda x:x[5])),'費用後',w,'÷誤差',t,'位置',pos,'候補2への差',g,'候補2との相関',[round(float(np.corrcoef(a[q.wk],q.c[q.wk])[0,1]),2) for a,q in zip(y,G)],'← 条件を満たす' if ok else '',flush=True)
        if k==2: print('   案2 組ごと 費用前',{fx.PAIR[j]:wh([R[j,S][2,5][5] for S in'AB']) for j in range(7)})
