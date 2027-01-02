"""193巡目: 銀行の準備が減った週の公表後に売る。決めごとは ../TICK_RESULTS.md。使い方: cash193.py mat / look / (なし) / fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,case188 as k8
from pandas.tseries.holiday import USFederalHolidayCalendar as UC
m=k8.m;F=os.environ['XAU_WORK']+'/fred193/WRESBAL.csv'
def mat(cut=None):
    s=pd.read_csv(F,index_col=0,parse_dates=True).iloc[:,0].astype(float)
    if cut is not None: s=s[:cut]
    d=s.diff();z=d/d.rolling(52,min_periods=52).std().shift();r=pd.DataFrame(dict(v=s,d=d,z=z));r.index=r.index+pd.Timedelta(days=1)   # 木曜(公表日)を索引にする
    return r[~r.index.isin(UC().holidays('2002-01-01','2027-12-31'))].dropna()
def rec(B,low,cut=None):
    M=mat(cut);T,sv=B.tf(15);e=T.e.values;nm,nw=B.nm[e]+5,B.nw[e];t=pd.to_datetime(B.ms[e],unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    z=M.z.reindex(t).values;g=(nw==3)&(nm==18*60+15)&((z<-.5) if low else (z>.5));N=B.N[e]
    return dict(e=e,c=T.c.values.astype(float),sv=sv[T.s.values],sg=np.where(g,-1,0).astype(np.int64),sd=1.5*N,tm=1,mA=1.5,A=N,mb=460,force=(B.nw==3)&(B.nm>=16*60+45)&(B.nm<17*60)),z
def job(a):
    S,j=a;B=k8.load(S,15,j);o={}
    for k,l in(('減',True),('増',False)):
        R,z=rec(B,l);y,t,bl=k8.go(B,R);t['f']=B.kc[t.E]+B.kc[t.X];t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;t['j']=j;o[k]=(y,t,bl,int((R['sg']!=0).sum()))
        o[k+'ず']=[(lambda q:(q[0],len(q[1]),(q[1].p+B.kc[q[1].E]+B.kc[q[1].X]).sum()))(k8.go(B,R,shift=w)) for w in range(1,25)]
    return a,o
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'mat' in ARG:
        for S in'AB':
            B=k8.load(S,15);R,z=rec(B,True);R2,_=rec(B,False);e=R['e'];ok=(B.ms[e]>=B.lo)&(B.ms[e]<B.hi);a,b=ok&(R['sg']!=0),ok&(R2['sg']!=0);u=mat();yr=pd.to_datetime(B.ms[e],unit='ms').year
            t=lambda q:pd.to_datetime(B.ms[e[q]],unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
            print(S,'回数 減・増',a.sum(),b.sum(),'zの真ん中',f([np.median(z[a]),np.median(z[b])],2),'変化の真ん中(百万ドル)',f([u.d.reindex(t(a)).median(),u.d.reindex(t(b)).median()],0),'直前5日の金の動きN 減・増',[round(float(np.median(((R['c']-np.roll(R['c'],460))/B.N[e])[q])),2) for q in(a,b)],'年ごと',pd.Series(yr[a]).value_counts().sort_index().to_dict())
        sys.exit()
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A=k8.Base('A',d,g);B=k8.Base('A',d.iloc[:400001].copy().reset_index(drop=True),g);cut=pd.to_datetime(B.ms[-1],unit='ms')-pd.Timedelta(days=2);a,b=rec(A,True)[0],rec(B,True,cut)[0];z=len(b['e'])-2;lim=b['e'][z-1]
        u,v=k8.go(A,a)[1],k8.go(B,b)[1];u,v=u[u.X<lim],v[v.X<lim];k=['D','E','X','e','x'];print('合図',int((b['sg'][:z]!=0).sum()),'食い違い',int((a['sg'][:z]!=b['sg'][:z]).sum()),'取引',len(u),len(v),int((np.abs(u[k].values-v[k].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
        y,t,bl=k8.go(A,a);o,h,l,c=A.a;t0=pd.to_datetime(A.ms[t.E],unit='ms',utc=True).tz_convert('America/New_York');print('建てた時',pd.Series(t0.strftime('%a %H:%M')).value_counts().head(3).to_dict(),'閉じた時',pd.Series(pd.to_datetime(A.ms[t.X],unit='ms',utc=True).tz_convert('America/New_York').strftime('%a %H:%M')).value_counts().head(3).to_dict(),'取引',len(t),'停止で見送り',bl,'取引の合計=日の合計',round(t.p.sum(),6),round(y.sum(),6))
        E=set(a['e']);bad=0
        for r in t.itertuples():
            i=r.E;q=a['c'][np.searchsorted(a['e'],i-1)];S=q+1.5*A.N[i-1];lo=1e18;n=0;pc=False
            while True:
                if pc or (i>r.E and a['force'][i]): out=(i,o[i]);break
                if h[i]>=S: out=(i,S if o[i]<S else o[i]);break
                lo=min(lo,l[i],o[r.E] if i==r.E else 1e18)
                if i in E: n+=1;S=min(S,lo+1.5*A.N[i]);pc=n>=460
                i+=1
                if i>=len(o): out=(len(o)-1,c[-1]);break
            bad+=out[0]!=r.X or abs(out[1]-r.x)>1e-6
        print('別計算との食い違い',bad,'/',len(t),'終わり方',t.w.value_counts().to_dict());sys.exit()
    import sunday192 as s9
    J=range(7) if 'fx' in ARG else [-1];G=s9.S;D=s9.D
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(s,j) for s in'AB' for j in J]))
    import pickle;pickle.dump(R,open(m.M+('cash193fx.pkl' if 'fx' in ARG else 'cash193.pkl'),'wb'))
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2)
    gain=lambda ys:[round(G[k].gain(ys[k],(G[1-k].c[G[1-k].wk].std(),ys[1-k][G[1-k].wk].std()+1e-12)),3) for k in(0,1)]
    pre={}
    for k in('減','増'):
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];ys=[s9.fold(a,d) for a,d in zip(y,D)];pre[k]=np.array([(a.p+a.f).mean() for a in t])
        print(k,'回数',[len(a) for a in t],'N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',f([g.whole(a) for a,g in zip(y,G)],2),'÷誤差',te(y),'候補2への差',gain(y),'| 日曜込み 年率',f([g.whole(a) for a,g in zip(ys,G)],2),'÷誤差',te(ys),'差',gain(ys),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0))
        sy=np.array([[g.whole(s9.fold(sum(R[s,j][k+'ず'][q][0] for j in J)/len(J),d)) for q in range(24)] for s,g,d in zip('AB',G,D)]);print('  ずらした24通りの中の位置(日曜込み)',[round(float((sy[i]<g.whole(ys[i])).mean()*100)) for i,g in enumerate(G)],'中央',f(np.median(sy,1),2))
        if k=='減': print('  年ごと',{int(a):(len(b),round(float(b.p.sum()),1)) for a,b in pd.concat(t).groupby('yr')})
    av=lambda s,q,k:sum(R[s,j][k+'ず'][q][2] for j in J)/max(1,sum(R[s,j][k+'ず'][q][1] for j in J));b=np.array([[av(s,q,'減')-av(s,q,'増') for q in range(24)] for s in'AB']);d=pre['減']-pre['増'];print('差(減-増、費用前)',f(d,4),'位置',[round(float((b[i]<d[i]).mean()*100)) for i in(0,1)])
