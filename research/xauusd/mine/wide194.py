"""194巡目: 3つの時間帯すべてで買われた上げに付く買い。決めごとは ../TICK_RESULTS.md。使い方: wide194.py mat / look / (なし) / fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,case188 as k8
m=k8.m;CUT=None
def mat(B,n=10):
    """取引日ごとに、時間帯別の動き(アジア 前日17:00〜3:00、欧州 3:00〜8:20、米国 8:20〜17:00)を n 日足す。3:00 の時点で終わっている分だけ"""
    c=B.a[3];r=np.r_[0,np.diff(c)];nm=B.nm;ny=pd.to_datetime(B.ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None);day=(ny+pd.Timedelta(hours=7)).normalize();z=np.where((nm>=1020)|(nm<180),0,np.where(nm<500,1,2))
    P=pd.DataFrame(dict(d=day,z=z,r=r)).pivot_table(index='d',columns='z',values='r',aggfunc='sum').reindex(columns=[0,1,2]);P=P[P.index.dayofweek<5];ok=P.notna().all(axis=1);P=P.fillna(0)   # 土日の日付に落ちる分はない。欠けた時間帯は動きなし
    return pd.DataFrame({0:P[0].rolling(n).sum(),1:P[1].shift().rolling(n).sum(),2:P[2].shift().rolling(n).sum()})
def rec(B):
    T,sv=B.tf(15);e=T.e.values;nm,nw=B.nm[e]+5,B.nw[e];t=pd.to_datetime(B.ms[e],unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None).normalize();M=mat(B).reindex(t).values;N=B.N[e];g=(nm==195)&(nw<5)&np.isfinite(M).all(1)&(N>0);s=M.sum(1);w=(M>0).all(1)
    sz=s/np.where(N>0,N,np.nan);a=dict(e=e,c=T.c.values.astype(float),sv=sv[T.s.values],sd=1.5*N,tm=1,mA=1.5,A=N,mb=460,force=np.zeros(len(B.ms),bool));return {k:dict(a,sg=np.where(v,1,0).astype(np.int64)) for k,v in(('広',g&w),('狭',g&~w&(s>0)))},sz,g
BK=[0,2,np.inf]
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
            B=k8.load(S,15);Rs,sz,g=rec(B);e=Rs['広']['e'];ok=(B.ms[e]>=B.lo)&(B.ms[e]<B.hi)
            for k,R in Rs.items(): q=ok&(R['sg']!=0);print(S,k,'日数',q.sum(),'上げの大きさN 中央',round(float(np.median(sz[q])),2),'大きさ2組の日数(0〜2・2〜)',np.bincount(np.digitize(sz[q],BK)-1,minlength=2))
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
    import pickle;pickle.dump(R,open(m.M+('wide194fx.pkl' if 'fx' in ARG else 'wide194.pkl'),'wb'));pre={};bz={}
    for k in('広','狭'):
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];ys=[s9.fold(a,d) for a,d in zip(y,D)];pre[k]=np.array([(a.p+a.f).mean() for a in t]);bz[k]=np.array([[(a.p+a.f)[a.z==i].mean() for i in range(2)] for a in t])
        print(k,'回数',[len(a) for a in t],'N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',f([g.whole(a) for a,g in zip(y,G)],2),'÷誤差',te(y),'差',gain(y),'| 日曜込み',f([g.whole(a) for a,g in zip(ys,G)],2),te(ys),gain(ys),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0))
        sy=np.array([[g.whole(s9.fold(sum(R[s,j][k+'ず'][q][0] for j in J)/len(J),d)) for q in range(24)] for s,g,d in zip('AB',G,D)]);print('  ずらしの位置(日曜込み)',[round(float((sy[i]<g.whole(ys[i])).mean()*100)) for i,g in enumerate(G)],'中央',f(np.median(sy,1),2),'大きさ別 費用前',[f(a) for a in bz[k]],'回数',[np.bincount(a.z,minlength=2).tolist() for a in t])
        if k=='広': print('  年ごと',{int(a):(len(b),round(float(b.p.sum()),1)) for a,b in pd.concat(t).groupby('yr')})
    print('大きさをそろえた差(広-狭、費用前。2組の単純平均)',f((bz['広']-bz['狭']).mean(1),4),'組ごと',[f(a) for a in bz['広']-bz['狭']])
