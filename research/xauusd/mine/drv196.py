"""196〜198巡目。決めごとは ../TICK_RESULTS.md。使い方: drv196.py 196|197|198 mat|look|gold|fx、197 は paper も"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../../fx',H,H+'/..',H+'/../loop']
import numpy as np,pandas as pd,case188 as k8
from numba import njit
m=k8.m;nan=np.nan
def nyday(ms): return (pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7)).normalize()
def base(B):
    T,sv=B.tf(15);e=T.e.values;N=B.N[e];return T,e,N,dict(e=e,c=T.c.values.astype(float),sv=sv[T.s.values],sd=1.5*N,tm=1,mA=1.5,A=N,force=np.zeros(len(B.ms),bool))
def rec196(B):
    """発表から取引時間で1日(15分足92本)後の終値が、発表の時の終値より上なら買う"""
    T,e,N,a=base(B);c=a['c'];h=B.d.st.values.astype(bool);s=np.flatnonzero(h&~np.r_[False,h[:-1]]);f=np.flatnonzero(h&~np.r_[h[1:],False]);k=(B.ms[f]-B.ms[s])>=60*60000;s=s[k];f=f[k];up=np.zeros(len(e),np.int64);dn=up.copy();z=np.full(len(e),nan)
    rel=B.ms[f]+5*60000-30*60000;te=B.ms[e]+5*60000;i=np.searchsorted(te,rel,side='right')-1;j=i+92;ok=(i>=0)&(j<len(e));i,j=i[ok],j[ok]
    z[j]=(c[j]-c[i])/N[j];up[j[z[j]>0]]=1;dn[j[z[j]<0]]=1;a['mb']=460;return {'上':dict(a,sg=up),'下でも買い':dict(a,sg=dn)},z
def rec198(B):
    """荒さ(1日の動きの二乗の指数平均、0.94)が1日で1割以上増えた翌日の始まりに、50日の流れと逆へ"""
    T,e,N,a=base(B);d=nyday(B.ms);q=pd.Series(B.a[3],index=d);g=q.groupby(level=0);s=g.last();s=s[(g.size()>=60)&(s.index.dayofweek<5)];r=s.diff();v=r.pow(2).ewm(alpha=.06,adjust=False,min_periods=60).mean().pow(.5);up=v/v.shift()-1
    n=pd.Series(B.N,index=d).groupby(level=0).last().reindex(s.index);tr=(s-s.shift(50))/n;K=pd.DataFrame(dict(up=up,tr=tr,r=r/n)).shift();K['up']=K.up.where(K.up>=.1)
    t=nyday(B.ms[e]);M=K.reindex(t);g=(B.nm[e]+5==18*60+15)&M.up.notna().values&M.tr.notna().values;w=np.where(g,-np.sign(M.tr.values),0);w=np.nan_to_num(w).astype(np.int64);x=np.abs(M.tr.values)>=3;a['mb']=276
    return {'強い流れ':dict(a,sg=np.where(x,w,0)),'弱い流れ':dict(a,sg=np.where(x,0,w))},np.where(g,np.abs(M.tr.values),nan)
REC={'196':rec196,'198':rec198}
def job(a):
    k,S,j=a;B=k8.load(S,15,j);Rs,z=REC[k](B);o={}
    for n,R in Rs.items():
        def one(**v): y,t,_=k8.go(B,R,**v);t['f']=B.kc[t.E]+B.kc[t.X];t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;return y,t
        o[n]=one();o[n+'買']=one(side=(1,));o[n+'売']=one(side=(-1,));o[n+'ず']=[(lambda q:(q[0],len(q[1]),(q[1].p+q[1].f).sum()))(one(shift=w)) for w in range(1,25)]
    return a,o
@njit(cache=True)
def net(w,o,N,kc,fin,fs,di,n):
    """w[i]: i 本目の終わりに決めた持ち高(N で割った量)。次の足の始値で約定"""
    y=np.zeros(n);p=0.
    for i in range(1,len(o)):
        if p!=0: y[di[i]]+=p*(o[i]-o[i-1])-(fin[i-1] if p>0 else fs[i-1])*abs(p)
        if w[i-1]!=p: y[di[i]]-=kc[i]*N[i]*abs(w[i-1]-p);p=w[i-1]
    return y
def paper(B,sd=1):
    """r100.py と同じ決まり(論文の形)。sd=-1 は値段の符号を逆にして同じ決まり=ドルの側を買う"""
    import r100
    d=nyday(B.ms);c=B.a[3];q=pd.Series(c,index=d);g=q.groupby(level=0);s=g.last();s=s[(g.size()>=60)&(s.index.dayofweek<5)];y=sd*np.log(s);w=0.;n=0
    for L in(5,10,20):
        u=y.ewm(span=L,adjust=False).mean().diff();z=((u-u.rolling(250).mean())/u.rolling(250).std()).clip(-3,3);p=.6*(z+3)/6+.4*(y>y.shift(50)).where(y.shift(50).notna());a=pd.DataFrame({'sh':((p-.5)/.5).where((p>=.52)&(u>0),0.).clip(0,1),'ok':(1-p<=.5)}).where(p.notna(),0.).shift().reindex(d)
        nd=np.r_[False,d[1:]!=d[:-1]]&(d.dayofweek.values<5)&a.sh.notna().values;v,k,_=r100.walk(sd*c,np.nan_to_num(B.N),nd,np.nan_to_num(a.sh.values.astype(float)),np.nan_to_num(a.ok.values.astype(float))>0);w=w+v/3;n+=k
    w=np.where((B.ms>=B.lo)&(B.ms<B.hi),w,0.)*sd;return w,n/3
def pj(a):
    S,j,sd=a;B=k8.load(S,15,j);w,n=paper(B,sd);f=lambda kc,x=w:net(x,B.a[0],np.nan_to_num(B.N),kc,B.fin,B.fs,B.di,len(B.ud));o=[f(B.kc),f(B.kc*0)]
    i=np.flatnonzero((B.ms>=B.lo)&(B.ms<B.hi))[0];o+=[[f(B.kc,np.r_[np.zeros(x*1380),w[:-x*1380]]) for x in range(1,25)]];return a,o+[n]
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v];k=ARG[0]
    if 'mat' in ARG:
        for S in'AB':
            for j in(-1,0):
                B=k8.load(S,15,j);Rs,z=REC[k](B);e=next(iter(Rs.values()))['e'];ok=(B.ms[e]>=B.lo)&(B.ms[e]<B.hi)
                for n,R in Rs.items(): q=ok&(R['sg']!=0);print(S,'金' if j<0 else 'ユーロ',n,'合図',q.sum(),'買い・売り',(R['sg'][q]>0).sum(),(R['sg'][q]<0).sum(),'材料の真ん中',round(float(np.median(z[q])),2),'年ごと',pd.Series(pd.to_datetime(B.ms[e[q]],unit='ms').year).value_counts().sort_index().to_dict() if j<0 else '')
        sys.exit()
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A=k8.Base('A',d,g);B=k8.Base('A',d.iloc[:700001].copy().reset_index(drop=True),g)
        if k=='197': a,b=paper(A)[0],paper(B)[0];print('持ち高の食い違い',int((np.abs(a[:len(b)-400]-b[:len(b)-400])>1e-12).sum()),'/',len(b)-400);sys.exit()
        x,y=REC[k](A)[0],REC[k](B)[0]
        for n in x:
            a,b=x[n],y[n];z=len(b['e'])-2;lim=b['e'][z-1];u,v=k8.go(A,a)[1],k8.go(B,b)[1];u,v=u[u.X<lim],v[v.X<lim];K=['D','E','X','e','x'];Y,t,bl=k8.go(A,a);o,h,l,c=A.a;E=set(a['e']);bad=0
            for r in t.itertuples():
                i=r.E;s=r.D;S=s*a['c'][np.searchsorted(a['e'],i-1)]-1.5*A.N[i-1];hi=-1e18;q=0;pc=False;H_=h if s>0 else -l;L_=l if s>0 else -h
                while True:
                    if pc: out=(i,o[i]);break
                    if L_[i]<=S: out=(i,s*min(S,s*o[i]));break
                    hi=max(hi,H_[i])
                    if i in E: q+=1;S=max(S,hi-1.5*A.N[i]);pc=q>=a['mb']
                    i+=1
                    if i>=len(o): out=(len(o)-1,c[-1]);break
                bad+=out[0]!=r.X or abs(out[1]-r.x)>1e-6
            print(n,'合図',int((b['sg'][:z]!=0).sum()),'食い違い',int((a['sg'][:z]!=b['sg'][:z]).sum()),'取引',len(u),len(v),int((np.abs(u[K].values-v[K].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1,'別計算',bad,'/',len(t),'合計の差',round(abs(t.p.sum()-Y.sum()),9),'停止',bl,pd.Series(pd.to_datetime(A.ms[t.E],unit='ms',utc=True).tz_convert('America/New_York').strftime('%H:%M')).value_counts().head(3).to_dict())
        sys.exit()
    import sunday192 as s9
    from sunday189 import te,gain
    G,D=s9.S,s9.D;J=range(7) if 'fx' in ARG else [-1];wh=lambda v:f([g.whole(a) for a,g in zip(v,G)],2);fo=lambda v:[s9.fold(a,d) for a,d in zip(v,D)];cr=lambda v:f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(v,G)],2)
    if k=='197':
        with ProcessPoolExecutor(3) as Q: R=dict(Q.map(pj,[(s,j,x) for s in'AB' for j in J for x in((1,-1) if 'fx' in ARG else (1,))]))
        for nm,X in((('通貨を買う',(1,)),('ドルを買う',(-1,)),('両方',(1,-1))) if 'fx' in ARG else (('金',(1,)),)):
            mk=lambda q:[sum(q(R[s,j,x]) for j in J for x in X)/len(J)/len(X) for s in'AB'];y=mk(lambda r:r[0]);z=mk(lambda r:r[1]);ys=fo(y);sy=np.array([[G[i].whole(s9.fold(v,D[i])) for v in [sum(R[s,j,x][2][w] for j in J for x in X) for w in range(24)]] for i,s in enumerate('AB')])
            print(nm,'1組あたりの回数',f([np.mean([R[s,j,x][3] for j in J for x in X]) for s in'AB'],0),'年率',wh(y),'費用前',wh(z),'÷誤差',te(y),'差',gain(y),'| 日曜込み',wh(ys),te(ys),gain(ys),'相関',cr(y),'位置',[round(float((sy[i]<G[i].whole(ys[i])).mean()*100)) for i in(0,1)],'中央',f(np.median(sy,1),2))
            if 'fx' in ARG and len(X)==2: print('  組ごとの年率',[wh([sum(R[s,j,x][0] for x in X) for s in'AB']) for j in J])
        sys.exit()
    with ProcessPoolExecutor(3) as Q: R={a[1:]:o for a,o in Q.map(job,[(k,s,j) for s in'AB' for j in J])}
    N=[n for n in R['A',J[0]] if n[-1] not in'買売ず' or n=='下でも買い'];pre={}
    for n in N:
        for x in((n,n+'買',n+'売') if k=='198' else (n,)):
            t=[pd.concat([R[s,j][x][1] for j in J]) for s in'AB'];y=[sum(R[s,j][x][0] for j in J)/len(J) for s in'AB'];ys=fo(y);pre[x]=np.array([(a.p+a.f).mean() for a in t])
            print(x,'回数',[len(a) for a in t],'N後',f([a.p.mean() for a in t],4),'前',f(pre[x],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',wh(y),'÷誤差',te(y),'差',gain(y),'| 日曜込み',wh(ys),te(ys),gain(ys),'相関',cr(y),'保有h',f([a.h.median() for a in t],0))
            if x==n: sy=np.array([[G[i].whole(s9.fold(sum(R[s,j][n+'ず'][w][0] for j in J)/len(J),D[i])) for w in range(24)] for i,s in enumerate('AB')]);print('  位置(日曜込み)',[round(float((sy[i]<G[i].whole(ys[i])).mean()*100)) for i in(0,1)],'中央',f(np.median(sy,1),2),'年ごと' if n==N[0] else '',{int(a):(len(b),round(float(b.p.sum()),1)) for a,b in pd.concat(t).groupby('yr')} if n==N[0] else '')
    print('差(',N[0],'-',N[1],'、費用前)',f(pre[N[0]]-pre[N[1]],4))
