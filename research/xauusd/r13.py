"""13巡目: 毎月、その時点までの成績だけで決まりを入れ替える。決めごとは TICK_RESULTS.md。使い方: r13.py"""
import numpy as np,pandas as pd,r7,r9,r10,port9,acct11 as a
from numba import njit
M=r9.M;p=M.p.values;e=M.e.values;hi=M.hi.values;lo=M.lo.values;HM=M.hm.values;stop=M.stop.values;d=r9.d;f=r9.f;op=HM==1830;N=f(r9.N);last=r9.last
@njit
def hold(want,stop):
    """なりたい向き(9=今のまま)から、実際の持ち高。止まる時間は新しく建てない(閉じるのは可)。"""
    o=np.zeros(len(want));c=0.
    for i in range(len(want)):
        w=want[i]
        if w!=9 and w!=c: c=(0. if stop[i] else w) if w!=0 else 0.
        o[i]=c
    return o
def pnl(w):
    """節目ごとの損益(20日の値幅あたり)と、その30分の最悪。持ち高 o[i] は e[i] で建てる。"""
    o=hold(np.where(np.isfinite(N)&(N>0),w,0).astype(float),stop);q=np.append(0,o[:-1]);u=pd.Series(N).ffill().values;u=np.where(u>0,u,np.inf)
    de=np.diff(e,prepend=e[0]);pe=np.append(e[0],e[:-1]);c=200*np.abs(o-q);r=(q*de-c)/u;b=(np.where(q>0,lo-pe,np.where(q<0,pe-hi,0))-c)/u
    return r,np.minimum(b,r),int((o!=q).sum())
def sess(s): return s.reindex(M.day).values
def rules():
    W=lambda b,s,x: np.where(b,1,np.where(s,-1,np.where(x,0,9)))
    P=pd.Series(p);H,L=pd.Series(hi),pd.Series(lo)
    for n in(48,96,240,480,960,1920):
        a_,b_=H.rolling(n).max().shift().values,L.rolling(n).min().shift().values;k=n//2;c,g=H.rolling(k).max().shift().values,L.rolling(k).min().shift().values;w=np.zeros(len(p));cur=0
        for i in range(len(p)):
            if p[i]>a_[i]: cur=1
            elif p[i]<b_[i]: cur=-1
            elif cur==1 and p[i]<g[i] or cur==-1 and p[i]>c[i]: cur=0
            w[i]=cur
        yield '高安抜け',n,w
    for n in(48,96,240,480,960,1920): yield '過去との比較',n,np.sign(P-P.shift(n)).fillna(0).values
    for s,l in((8,48),(24,144),(48,240),(96,480),(240,960)): yield '2本の平均',s,np.sign(P.rolling(s).mean()-P.rolling(l).mean()).fillna(0).values
    for x,y,z in((2000,300,1100),(300,800,1630),(830,1000,1630)):
        t=(HM//100*60+HM%100-x//100*60-x%100)%1440;m=(y//100*60+y%100-x//100*60-x%100)%1440;q=(z//100*60+z%100-x//100*60-x%100)%1440;j=(t>0)&(t<=m);A=pd.DataFrame(dict(day=M.day,h=np.where(j,hi,np.nan),l=np.where(j,lo,np.nan)));h,l=A.groupby('day').h.transform('max').values,A.groupby('day').l.transform('min').values;u=(t>m)&(t<q)
        yield '朝の幅抜け',x,np.where(u,np.where(p>h,1,np.where(p<l,-1,9)),0)
    for n in(5,20,60,120):
        s=f(np.sign(d.c-d.c.shift(n)));yield '流れの向きの時刻持ち',n,np.where((HM>=1830)|(HM<300),(s==1)*1,np.where((HM>=300)&(HM<1630),(s==-1)*-1,0))
    for n in(16,48,240,480):
        m,sd=P.rolling(n).mean(),P.rolling(n).std();z=((P-m)/sd).values
        for k in(1.5,2.5):
            w=np.zeros(len(p));cur=0
            for i in range(len(p)):
                if z[i]<-k: cur=1
                elif z[i]>k: cur=-1
                elif cur*z[i]>0: cur=0
                w[i]=cur
            yield '行き過ぎの戻り',(n,k),w
    wk=M.groupby('wk').agg(h=('hi','max'),l=('lo','min')).shift()
    for nm,h,l,un in(('前日',f(d.h),f(d.l),M.day),('前週',wk.h.reindex(M.wk).values,wk.l.reindex(M.wk).values,M.wk)):
        ou=pd.Series(hi>h).groupby(un.values).cummax().values;od=pd.Series(lo<l).groupby(un.values).cummax().values;mid=(h+l)/2;w=np.zeros(len(p));cur=0;U=un.values
        for i in range(1,len(p)):
            if U[i]!=U[i-1]: cur=0
            if ou[i] and p[i-1]>=h[i] and p[i]<h[i]: cur=-1
            elif od[i] and p[i-1]<=l[i] and p[i]>l[i]: cur=1
            elif cur==1 and (p[i]>=mid[i] or p[i]<l[i]) or cur==-1 and (p[i]<=mid[i] or p[i]>h[i]): cur=0
            w[i]=cur
        yield '偽抜けの戻り',nm,w
    r=P.diff().where(~M.gap);sg=r.rolling(480,min_periods=400).std()
    for k in(2.5,4):
        for h_ in(4,16):
            z=(r/sg).values;w=np.zeros(len(p));cur=0;left=0
            for i in range(len(p)):
                left-=1
                if left<=0: cur=0
                if abs(z[i])>=k: cur=-np.sign(z[i]);left=h_
                w[i]=cur
            yield '急変の戻り',(k,h_),w
    ch=lambda s,n:s-s.shift(n);E={'実質金利':(r10.fred('DFII10'),-1,3),'2年金利':(r10.fred('DGS2'),-1,3),'期待インフレ':(r10.fred('T10YIE'),1,3),'合成DXY':(r10.dxy(),-1,2),'GLD保有':(r10.gld(),1,3)}
    for k,(s,sg_,lag) in E.items():
        for n in(5,20,60):
            v=np.sign(sess(r10.asof(ch(s,n),lag))*sg_);yield k,n,np.where(op,np.where(np.isfinite(v),v,0),9)
if __name__=='__main__':
    K=[];R=[];W=[];C=[]
    import sys,itertools
    src=rules() if len(sys.argv)<2 else (lambda m:itertools.chain(rules(),m.rules()) if sys.argv[-1]=='all' else m.rules())(__import__(sys.argv[1]))
    for k,n,w in src:
        r,b,c=pnl(np.nan_to_num(np.asarray(w,float)));K.append((k,str(n)));R.append(r);W.append(b);C.append(c)
    R,W=np.column_stack(R),np.column_stack(W);X=pd.DataFrame(R,index=a.ix).groupby(level=0).sum()[:'2026-11-30'];fam=np.array([k for k,_ in K]);F=list(dict.fromkeys(fam));sh=port9.sh;wd=lambda x:x[x.index.weekday<5];X5=wd(X)
    print('考え方',len(F),'数値違いを含む数',len(K));T=pd.DataFrame({s:X5[p_:q].apply(sh) for s,(p_,q) in port9.SEG.items()}).round(2);T.insert(0,'月の回数',np.round(np.array(C)/47/2,1));T.index=[f'{k} {n}' for k,n in K];print(T.to_string())
    ms=pd.date_range('2024-01-01','2026-11-01',freq='MS');fi=np.array([F.index(k) for k in fam])
    def weights(Y,mode):
        """Y: 直前12か月の日ごとの損益。戻り: 決まりごとの重み(直前12か月の組の揺れが年10%)。"""
        s=Y.std(0)+1e-12;q=Y.mean(0)/s*252**.5;w=(np.maximum(q,0) if mode else np.ones(len(q)))/s
        for j in range(len(F)):
            m=fi==j;y=Y[:,m]@w[m];v=y.std();w[m]=w[m]/v if v>1e-12 else 0
        v=(Y@w).std()*252**.5;return w*10/v if v>1e-12 else w*0
    XV=X5.values;xi=X5.index;lo_=[np.searchsorted(xi,m-pd.DateOffset(months=12)) for m in ms];md=[np.searchsorted(xi,m) for m in ms]+[len(xi)]
    def run(mode,past=None):
        G=XV if past is None else past;return [weights(G[lo_[j]:md[j]],mode) for j in range(len(ms))]
    def series(w): return np.concatenate([XV[md[j]:md[j+1]]@w[j] for j in range(len(ms))])
    A=series(run(1));B=series(run(0));ti=xi[md[0]:];sg=lambda y:{s:round(sh(pd.Series(y,ti)[p_:q]),2) for s,(p_,q) in port9.SEG.items()}
    print('入れ替え',sg(A));print('全部同じ',sg(B));rng=np.random.default_rng(1);o=[];sdv=[XV[lo_[j]:md[j]].std(0)+1e-12 for j in range(len(ms))]
    for _ in range(1000):
        w=[]
        for j in range(len(ms)):
            Y=XV[lo_[j]:md[j]];q=np.maximum(Y.mean(0)/sdv[j],0)[rng.permutation(len(K))];v=q/sdv[j]
            for h in range(len(F)):
                m=fi==h;y=(Y[:,m]@v[m]).std();v[m]=v[m]/y if y>1e-12 else 0
            y=(Y@v).std()*252**.5;w.append(v*10/y if y>1e-12 else v*0)
        o.append(sh(pd.Series(series(w))))
    print('同じ月の中で過去の成績を決まりの間で入れ替えた1000通り 中央',round(np.median(o),2),'95%点',round(np.quantile(o,.95),2),'本物の順位',(np.array(o)<sh(pd.Series(A))).mean())
    w=run(1);U=np.zeros(R.shape);mi=np.searchsorted(ms,a.ix,side='right')-1
    for j in range(len(ms)): U[mi==j]=w[j]
    # 月初の入れ替えで建て直す費用: 重みの差×片道2pips を月初の節目に入れる(持ち高がある決まりだけでなく全部に掛ける厳しい側)
    u=pd.Series(N).ffill().values;cost=np.zeros(len(p));bw=0
    for j in range(len(ms)): i=np.where(mi==j)[0][0];cost[i]=200*np.abs(w[j]-bw).sum()/u[i];bw=w[j]
    rr,ww=(R*U).sum(1)-cost,(W*U).sum(1)-cost;g=pd.Series(rr).groupby(a.ix);low=(g.cumsum()-rr+ww).groupby(a.ix).min();D=pd.DataFrame(dict(r=g.sum(),l=np.minimum(low,0)))['2024-01-01':'2026-11-30'];D=D[(D.index.weekday<5)|(D.r!=0)]
    print('建て直しの費用込み',sg(D.r[D.index.weekday<5].reindex(ti).values))
    r_=[]
    for t in(8,10,12,15,20):
        for m in(0,1):
            E=D*(t/10);s=np.searchsorted(E.index,ms);h=[a.race(E.r.values,E.l.values,np.arange(i,len(E)),m,1) for i in s];c=np.array([x[0] for x in h]);i=n=b=0
            while i<len(E): x=a.race(E.r.values,E.l.values,np.arange(i,len(E)),m,1);n+=x[0]==1;b+=x[0]==-1;i+=x[1]
            r_.append(dict(揺れ=t,ロット='余裕' if m else '一定',開始=len(h),到達=(c==1).sum(),失格=(c==-1).sum(),最悪日=round(min(x[2] for x in h),1),年回数=round(n/2.92,2),やり直し失格=b,**a.boot(E,m,1,2000)))
    print(pd.DataFrame(r_).to_string());print('終了')
