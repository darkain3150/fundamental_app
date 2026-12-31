"""T033 logics13.py。XAU_TF=15。条件が成り立つ足の次の足の間だけ指値を置き、足ごとに見直す。約定はBidが指値に届いた時(費用は往復0.4$で同じ)。
約定した1分は損切りだけ判定(利確は次の1分から)。同じ1分に両方なら損切り。負けた壁(±0.25a)には、離れるまで出し直さない。--count 損益を見ない / --cut 先読み検査"""
from box12 import *
from logics13 import L13
@njit(cache=True)
def walls(c,h,l,a,ev_b,ev_p,ev_t,ph,pl,wh,wl,sh):
    n=len(c);O=np.full((12,n),np.nan);H=np.full(30,np.nan);D=np.full(12,np.nan);hi=di=e=0;B=np.empty(50);W=np.empty(50)
    for i in range(n):
        while e<len(ev_b) and ev_b[e]<=i:
            if ev_t[e]==1: H[hi%30]=ev_p[e];hi+=1
            else: D[di%12]=ev_p[e];di+=1
            e+=1
        if not a[i]>0: continue
        m=0
        for x in H:
            if x==x: B[m]=x;W[m]=1;m+=1
        for x in D:
            if x==x: B[m]=x;W[m]=2;m+=1
        r=np.floor((c[i]-sh*a[i])/50)*50
        for x,w in((ph[i],1),(pl[i],1),(wh[i],2),(wl[i],2),(r,1),(r+50,1)):
            if x==x: B[m]=x;W[m]=w;m+=1
        for s in (1,-1):
            o=0 if s>0 else 6;f=1e18;fq=0.;g=1e18
            for j in range(m):
                q=0.
                for k in range(m):
                    if abs(B[k]-B[j])<=.25*a[i]: q+=W[k]
                if q<2: continue
                d=s*(B[j]+sh*a[i]-c[i])
                if d>=0 and d<f: f=d;fq=q
            if f>1e17: continue
            for j in range(m):
                q=0.
                for k in range(m):
                    if abs(B[k]-B[j])<=.25*a[i]: q+=W[k]
                d=s*(B[j]+sh*a[i]-c[i])
                if q>=2 and d>f+.8*a[i] and d<g: g=d
            z=c[i]+s*f;T=0;A=-1;K=0;out=True;br=False
            for j in range(max(0,i-191),i+1):
                hit=l[j]<=z+.15*a[i] and h[j]>=z-.15*a[i]
                if hit:
                    if out: T+=1
                    out=False;A=j
                elif abs(c[j]-z)>.6*a[i]: out=True
                if s*(c[j]-z)>.3*a[i]: br=True
                elif br and s*(c[j]-z)<-.1*a[i]: K+=1;br=False
            O[o,i]=z;O[o+1,i]=c[i]+s*g if g<1e17 else np.nan;O[o+2,i]=T;O[o+3,i]=i-A if A>=0 else 999;O[o+4,i]=K;O[o+5,i]=fq
    return O
@njit(cache=True)
def lim(o,h,l,c,no,i0,en,L,sl,t1,t2,s2,X,a,sd,dm,nd,thru):
    """T=(足,入,出,全体の値幅$,損切り幅,終わり方 1損切り 2利確 3条件 4データの終わり,半分利確したか)"""
    T=[];D=np.zeros(nd);last=-1;ban=np.nan;N=len(o)
    for b in range(len(i0)-2):
        if ban==ban and abs(c[i0[b+1]-1]-ban)>1.5*a[b]: ban=np.nan
        if not en[b] or i0[b+1]<=last or (ban==ban and abs(L[b]-ban)<.25*a[b]): continue
        p=L[b];s=sl[b];k=-1
        for j in range(i0[b+1],i0[b+2]):
            if no[j]: continue
            lo=l[j] if sd>0 else -h[j]
            if lo<=sd*p-thru: k=j;break
        if k<0: continue
        if sd*o[k]<sd*p: p=o[k]
        d=sd*(p-s)
        if d<=0: continue
        R=sd*(L[b]-s)+.4;mk=p+sd*.4;q=1.;k0=k;tot=0.;w=0;bar=b+1;st=s;two=t2[b]==t2[b];half=0
        while True:
            lo=l[k] if sd>0 else -h[k];hi=h[k] if sd>0 else -l[k];x=np.nan
            if lo<=sd*st: x=st if k==k0 else sd*min(sd*o[k],sd*st);w=1
            elif k>k0 and hi>=sd*t1[b] and half==0:
                if two:
                    half=1;z=t1[b];tot+=.5*sd*(z-p)
                    if dm[k]>=0: D[dm[k]]+=.5*sd*(z-mk)/R
                    q=.5;st=s2[b]
                    if sd*st>sd*c[k]: x=c[k];w=1
                else: x=t1[b];w=2
            elif half==1 and hi>=sd*t2[b]: x=t2[b];w=2
            if x!=x and k+1<N and bar+1<len(i0) and k+1==i0[bar+1]:
                if X[bar]: x=c[k];w=3
                bar+=1
            if x!=x and k+1>=N: x=c[k];w=4
            if x==x: break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=q*sd*(c[k]-mk)/R
                mk=c[k]
            k+=1
        tot+=q*sd*(x-p)
        if dm[k]>=0: D[dm[k]]+=q*sd*(x-mk)/R
        last=k
        if tot<=.4: ban=L[b]
        T.append((float(b),float(k0),float(k),tot,R-.4,float(w),float(half)))
    return T,D
def prepw(M,sh=0.):
    G=prep(M);b,p,t=piv(M);F=lambda k:np.asarray(G[k],float);O=walls(F('c'),F('h'),F('l'),F('a'),b,p,t,F('ph'),F('pl'),F('pwh'),F('pwl'),sh)
    G.update(zip(('WU','WU2','UT','UA','UB','UQ','WL','WL2','LT','LA','LB','LQ'),O));return G
def run(M,G,x,thru=0.,free=False):
    E=lambda e:np.asarray(np.broadcast_to(ev(e,G),M.n),float).copy() if e else np.full(M.n,np.nan);sd=1 if x[0]=='B' else -1;L,s,t1,t2,s2=[E(x[i]) for i in(5,6,7,8,9)];c=E('c');d=sd*(L-s)
    ok=(np.nan_to_num(E(x[4]))>0)&(d>0)&(sd*(c-L)>0)&(sd*(t1-L)>0)&(np.ones(M.n,bool) if free else (sd*(t1-L)-.4)/(d+.4)>=x[10]);t2=np.where(sd*(t2-t1)>0,t2,np.nan)
    T,D=lim(*M.raw[:4],M.no,M.i0,ok,L,s,t1,t2,s2,np.nan_to_num(E(x[11]))>0,E('a'),sd,M.dm,len(M.ds),thru);return np.array(T,float).reshape(-1,7),D,int(ok.sum())
Rr=lambda r:(r[:,3]-.4)/(r[:,4]+.4)
if __name__=='__main__':
    M=Free();G=prepw(M);R=[run(M,G,x) for x in L13]
    if '--count' in sys.argv:
        for x,(r,_,n) in zip(L13,R): print(x[0],x[2][:22],'注文の足',n,'約定',len(r),'余地を見ない約定',len(run(M,G,x,0.,True)[0]),'15分以内に終わる%',round(float(((r[:,2]-r[:,1])<=15).mean()*100)) if len(r) else '','終わり方',{int(k):int((r[:,5]==k).sum()) for k in np.unique(r[:,5])},'半分利確',int(r[:,6].sum()))
        sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=Free();H=prepw(N);n=len(N.b.A.o);bad=k=0
        for x,(r,_,_) in zip(L13,R):
            q=run(N,H,x)[0];u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);bad+=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6)
        e=sum(abs(Rr(r).sum()-D.sum()) for r,D,_ in R);print('先読み検査 取引',k,'食い違う仮説',bad,'/ 停止帯の約定',sum(int(M.no[r[:,1].astype(int)].sum()) for r,_,_ in R),'/ 日次合計と取引合計の差',round(e,3));sys.exit()
    W=[];U={'B':0,'S':0};yr=M.b.A.d.srv.dt.year.values
    for x,(r,D,n) in zip(L13,R):
        f=run(M,G,x,0.,True)[0];th=run(M,G,x,.1)[0];y=pd.Series(D,M.ds).groupby(M.ds.year).sum();U[x[0]]+=D;w=r[:,3]>.4
        W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],D.sum(),Rr(th).sum(),Rr(r).mean(),Rr(f).mean(),(r[:,3]/(r[:,4]+.4)).sum(),w.mean()*100,(r[w,3].mean()-.4)*10,(r[~w,3].mean()-.4)*10,np.median(r[:,2]-r[:,1])/60,(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100))
    T=pd.DataFrame(W,columns='売買 仮説 回数 y23 y24 y25 計 突抜け計 1回R 余地なし1回R 費用0 勝率 勝pips 負pips 保有h 日またぎ'.split());T.round(3).to_csv('box13_list.csv',index=False);pd.set_option('display.width',250);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[:15];print(T.round(2).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','突抜け計','費用0']].sum().round(1))
    for z in(-2.1,-1.4,-.8,.8,1.4,2.1):
        H=prepw(M,z);q={'B':[0,0.],'S':[0,0.]}
        for x in L13: r=run(M,H,x)[0];q[x[0]][0]+=len(r);q[x[0]][1]+=Rr(r).sum()
        print('偽の壁',z,{k:(v[0],round(v[1],1),round(v[1]/max(v[0],1),3)) for k,v in q.items()})
    O={f'壁の指値 {a}':why.norm_(pd.Series(U[a],M.ds)).loc['2023-07-01':] for a in 'BS'}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box13',[why.report(k,s) for k,s in O.items()],' logics13.py を均等に持った口座。')
