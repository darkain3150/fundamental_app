"""3巡目: 広い語彙を7通貨へ。決めごとは README.md。使い方: lexfx.py build A|B(単位ごとの日ごとの損益)、lexfx.py judge、lexfx.py look"""
import os,sys,time,warnings,numpy as np,pandas as pd,fx
from numba import njit
sys.path.append(os.path.dirname(os.path.abspath(__file__))+'/../xauusd/mine');import lex
warnings.filterwarnings('ignore');HOLD=(8,46,230);FR=((1,'30分'),(4,'2時間'),(8,'4時間'),(46,'1日'));OUT=fx.W+'fxd/lex_%s.npz'
def bars(B,j):
    """節目ごとの、直前の30分の高安。値段は「通貨1単位のドル」の向き。休みや区切りをまたぐ節目は、終値だけ"""
    t,b,a=fx.raw(fx.PAIR[j],range(2005,2015) if B.b is not None and B.side=='A' else range(2014,2025));H,L=(b[:,1]+a[:,1])/2,(b[:,2]+a[:,2])/2
    if fx.INV[j]: H,L=1/L,1/H
    nt=B.ms//60000;e=np.searchsorted(t,nt);s=np.searchsorted(t,nt-30);x=np.exp(B.X[:,j]);h,l=x.copy(),x.copy()
    for k in range(6): i=s+k;m=i<e;h[m]=np.maximum(h[m],H[i[m]]);l[m]=np.minimum(l[m],L[i[m]])
    return x*1e5,h*1e5,l*1e5
def events(B,j):
    x,h,l=bars(B,j);n=len(x);X=pd.DataFrame(dict(ms=B.ms,x=x,h=h,l=l,sid=pd.factorize(B.nyd)[0]));X['o']=X.x.shift();T={}
    for m,nm in FR:
        F,jj=lex.frame(X,m);E,_,_=lex.lib(F);k=jj<n
        for a,(f,u,d) in E.items():
            for s,v in(('上',u),('下',d)): o=np.zeros(n,bool);o[jj[k]]=v[k];T[f'{nm} {a} {s}']=(f,o)
    return T
@njit(cache=True)
def run(ev,u,H,dO,cost,fin,live,b,di,g,k,fl,fs):
    """買いだけの損益。fl・fs は買い・売りで持った時に払う金利"""
    q=0.;r=0;n=len(ev)
    for i in range(n):
        if i and b[i]!=b[i-1]: q=0.;r=0
        if live[i]:
            p=q
            if ev[i] and u[i]>0:
                if r<=0: p=u[i]
                r=H
            if r<=0: p=0.
            if p!=q: k[di[i]]+=cost[i]*abs(p-q);q=p
        r-=1
        if q!=0:
            d=di[i];g[d]+=q*dO[i];f=q*fin[i]
            if f<0: fl[d]+=f
            else: fs[d]-=f
@njit(cache=True)
def hold(ev,u,H,live,b,sgn,w):
    q=0.;r=0
    for i in range(len(ev)):
        if i and b[i]!=b[i-1]: q=0.;r=0
        if live[i]:
            if ev[i] and u[i]>0:
                if r<=0: q=u[i]
                r=H
            if r<=0: q=0.
        r-=1;w[i]+=sgn*q
def box(side): B=fx.Box(side);B.side=side;B.u=np.nan_to_num(.01/B.vol);B.ok=B.live&~B.st[:,None];return B
def build(side):
    t0=time.time();B=box(side);R=None
    for j in range(7):
        T=events(B,j);N=list(T)
        if R is None: R=np.zeros((4,len(N)*3,B.nd),'f4');names=N;cnt=np.zeros((len(N),7),int);bits=[]
        assert N==names;V=np.array([T[k][1] for k in N]);cnt[:,j]=V.sum(1);bits.append(np.packbits(V,axis=1))
        q=np.zeros((4,B.nd))
        for a in range(len(N)):
            for h,H in enumerate(HOLD): q[:]=0;run(V[a],B.u[:,j],H,B.dO[:,j],B.cost[:,j],B.fin[:,j],B.ok[:,j],B.b,B.di,*q);R[:,a*3+h]+=q
        print(side,fx.CUR[j],'単位',len(N)*3,'秒',round(time.time()-t0),flush=True)
    np.savez(OUT%side,R=R,names=names,fam=[T[k][0] for k in names],cnt=cnt,bits=np.array(bits),wk=B.wk,db=B.db)
def rel(side):
    """4巡目: 出来事の通貨を買い、7通貨の等分を売る。費用は正味の注文量(12/7)で近似し、まとめた後は正確に数える"""
    Z=dict(np.load(OUT%side));B=box(side);u=B.u;inv=np.where(u>0,1/np.where(u>0,u,1),0);dO=B.dO-(B.dO*u).mean(1)[:,None]*inv;fin=B.fin-(B.fin*u).mean(1)[:,None]*inv;n=len(Z['names']);R=np.zeros_like(Z['R']);q=np.zeros((4,B.nd))
    for j in range(7):
        V=np.unpackbits(Z['bits'][j],axis=1)[:,:len(B.ms)].astype(bool)
        for a in range(n):
            for h,H in enumerate(HOLD): q[:]=0;run(V[a],u[:,j],H,dO[:,j],B.cost[:,j]*12/7,fin[:,j],B.ok[:,j],B.b,B.di,*q);R[:,a*3+h]+=q
    np.savez(OUT%(side+'rel'),R=R)
def look():
    """先読みの点検: 途中で切ったデータで作り直し、それまでの出来事が同じか"""
    B=box('B');r=fx.raw
    for c in('2016-06-24 05:30','2019-03-06 14:00','2024-08-05 03:00'):
        cut=int(pd.Timestamp(c).value//10**6)
        def R(p,y): t,b,a=r(p,y);m=t<cut//60000;return t[m],b[m],a[m]
        for j in(1,3):
            T=events(B,j);fx.raw=R
            C=box('B');U=events(C,j);fx.raw=r;m=B.ms<cut;bad=[k for k in T if (T[k][1][m]!=U[k][1][m]).any()];print(c,fx.CUR[j],'出来事',sum(int(T[k][1][m].sum()) for k in T),'食い違う部品',len(bad),bad[:5],flush=True)
sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*fx.YR
def judge(rl=False):
    import book;Z={s:dict(np.load(OUT%s)) for s in 'AB'}
    if rl: [Z[s].update(R=np.load(OUT%(s+'rel'))['R']) for s in 'AB']
    n=Z['A']['names'];assert (n==Z['B']['names']).all();rng=np.random.default_rng(3);ok=np.ones(len(n),bool)
    for s in 'AB': ok&=(Z[s]['cnt']>0).sum(1)>=6
    if rl: ok&=np.array(['カルマン' not in x for x in n])
    ok=np.repeat(ok,3);hd=np.tile(np.arange(3),len(n))[ok];print('きっかけ',len(n),'使える単位',int(ok.sum()),'×買い・売り')
    G,K,FL,FS,M={},{},{},{},{}
    for s in 'AB':
        q=Z[s]['R'][:,ok][:,:,Z[s]['wk']].astype(float);G[s],K[s],FL[s],FS[s]=q;M[s]=G[s].copy()
        for h in range(3): M[s][hd==h]-=G[s][hd==h].mean(0)
    def keep(I,nm,N=1000):
        a,b=[M[s][I]/M[s][I].std(1,keepdims=True) for s in 'AB'];v=np.corrcoef(a.mean(1),b.mean(1))[0,1];U=[]
        x,y=[z@rng.choice([-1.,1.],(z.shape[1],N)) for z in(a,b)];U=[np.corrcoef(x[:,i],y[:,i])[0,1] for i in range(N)]
        print('①残り方',nm,len(I),round(v,3),'95%点',round(float(np.quantile(U,.95)),3),'位置',round(float(np.mean(np.array(U)<v))*100,1),'大きさの比',round(float(np.polyfit(sr(a),sr(b),1)[0]),2),flush=True)
    keep(np.arange(len(hd)),'全部');[keep(np.flatnonzero(hd==h),f'持つ長さ{HOLD[h]/2:.0f}時間相当') for h in range(3)]
    Bx={s:box(s) for s in 'AB'};gold={s:book.gold(s)[Bx[s].wk] for s in 'AB'};idx=np.flatnonzero(ok);D=[]
    for a,b in('AB','BA'):
        sd=M[a].std(1);zl=sr(M[a])+(-K[a]+FL[a]).mean(1)/sd*fx.YR;zs=-sr(M[a])+(-K[a]+FS[a]).mean(1)/sd*fx.YR;z=np.r_[zl,zs];top=np.argsort(-z)[:len(z)//10];B=Bx[b];w=np.zeros((len(B.ms),7));V=[np.unpackbits(Z[b]['bits'][j],axis=1)[:,:len(B.ms)].astype(bool) for j in range(7)]
        for t in top:
            g=1. if t<len(zl) else -1.;c=idx[t%len(zl)]
            for j in range(7): x=w[:,j].copy();hold(V[j][c//3],B.u[:,j],HOLD[c%3],B.ok[:,j],B.b,g,x);w[:,j]=x
        if rl: w-=np.where(B.u>0,w/np.where(B.u>0,B.u,1),0).mean(1)[:,None]*B.u
        w/=np.abs(w).mean()/B.u.mean();w=fx.band(w,.25*B.u);g,k,r=B.account(w,parts=True);y=(g-k+r).sum(1);q=y[B.wk];o=gold[b];d=[round(book.sr(o/o.std()+v*q/q.std())-book.sr(o),3) for v in(.25,.5,1)];D.append(d[1])
        print('②',a+'で選び'+b+'で測る 単位',len(top),'買いの割合',round(float((top<len(zl)).mean()),2),'長さの内訳',np.bincount(hd[top%len(zl)],minlength=3),'選ぶ側の点',round(float(z[top].mean()),2),'費用前',B.sr(g.sum(1)),'費用後',B.sr(y),'費用の年率',round(float(k.sum(1)[B.wk].mean()/g.sum(1)[B.wk].std()*fx.YR),2),'ドル売りの向き',round(float(np.sign(w.sum(1)).mean()),2),'金との相関',round(float(np.corrcoef(q,o)[0,1]),2),'足した差',d,flush=True)
        u=w.copy();u[2:]=w[:-2];u[:2]=0;print('   1時間遅れの費用後',B.sr(B.account(u)))
    print('③重さ0.5の差',D,'平均',round(float(np.mean(D)),3));F=np.repeat(Z['A']['fam'],3)[ok];za,zb=sr(M['A']),sr(M['B']);print('分類ごと 数・前半と後半の一致');[print('  ',f,int((F==f).sum()),round(float(np.corrcoef(za[F==f],zb[F==f])[0,1]),2)) for f in np.unique(F) if (F==f).sum()>20]
if __name__=='__main__':
    a=sys.argv[1]
    if a=='build': build(sys.argv[2])
    elif a=='rel': rel(sys.argv[2])
    elif a=='look': look()
    else: judge(len(sys.argv)>2)
