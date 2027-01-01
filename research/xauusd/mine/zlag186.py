"""186巡目: ゼロラグEMA3本の抜け(ユーザー提示の Pine Script を初期設定のまま移したもの。原作 © FIATLVX_quant、MPL 2.0)。決めごとは ../TICK_RESULTS.md
使い方: zlag186.py / zlag186.py look(先読みの点検) / zlag186.py fx"""
import sys,os,numpy as np,pandas as pd
from numba import njit
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../../fx'];import mtf182 as m
FIN=(5,15,60,240)
def ema(x,n): return pd.Series(x).ewm(alpha=2/(n+1),adjust=False).mean().values
def zl(x,n): a=ema(x,n);return 2*a-ema(a,n)
@njit(cache=True)
def rma(x,n):
    o=np.full(len(x),np.nan);o[n-1]=x[:n].mean()
    for i in range(n,len(x)): o[i]=(o[i-1]*(n-1)+x[i])/n
    return o
@njit(cache=True)
def bos(h,l,c,n=5,N=50):
    """最後の構造の抜け(1=上、-1=下、0=まだ)。元のコードの swingPoints と break をそのまま"""
    L=len(c);o=np.zeros(L,np.int64);s1=s2=1;bh=bl=mh=ml=np.nan;hb=lb=False;last=0
    for i in range(L):
        ph,pl=bh,bl
        for q,(w,s) in enumerate(((n,s1),(N,s2))):
            if i<w: continue
            t=h[i-w]>h[i-w+1:i+1].max();b=l[i-w]<l[i-w+1:i+1].min() and not t;nh=t and s==-1;nl=b and s==1;s=1 if nh else -1 if nl else s
            if q==0:
                s1=s
                if nh: bh=h[i-w];hb=False
                if nl: bl=l[i-w];lb=False
            else:
                s2=s
                if nh: mh=h[i-w]
                if nl: ml=l[i-w]
        if i and ph==ph and c[i]>bh and c[i-1]<=ph and not hb and mh==mh and bh!=mh: hb=True;last=1
        if i and pl==pl and c[i]<bl and c[i-1]>=pl and not lb and ml==ml and bl!=ml: lb=True;last=-1
        o[i]=last
    return o
@njit(cache=True)
def sim(o,h,l,c,atr,up,dn,sg,halt):
    """元のコードの主な処理の順番どおり。sg: 1=買いの合図、-1=売りの合図(休みと保有中の条件は中で見る)。戻り: 取引(向き,入った足,閉じた足,入値,出値,損切り,理由)"""
    R=[];act=np.zeros(2,np.int64);ap=np.zeros(2,np.int64);ap2=np.full(2,-1,np.int64);stp=np.zeros(2);sp=np.full(2,np.nan);l2=np.zeros(2);lastx=np.zeros(2,np.int64);ev=[[0],[0]];ev[0].pop();ev[1].pop();pe=0;pc=np.zeros(2,np.bool_);op=0;osp=0;e=0.;ei=0;risk=0.;hit=0;blocked=0
    tg=(1.,5.,10.)
    def mark(v,i):
        if len(v)==0 or v[-1]!=i: v.append(i)
    for i in range(len(c)):
        for z in range(2):
            d=1-2*z
            if pc[z] and op==d: R.append((d,ei,i,e,o[i],stp[z],2));op=0
            pc[z]=False
        if pe!=0 and op==0:
            z=0 if pe==1 else 1
            if halt[i]: act[z]=0;blocked+=1                      # 停止の間の新規は見送る(Claude が足した決まり)
            else: op=pe;e=o[i];ei=i;risk=(e-stp[z])*pe;hit=0
        pe=0
        if op!=0:
            z=0 if op==1 else 1;d=op;S=stp[z];x=0.;r=0;adv=l[i] if d==1 else h[i];fav=h[i] if d==1 else l[i]
            if (o[i]-S)*d<=0: x=o[i];r=1
            else:
                while risk>0 and hit<3 and (o[i]-(e+d*tg[hit]*risk))*d>=0: hit+=1
                if hit==3: x=o[i];r=3
                elif (adv-S)*d<=0: x=S;r=1
                else:
                    while risk>0 and hit<3 and (fav-(e+d*tg[hit]*risk))*d>=0: hit+=1
                    if hit==3: x=e+d*10.*risk;r=3
            if r:
                R.append((d,ei,i,e,x,S,r));op=0;act[z]=0
                if r==3: lastx[z]=i;mark(ev[z],i)
        bb=(c[i]<dn[i] and c[i]<l2[0],c[i]>up[i] and c[i]>l2[1]);go=[False,False];se=[False,False]
        for z in range(2):
            d=1-2*z;n=0
            for b in ev[z]:
                if i-20<=b<=i-1: n+=1
            while len(ev[z]) and ev[z][0]<i-20: ev[z].pop(0)
            go[z]=act[z]==0 and sg[i]==d and i-lastx[z]>20 and i>=19 and n<2 and op!=-d
            adv=l[i] if d==1 else h[i];se[z]=ap[z]==1 and (sp[z]-adv)*d>0 and (ap2[z]==0 or osp==d)
        for z in range(2):
            if bb[z] and act[z]!=0: act[z]=0;pc[z]=True;lastx[z]=i;mark(ev[z],i)
        for z in range(2):
            if se[z]: lastx[z]=i;mark(ev[z],i);pc[:]=False;pe=0
        for z in range(2):
            if go[z]: d=1-2*z;pe=d;act[z]=1;stp[z]=c[i]-d*1.5*atr[i];l2[z]=c[i]+d*2*1.5*atr[i]
        for z in range(2): ap2[z]=ap[z] if i>=1 else -1;ap[z]=act[z];sp[z]=stp[z]
        osp=op
    if op!=0: z=0 if op==1 else 1;R.append((op,ei,len(c)-1,e,c[-1],stp[z],4))
    return R,blocked
@njit(cache=True)
def money(E,X,D,e,x,c,N,kc,F,st,di,y):
    """日ごとの損益と1回ごとの損益(値幅の倍数)。F=持ち越しの費用の累計[買い,売り]"""
    p=np.zeros(len(E))
    for t in range(len(E)):
        i,j,d=E[t],X[t],D[t];u=1/N[i];pv=e[t];f=F[0] if d==1 else F[1];r=-kc[i]-kc[j];y[di[i]]-=kc[i];y[di[j]]-=kc[j]
        for k in range(i,j+1):
            v=x[t] if k==j else c[k];g=(v-pv)*d*u
            if k>i: g-=(f[st[k]]-f[st[k-1]])*u
            y[di[k]]+=g;r+=g;pv=v
        p[t]=r
    return p
class Z:
    def __init__(s,S,tf,d=None):
        s.g=m.engine.Side(m.engine.W+S+'.npz');s.d=m.bars(S) if d is None else d;d=s.d;T,_=m.tf(d,tf);T=T[T.e<len(d)].reset_index(drop=True);s.T=T;st=T.s.values;o,h,l,c=(T[q].values.astype(float) for q in'ohlc');s.p=o,h,l,c
        tr=np.maximum(h-l,np.maximum(np.abs(h-np.r_[c[0],c[:-1]]),np.abs(l-np.r_[c[0],c[:-1]])));s.atr=rma(tr,14);q=s.atr/rma(tr,100);L=np.stack([zl(c,n) for n in(35,135,200)]);U,D=L.max(0),L.min(0);p1=lambda v:np.r_[np.nan,v[:-1]];ok=(q>=.5)&(q<=1.5)
        s.sg=np.where(ok&(c>U)&(p1(c)<=p1(U))&(c>o),1,0)-np.where(ok&(c<D)&(p1(c)>=p1(D))&(c<o),1,0);s.sg[:200]=0
        b=pd.Series(c).rolling(30);s.up,s.dn=(b.mean()+b.std(ddof=0)).values,(b.mean()-b.std(ddof=0)).values;s.bos=bos(h,l,c)
        N=d.N.values;s.N=N[st];s.halt=d.st.values.astype(bool)[st]|~(s.N>0);s.kc=(d['kc'].values if 'kc' in d else np.full(len(d),.0086))[st];cs=lambda v:np.r_[0,np.cumsum(v)];s.F=np.stack([cs(d.fin.values),cs(d['fs'].values) if 'fs' in d else np.zeros(len(d)+1)]);s.st=st
        day=d.ms.values//86400000;s.ud=np.unique(s.g.day);s.di=np.minimum(np.searchsorted(s.ud,day[st]),len(s.ud)-1);ms=d.ms.values[st];s.lo,s.hi=s.g.ms[0],pd.Timestamp('2021-07-01').value//10**6 if S=='B' else s.g.ms[-1];s.ms=ms;s.wk=max(1,round(5*1380/tf))
    def go(s,side=(1,-1),filt=False,shift=0):
        sg=s.sg.copy()
        if filt: sg[sg!=s.bos]=0
        if shift: k=shift*s.wk;sg=np.r_[np.zeros(k,sg.dtype),sg[:-k]]
        sg[~np.isin(sg,side)|(s.ms<s.lo)|(s.ms>=s.hi)]=0;R,bl=sim(*s.p,s.atr,s.up,s.dn,sg,s.halt);y=np.zeros(len(s.ud))
        if not R: return y,np.zeros(0),None,bl
        D,E,X=(np.array([r[i] for r in R],np.int64) for i in range(3));e,x,S=(np.array([r[i] for r in R]) for i in(3,4,5));w=np.array([r[6] for r in R]);p=money(E,X,D,e,x,s.p[3],s.N,s.kc,s.F,s.st,s.di,y);k=(e-S)*D;q=pd.DataFrame(dict(D=D,E=E,X=X,R=np.where(k>0,(x-e)*D/np.where(k>0,k,1),0),w=w,p=p,h=(s.ms[X]-s.ms[E])/3600000,risk=k/s.N[E]));return y,p,q,bl
f=lambda v,n=4:[round(float(a),n) for a in v]
def job(a):
    j,S,tf=a
    if j>=0: import mtf184 as M
    z=Z(S,tf,M.pair(j,S) if j>=0 else None);o={k:z.go(**v)[:3] for k,v in dict(中心={},買い=dict(side=(1,)),売り=dict(side=(-1,)),構造の抜けつき=dict(filt=True)).items()};o['ずらし']=[z.go(shift=w)[0] for w in range(1,25)];o['合図']=int((z.sg!=0).sum());o['停止']=z.go()[3];return a,o
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    if 'look' in ARG:
        d=m.bars('A')
        for tf in FIN:
            a=Z('A',tf,d)
            for cut in(250001,400003):
                b=Z('A',tf,d.iloc[:cut].copy());n=len(b.sg)-2;print(tf,cut,'食い違い 合図',int((a.sg[:n]!=b.sg[:n]).sum()),'構造',int((a.bos[:n]!=b.bos[:n]).sum()),'取引',*(lambda u,v:(len(u),int((u[['D','E','X']].values!=v[['D','E','X']].values[:len(u)]).sum())))(*[x[x.X<n-1] for x in(a.go()[2],b.go()[2])]))
        sys.exit()
    J=range(7) if 'fx' in ARG else[-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(j,s,t) for s in'AB' for j in J for t in FIN]))
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];sd=(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12);o.append(round(G[k].gain(ys[k],sd),3))
        return o
    def show(t,js,ts,k='中心'):
        K=[(j,x) for j in js for x in ts];ys=[sum(R[j,s,x][k][0] for j,x in K)/len(K) for s in'AB'];q=[pd.concat([R[j,s,x][k][2] for j,x in K]) for s in'AB'];v=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);sr=[g.whole(y) for y,g in zip(ys,G)];z=''
        if k=='中心': B=[[G[i].whole(sum(R[j,s,x]['ずらし'][w] for j,x in K)/len(K)) for i,s in enumerate('AB')] for w in range(24)];z=('位置',round(np.mean([min(b)<min(sr) for b in B])*100),'ずらしの中央',f(np.median(B,0),2))
        pf=lambda r:r[r>0].sum()/-r[r<0].sum()
        print(t,k,'回数',[len(a) for a in q],'1回(N)',f([a.p.mean() for a in q]),'費用の前の平均R',f([a.R.mean() for a in q],3),'勝率',f([(a.R>0).mean() for a in q],2),'PF前',f([pf(a.R) for a in q],2),'PF後',f([pf(a.p) for a in q],2),'÷誤差',round(float(v.mean()/v.std()*len(v)**.5),2),'年率',f(sr,2),'候補2への差',gain(ys),'保有h中央・最長',[(round(a.h.median(),1),round(a.h.max())) for a in q],*z,flush=True)
    for t in FIN:
        for k in('中心','買い','売り','構造の抜けつき'): show(f'{t}分',J,[t],k)
        a=pd.concat([R[j,s,t]['中心'][2] for j in J for s in'AB']);print('   出口の割合と平均R',{n:(round(float((a.w==i).mean()),3),round(float(a.R[a.w==i].mean()),2)) for i,n in((1,'損切り'),(2,'帯'),(3,'10R')) if (a.w==i).any()},'損切り幅の中央(N)',round(a.risk.median(),3),'合図',[sum(R[j,s,t]['合図'] for j in J) for s in'AB'],'停止で見送り',[sum(R[j,s,t]['停止'] for j in J) for s in'AB'])
    for k in('中心','買い','売り','構造の抜けつき'): show('4つの足の等分',J,FIN,k)
