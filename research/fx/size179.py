"""179巡目: 通貨3組の単純な売買+機械学習のロット。決めごとは ../xauusd/TICK_RESULTS.md。使い方: size179.py A|B (学ぶ側) [plant]"""
import sys,os,numpy as np,pandas as pd,fx
from numba import njit
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H,H+'/../xauusd/loop',H+'/../xauusd/mine']
import min1,engine
from size171 import ID,TF,FORM,hold_,fit,SIGN
J=[1,0,3];NM=['USDJPY','EURUSD','AUDUSD']
@njit(cache=True)
def trades(ev,side,hold,tr,x,u,ok,b,dO,cost,fl,fs):
    """建てた節目、閉じた節目、費用後の損益(1日の揺れの倍数)。閉じられない節目では待つ"""
    n=len(x);o=[];f=0
    for i in range(n):
        if not ev[i] or i<f or not ok[i] or not u[i]>0: continue
        U=u[i];pk=x[i]*side;g=lambda_(side,i,dO,fl,fs);r=g-cost[i];j=i+1
        while j<n and b[j]==b[i]:
            v=x[j]*side;pk=max(pk,v)
            if ok[j] and (j-i>=hold or (tr>0 and pk-v>=tr*U)): break
            r+=lambda_(side,j,dO,fl,fs);j+=1
        if j<n and b[j]==b[i]: r-=cost[j]
        o.append((float(i),float(j),r/U));f=j
    return o
@njit(cache=True)
def lambda_(side,i,dO,fl,fs): return side*dO[i]-(fl[i] if side>0 else fs[i])
def ranges(B,j,yrs):
    """直前30分の5分足の高安の平均を、同じ時刻の過去20回の平均で割る。4時間はその平均"""
    t,b,a=fx.raw(fx.PAIR[j],yrs);h=np.log((b[:,1]+a[:,1])/(b[:,2]+a[:,2]));nt=B.ms//60000;e=np.searchsorted(t,nt);s=np.searchsorted(t,nt-30);c=np.r_[0,np.cumsum(h)];r=np.where(e-s>=3,(c[e]-c[s])/np.maximum(e-s,1),np.nan)
    k=B.ny.hour*60+B.ny.minute;S=pd.Series(r);q=S/S.groupby(np.asarray(k)).transform(lambda v:v.shift().rolling(20,min_periods=10).mean());return dict([('分|直前30分',q.values),('分|直前4時間',q.rolling(8,min_periods=4).mean().values)])
def load(S):
    B=fx.Box(S);Z=np.load(fx.W+f'fxd/lex_{S}.npz');nm=list(Z['names']);G=np.load(fx.W+'mine/'+('lex_past.npz' if S=='A' else 'lex_select.npz'));st=min1.strength(B.ms,B.b,G['x']);R=[];u_=B.ny;yrs=range(2005,2015) if S=='A' else range(2014,2025)
    for q,j in enumerate(J):
        V=np.unpackbits(Z['bits'][j],axis=1)[:,:len(B.ms)].astype(bool);m=type('P',(),{})();x=B.X[:,j];m.x=x;m.u=np.nan_to_num(B.vol[:,j]);m.ok=B.live[:,j]&~B.st;m.b=B.b;m.dO=B.dO[:,j];m.cost=np.nan_to_num(B.cost[:,j]);m.fl=-np.minimum(B.fin[:,j],0);m.fs=np.maximum(B.fin[:,j],0);T=[]
        for k,(a,f,sd,tr) in enumerate(FORM):
            e=V[nm.index(list(TF)[f]+' '+ID[a]+(' 上' if sd>0 else ' 下'))];v=np.array(trades(e,float(sd),list(TF.values())[f],tr,x,m.u,m.ok,m.b,m.dO,m.cost,m.fl,m.fs))
            if len(v): T.append(np.c_[v,np.full(len(v),k)])
        T=np.concatenate(T);T=T[np.argsort(T[:,0],kind='stable')];m.a,m.z,m.r,m.k=T[:,0].astype(int),T[:,1].astype(int),T[:,2],T[:,3].astype(int);m.sd=np.array([f[2] for f in FORM])[m.k];n=len(x)
        w=hold_(m.a,m.z,m.sd/m.u[m.a],n);m.sc=1/np.abs(w*m.u).mean();m.ag=np.r_[0,(w*m.u)[:-1]];D=ranges(B,j,yrs)
        for L,d in((1,'30分'),(4,'2時間'),(46,'1日')):
            for v,c in zip(min1.trend(np.exp(x),B.b,L),('向き','伸び','線までの距離')): D[f'流れ|流れの{c} {d}']=v
        for c,v in st.items(): D['強弱|'+c]=v
        for L in(2,8,46,230,920):
            r=np.full(n,np.nan);r[L:]=x[L:]-x[:-L];r[np.r_[np.ones(L,bool),B.b[L:]!=B.b[:-L]]]=np.nan;D[f'値動き|動き{L}']=r/np.where(m.u>0,m.u,np.nan)/(L/46)**.5
            if L in(8,46,230): p=pd.Series(np.abs(np.diff(x,prepend=x[0]))).rolling(L).sum().values;D[f'値動き|まっすぐさ{L}']=np.abs(r)/np.where(p>0,p,np.nan)
        d=pd.Series(x);D['値動き|値幅の比']=(d.diff().rolling(92).std()/d.diff().rolling(920).std()).values;h,l=d.rolling(920).max(),d.rolling(920).min();D['値動き|高安の中の位置']=((d-l)/(h-l)).values;D['時刻|時刻']=(u_.hour+u_.minute/60).values.astype(float);D['時刻|曜日']=u_.dayofweek.values.astype(float);m.D=D;m.q=q;R.append(m)
    return B,R
def X_(m,groups):
    F=np.array([f for f in FORM],float)[m.k];c=[F[:,2],F[:,1],F[:,3],F[:,0],np.full(len(m.k),float(m.q))]
    for n,v in m.D.items():
        g,s=n.split('|')
        if g not in groups: continue
        c.append(v[m.a])
        if SIGN(s): c.append((v[m.a]-(.5 if s=='高安の中の位置' else 0))*F[:,2])
    if '並び' in groups: c+=[m.ag[m.a]*F[:,2],np.abs(m.ag[m.a])]
    return np.stack(c,1).astype('f4')
def relabel(m,dO):
    c=np.cumsum(np.r_[0.,dO]);a,z=m.a,m.z;fl,fs=(np.cumsum(np.r_[0.,v]) for v in(m.fl,m.fs));n=len(dO);zz=np.minimum(z,n-1);e=np.where((z<n)&(m.b[zz]==m.b[a]),m.cost[zz],0);return (m.sd*(c[z]-c[a])-np.where(m.sd>0,fl[z]-fl[a],fs[z]-fs[a])-m.cost[a]-e)/m.u[a]
ALL=['分','流れ','強弱','値動き','時刻','並び']
def main(tr,plant):
    te='B' if tr=='A' else 'A';BL,L=load(tr);BT,T=load(te);assert max(np.abs(relabel(m,m.dO)-m.r).max() for m in L+T)<1e-8
    for s,R in((tr,L),(te,T)): print(s,[(NM[m.q],len(m.a),'1回',round(float(m.r.mean()),4),'買い',round(float(m.r[m.sd>0].mean()),4),'売り',round(float(m.r[m.sd<0].mean()),4)) for m in R])
    cut=np.cumsum([0]+[len(m.a) for m in T]);sp=lambda q:[q[cut[i]:cut[i+1]] for i in range(3)];yr=252**.5;sh=lambda y:float(y[BT.wk].mean()/(y[BT.wk].std()+1e-15)*yr)
    def book(q):
        Y=[]
        for m,p in zip(T,sp(q)):
            w=np.zeros((len(m.x),7));w[:,J[m.q]]=hold_(m.a,m.z,p*m.sd/m.u[m.a],len(m.x))*m.sc;o=w*0;o[:,J[m.q]]=bnd(w[:,J[m.q]],.25/np.where(m.u>0,m.u,np.inf),m.ok,m.b);Y.append(BT.account(o))
        return Y
    def show(n,q):
        Y=book(q);r=np.concatenate([m.r for m in T]);wn=r>0;return dict(名=n,組=[round(sh(y),2) for y in Y],等分=round(sh(sum(Y)),3),勝ちの量=round(float(q[wn].mean()/q.mean()),3),負けの量=round(float(q[~wn].mean()/q.mean()),3)),sum(Y)
    yl=np.concatenate([m.r for m in L]).copy()
    if plant:
        for R in(L,T):
            for m in R: m.r=m.r+np.where(m.D['分|直前30分'][m.a]>1.3,.1,0.)
        yl=np.concatenate([m.r for m in L])
    b,y0=show('同じ量',np.ones(cut[-1]));print(b,flush=True);b0=b['等分'];P=lambda R,g:np.concatenate([X_(m,g) for m in R]);size=lambda f,a,c:(lambda p0,p:(2*(np.searchsorted(p0,p)/len(p0)),(np.searchsorted(p0,p)/len(p0)>.9)*10.))(np.sort(f.predict(a)),f.predict(c));X,Xt=P(L,ALL),P(T,ALL);q1,q2=size(fit(X,yl,0),X,Xt);Y=[y0]
    for n,q in(('学んだ量',q1),('上位1割',q2)): v,y=show(n,q);Y.append(y);print(v,'差',round(v['等分']-b0,3),flush=True)
    if plant: return
    d=[sh(y)-sh(y0) for y in Y[1:]]
    import season176 as s6
    G=engine.Side(engine.W+te+'.npz');ud=pd.DatetimeIndex(pd.Timestamp(1970,1,1)+pd.to_timedelta(np.unique(G.day),unit='D'));k=pd.DatetimeIndex(pd.Timestamp(1970,1,1)+pd.to_timedelta(BT.ud,unit='D'))
    for n,y in zip(('同じ量','学んだ量','上位1割'),Y): v=pd.Series(y,index=k).reindex(ud).fillna(0.).values;print('候補2に足した差',n,round(G.gain(v,(G.c[G.wk].std(),v[G.wk].std())),3))
    for g in ALL: a,c=P(L,[g]),P(T,[g]);v,_=show('材料 '+g,size(fit(a,yl,0),a,c)[0]);print(v,'差',round(v['等分']-b0,3),flush=True)
    N=[]
    for i in range(1,21):
        sg=np.random.default_rng(i).choice([-1.,1.],BL.nd)[BL.di];yy=[]
        for m in L: dO=m.dO.copy();g=m.ok&(m.u>0);mu=np.nanmean(dO[g]/m.u[g]);yy.append(relabel(m,(dO-mu*m.u)*sg))
        r1,r2=size(fit(X,np.concatenate(yy),i),X[::10],Xt);N.append([sh(sum(book(r)))-b0 for r in(r1,r2)])   # 順位の物差しだけ1割で代える(計算を短くする)
    N=np.array(N)
    for j,n in enumerate(('学んだ量','上位1割')): print('入れ替えた世界',n,'本物',round(d[j],3),'中央・95%',np.quantile(N[:,j],[.5,.95]).round(3),'位置',round((N[:,j]<d[j]).mean()*100))
@njit(cache=True)
def bnd(w,h,ok,b):
    o=np.zeros(len(w));p=0.
    for i in range(len(w)):
        if i and b[i]!=b[i-1]: p=0.
        if ok[i]: p=min(max(p,w[i]-h[i]),w[i]+h[i])
        o[i]=p
    return o
if __name__=='__main__': main(sys.argv[1],sys.argv[2:]==['plant'])
