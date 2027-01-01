"""165巡目: 時期と向きの両方が前もって分かる注文。決めごとは TICK_RESULTS.md"""
import os,numpy as np,pandas as pd
from math import erf
H_=os.path.dirname(os.path.abspath(__file__));p=os.path.join(H_,'late148.py');s_=open(p,encoding='utf-8').read();G={'__file__':p};exec(compile(s_[:s_.index("B=open_(")],p,'exec'),G);open_,run,bd,M,judge=[G[k] for k in('open_','run','bd','M','judge')]
import sys;sys.path.insert(0,os.path.dirname(H_));import rb_sig as g
sr=lambda y:y.mean(-1)/(y.std(-1)+1e-12)*252**.5;cc=lambda a,b:float(np.corrcoef(a,b)[0,1])
nq=pd.read_csv(os.environ['XAU_WORK']+'/ext158/NASDAQCOM.csv',index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna()
def prep(X):
    q=g.ny(X.ms);X.hm=(q.hour*60+q.minute).values;X.day=(q+pd.Timedelta('6h')).normalize();X.t=q;return X   # 1日=18:00始まり
def hold(X,i0,i1,v):
    """i0 の節目で v を建て i1 で閉じる。停止中なら、明けた最初の節目で建てる(閉じる時刻は同じ)"""
    w=np.zeros(len(X.ms))
    for a,b,z in zip(i0,i1,v):
        while a<b and X.st[a]: a+=1
        if a<b and X.N[a]>0: w[a:b]=z/X.N[a]
    return w
def at(X,hm): i=np.flatnonzero((X.hm==hm)&(X.day.dayofweek.values<5));return pd.Series(i,index=X.day[i])
def A12(X,t0=750):
    t1=t0+60;a,b,c=at(X,t0%1440),at(X,t1%1440),at(X,(t1+120)%1440);e=b.shift();d=pd.DataFrame(dict(a=a,b=b,c=c,e=e)).dropna().astype(int);d=d[(d.a<d.b)&(d.b<d.c)&(d.e<d.a)];m=np.clip((X.x[d.a]-X.x[d.e])/np.where(X.N[d.a]>0,X.N[d.a],np.nan),-1,1);k=np.isfinite(m);d,m=d[k],m[k];return hold(X,d.a,d.b,m),hold(X,d.b,d.c,-m),len(d)
def dayclose(X): i=np.r_[np.flatnonzero(X.day[1:]!=X.day[:-1]),len(X.ms)-1];s=pd.Series(X.x[i].astype(float),index=X.day[i]);return s[s.index.dayofweek<5]
def B_(X):
    s=dayclose(X);r=np.log(s).diff();n=np.log(nq).diff();e=at(X,810);D=e.index;mo=pd.Series(D,index=D).groupby(D.to_period('M')).agg(list);i0,i1,v=[],[],[]
    for m,L in mo.items():
        if len(L)<15: continue
        a,b=L[-4],L[-1];g0=s[s.index<a].iloc[-1:] ;pm=s[s.index<L[0]].iloc[-1:]
        q=n[n.index<=a-pd.offsets.BDay(2)];sg,sn=r[r.index<a].tail(60),q.tail(60)
        if len(pm)==0 or len(sg)<60 or len(sn)<60: continue
        z=np.log(g0.iloc[0]/pm.iloc[0])/sg.std()-q[q.index>pm.index[0]].sum()/sn.std();i0.append(e[a]);i1.append(e[b]);v.append(-np.clip(z/21**.5,-1,1))
    return hold(X,i0,i1,v),len(v)
def C_(X):
    s=dayclose(X);r=np.log(s).diff();u=(r.rolling(5).std()/r.rolling(60).std()>1.5);tr=np.sign(np.log(s/s.shift(60)));z=(-tr*u).where(tr.notna(),0).shift();e=at(X,1110);z=z.reindex(e.index).fillna(0).values;e=e.values;w=np.zeros(len(X.ms));cur=0.
    for k in range(len(e)):
        a,b=e[k],e[k+1] if k+1<len(e) else len(w)
        if z[k]==0: cur=0.;continue
        if cur==0 or np.sign(cur)!=z[k]:
            cur=0.
            while a<b and X.st[a]: a+=1
            if a<b and X.N[a]>0: cur=z[k]/X.N[a]
        w[a:b]=cur
    return w,int((np.diff(np.sign(np.r_[0,w]))!=0).sum())
if __name__=='__main__':
    P5=np.load(M+'past_05.npz');XS=[];rng=np.random.default_rng(165);R={}
    for f in('lex_past.npz','lex_select.npz'):
        X=prep(open_(f));XS.append(X);c2=P5['W'][np.searchsorted(P5['ms'],X.ms)] if 'past' in f else judge.cand2(X);wk=X.wk;PP=[wk&(X.db==i) for i in range(3)]+[wk];F=lambda v:[round(float(sr(v[p])),2) for p in PP];n_=lambda w:(lambda z:z[0]-z[1])(run(X,w));base=bd(X,c2);a0=n_(base);c0=n_(c2);ho=n_(np.where(X.N>0,1/np.where(X.N>0,X.N,1),0.))
        print('==',f,'検査 候補2',F(c0),'ずっと買い',F(ho),'節目',len(X.ms),X.t[0],X.t[-1]);a1,a2,na=A12(X);b,nb=B_(X);c,ncc=C_(X)
        for nm,w,n in(('A1',a1,na),('A2',a2,na),('B',b,nb),('C',c,ncc)):
            G_,K_=run(X,w);v=G_-K_;q=.5*run(X,c2)[0][wk].std()/G_[wk].std();Y=n_(base+q*w)[wk];Z=a0[wk];m=len(Z)//5;i=rng.integers(m,size=(2000,m));h=lambda u:u[:m*5].reshape(m,5)[i].reshape(2000,-1);d=sr(h(Y))-sr(h(Z));R.setdefault(nm,[]).append((float(sr(Y)-sr(Z)),float(d.std())));D=np.c_[np.ones(wk.sum()),c0[wk],ho[wk]];bt=np.linalg.lstsq(D,v[wk],rcond=None)[0];print(nm,'回数',n,'費用前',F(G_),'費用後',F(v),'買い・売りの時間%',[round(float((np.sign(w)==s).mean()*100),1) for s in(1,-1)],'候補2との相関',round(cc(v[wk],c0[wk]),2),'除いた力',round(float(sr(v[wk]-D[:,1:]@bt[1:])),2),'足した差',round(R[nm][-1][0],3),'誤差',round(R[nm][-1][1],3),flush=True)
        S=[]
        for t0 in range(0,1440,30):
            if 870<t0<1110 or t0==750: continue
            try: u1,u2,k=A12(X,t0)
            except Exception as e: print('時刻',t0,e);continue
            if k>800: S.append((float(sr(run(X,u1)[0][wk])),float(sr(run(X,u2)[0][wk]))))
        S=np.array(S);print('ほかの時刻',len(S),'費用前の中央',np.median(S,0).round(2),'A1・A2 の順位%',[round(float((S[:,j]<sr(run(X,w)[0][wk])).mean()*100)) for j,w in enumerate((a1,a2))])
    for nm,r in R.items(): d,e=np.array(r).T;w=1/e**2;m=(d*w).sum()/w.sum();se=w.sum()**-.5;print(nm,'ならした差',round(float(m),3),'誤差',round(float(se),3),'0以下の見込み%',round(50*(1-erf(m/se/2**.5)),1))
