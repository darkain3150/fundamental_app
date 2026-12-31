"""14巡目: 銀とドル円の1分足を、金の持ち高の条件に使う。決めごとは TICK_RESULTS.md。使い方: r14.py(1つずつ)、r13.py r14 all(合わせた口座)"""
import os,numpy as np,pandas as pd,r9
from concurrent.futures import ProcessPoolExecutor
S_=os.environ['XAU_WORK'].rstrip('/')+'/';M=r9.M;p=M.p.values
def other(n):
    s=pd.read_parquet(S_+n+'_u.pq',columns=['utc','c']);t=(s.utc.astype('datetime64[ms]').astype('int64')+60000).values;i=np.searchsorted(t,M.ts.values,side='right')-1;j=np.maximum(i,0);return np.where((i>=0)&(M.ts.values-t[j]<=1800000),s.c.values[j],np.nan)
def rules():
    ag,uj=other('XAGUSD'),other('USDJPY');au=p/1000.;jg,ra=au*uj,au/ag;P=pd.Series
    roll=lambda x,n,f:getattr(P(x).rolling(n,min_periods=int(n*.8)),f)()
    def latch(b,s,xb,xs,ok):
        w=np.zeros(len(p));c=0
        for i in range(len(p)):
            if not ok[i]: c=0
            else:
                if c==1 and xb[i] or c==-1 and xs[i]: c=0
                if b[i]: c=1
                elif s[i]: c=-1
            w[i]=c
        return w
    for n in(48,240):
        H=lambda x:roll(x,n,'max').shift().values;L=lambda x:roll(x,n,'min').shift().values;hs,ls,hg,lg,hj,lj=H(ag),L(ag),H(au),L(au),H(jg),L(jg);ms,mj=(hs+ls)/2,(hj+lj)/2
        yield '銀の先抜け',n,latch((ag>hs)&(au<=hg),(ag<ls)&(au>=lg),(au>hg)|(ag<ms),(au<lg)|(ag>ms),np.isfinite(ag)&np.isfinite(hs))
        yield '円建ての金の抜け',n,latch(jg>hj,jg<lj,jg<mj,jg>mj,np.isfinite(jg)&np.isfinite(hj))
        ch=lambda x:np.nan_to_num(np.sign(x-P(x).shift(n).values));g,u,s,j=ch(au),ch(uj),ch(ag),ch(jg)
        yield 'ドル円と食い違う金',n,np.where((u==g),g,0)
        yield 'ドル円と素直な金',n,np.where((u==-g),g,0)
        m,sd=roll(ra,n,'mean').values,roll(ra,n,'std').values;z=(ra-m)/sd
        yield '金銀比の戻り',n,latch(z<-2,z>2,z>=0,z<=0,np.isfinite(z))
        yield '三つの一致',n,np.where((g==s)&(g==j),g,0)
if __name__=='__main__':
    import r13,acct11 as a,port9
    for n in('XAGUSD','USDJPY'): x=other(n);print(n,'判定できる節目',np.isfinite(x).mean().round(3),'最後',pd.to_datetime(M.ts[np.isfinite(x)].max(),unit='ms'))
    sh=port9.sh;SG=port9.SEG
    def dl(w): r,_,c=r13.pnl(w);y=pd.Series(r).groupby(a.ix).sum()[:'2026-11-30'];return y[y.index.weekday<5],c
    sel=lambda y:sh(pd.concat([y[p_:q] for p_,q in(SG['選1'],SG['選2'])]))
    for k,n,w in rules():
        y,c=dl(w);A=sel(y);B=np.array([sel(dl(np.concatenate([np.zeros(j),w[:-j]]))[0]) for j in range(48,9601,48)]);one=dl(np.append(0,w[:-1]))[0];g={s:round(float(sh(y[p_:q])),2) for s,(p_,q) in SG.items()};ok=g['選1']>0 and g['選2']>0 and (B<A).mean()>=.95
        print(k,n,'月の回数',round(c/47/2,1),g,'順位',round((B<A).mean()*100),'30分遅れ',round(float(sh(one)),2),'買いだけ/売りだけ',[round(float(sh(dl(np.where(w*d>0,w,0))[0])),2) for d in(1,-1)],'★選' if ok else '',flush=True)
