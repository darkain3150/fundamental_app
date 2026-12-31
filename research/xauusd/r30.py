"""30巡目: 売買の偏り(PAXGの成行買い、気配の量)。決めごとは TICK_RESULTS.md"""
import os,glob,zipfile,numpy as np,pandas as pd,tk,r9,r13,r15,r25,r26,port9
from concurrent.futures import ProcessPoolExecutor
M=r9.M;ts=M.ts.values;HM=M.hm.values;S_=os.environ['XAU_WORK']+'/';CA=S_+'r30_book.npz';op=np.append(True,M.day.values[1:]!=M.day.values[:-1])|(HM==1830);op=HM==1830;NN=r13.N
def bk(f):
    t,a,b,av,bv=tk.load(f);n=np.searchsorted(ts,t);g=n<len(ts);z=lambda w:np.bincount(n[g],weights=w[g],minlength=len(ts));return z(bv.astype(float)),z(av.astype(float))
def book():
    if not os.path.exists(CA):
        with ProcessPoolExecutor(4) as P: X=list(P.map(bk,tk.weeks('2022-01-01')))
        np.savez(CA,b=sum(x[0] for x in X),a=sum(x[1] for x in X))
    z=np.load(CA);return z['b'],z['a']
def paxg():
    d=pd.read_parquet(S_+'ext4/PAXGUSDT.pq')[['c','q','bq']];X=[d]
    for f in sorted(glob.glob(S_+'ext4new/PAXG-2026-*.zip')):
        if os.path.getsize(f)<1e5: continue
        z=zipfile.ZipFile(f);e=pd.read_csv(z.open(z.namelist()[0]),header=None,usecols=[0,4,7,10],names=list(range(12)));e.columns=['t','c','q','bq'];e.index=pd.to_datetime(e.t,unit='us');X.append(e[['c','q','bq']])
    d=pd.concat(X);assert d.index.is_unique and d.index.is_monotonic_increasing;return d
def daily(v): return np.where(op,v,9.)   # 9=前の向きのまま
def med(x): s=pd.Series(x[op]);m=s.shift().rolling(60,min_periods=48).median();y=np.full(len(x),np.nan);y[op]=np.sign(s-m);return np.nan_to_num(y)
def rules():
    P=paxg();e=(P.index.values.astype('datetime64[ms]').astype('int64')+60000);cq=np.append(0,P.q.cumsum().values);cb=np.append(0,P.bq.cumsum().values);at=lambda T:np.searchsorted(e,T,side='right')
    def im(h): j,i=at(ts),at(ts-h*3600000);q=cq[j]-cq[i];ok=(ts<=e[-1])&(q>0);return np.where(ok,(2*(cb[j]-cb[i])-q)/np.where(q>0,q,1),np.nan)
    print('PAXG 足',len(P),'最後',P.index[-1],'節目の値あり',np.isfinite(im(24)).mean().round(3))
    yield 'PAXGの偏り','1日',daily(med(im(24)))
    yield 'PAXGの偏り','5日',daily(med(im(120)))
    p=M.p.values/1000.;w=np.full(len(ts),0.);gp=np.append(False,np.diff(ts)>40*3600000);c=P.c.values;n=0;live=False;out=np.zeros(len(ts));cur=0.
    for i in np.where(gp)[0]:
        j=i
        while j<len(ts) and HM[j]!=1830 and j<i+4: j+=1
        if j>=len(ts) or HM[j]!=1830 or ts[j]>e[-1] or not NN[j]>0: continue
        a,b=c[at(ts[i-1])-1],c[at(ts[j])-1];res=(b/a-1)*p[i-1]-(p[j]-p[i-1])
        # 残り = 休場前からのPAXGの動き(金の値段に直した額) − 金の動き
        if abs(res)>=.1*NN[j]/1000.: k=j+1;k2=np.where(HM[j+1:j+60]==1830)[0];end=j+1+(k2[0] if len(k2) else 46);out[j:end]=np.sign(res);n+=1
    print('週末の合図',n,'週末',gp.sum());yield '週末の差','PAXG',out
    b,a=book();cs=lambda x:pd.Series(x).rolling(46,min_periods=40).sum().values;B,A=cs(b),cs(a);z=(B-A)/(B+A);print('気配の量の偏り 中央',np.nanmedian(z).round(4),'値あり',np.isfinite(z).mean().round(3));s=med(z);yield '気配の量の偏り','1日',daily(s)
    mv=np.abs(pd.Series(M.p.values).diff(46).values);yield '動かない時の量の偏り','1日',daily(np.where(mv<.3*NN,s,0))
if __name__=='__main__':
    f=r26.f;cut=r25.cut;R0,W0,_=r26.base();r,b,o,k=r26.run();R1,W1=r26.grid(r,b);n=lambda R:R/cut(r15.day(R)).std();T=n(R0)+n(R1);print('今の組',f(r15.day(T)));L=list(rules())
    with ProcessPoolExecutor(4) as P:
        for (k,nm,w),x in zip(L,P.map(r15.one,L)):
            g=x[6];ok=g['選1']>0 and g['選2']>0 and x[7]>=.95;y=r15.day(x[2]);print(k,nm,'回数',r13.pnl(np.asarray(w,float))[2],f(y),'順位',round(x[7]*100),'今の組との相関',round(cut(y).corr(cut(r15.day(T))),2),'30分遅れ',f(r15.day(x[4]))['全'],'★選' if ok else '')
            if ok: print('   足した組',f(r15.day(n(R0)+n(R1)+n(x[2]))),flush=True)
    print('終了')
