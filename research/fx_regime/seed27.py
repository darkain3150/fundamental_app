"""Seeds against 2002-2023, years never used to find them. Daily fixings only, so: 24h->1 day, 72h->3 days; sessions cannot be reproduced; quiet/wild is approximated by the size of the last day against 20 days. 4h seeds and intraday features cannot be checked here."""
import os,re,slow as W;from slow import *;from base import PAIRS,B1,B2
P28=lambda x:(lambda y:y[:,B1]-y[:,B2])(x.replace([np.inf,-np.inf],nan).to_numpy(float));Lp=P28(L);dl=np.diff(Lp,axis=0,prepend=Lp[:1]);sd=pd.DataFrame(dl).rolling(20,min_periods=15).std().to_numpy();q_=lambda x:np.repeat(np.asarray(x,float)[:,None],28,1)
src=open('seeds2.py').read();src=src[src.index("mk=W.mk"):src.index("en=list(E)")];ns=dict(W=W,np=np,E={},lf27=W,fz=lambda s:s.shift(-1),px=lambda s:q_(s.reindex(ix).ffill(limit=5)),pair=P28);exec(src,ns);FD=dict(ns['E'])
for k,n in((1,'24h'),):
    m1=L-L.shift(k);Z=(m1/m1.rolling(20,min_periods=15).std()).to_numpy()
    for j,c in enumerate(C8):FD[f'{c} moved {n}']=q_(Z[:,j])
    FD[f'base currency strength {n}']=Z[:,B1];FD[f'quote currency strength {n}']=Z[:,B2];FD[f'base minus quote pull {n}']=np.abs(Z[:,B1])-np.abs(Z[:,B2]);FD['spread of all currencies 24h']=q_(Z.std(1))
for k in(1,5,20):FD[f'own move {k*24}h']=(Lp-np.roll(Lp,k,0))/sd
sc_=lambda s:q_(s);lx=np.log(vx);FD.update({'VIX change 1 day':q_(lx.diff()),'VIX change 5 days':q_(lx.diff(5)),'VIX level':q_(vx),'US stocks 1 day':q_(np.log(mk.ndx).diff()),'US stocks 5 days':q_(np.log(mk.ndx).diff(5)),'Nikkei 5 days':q_(np.log(mk.nik).diff(5)),'oil 1 day':q_(np.log(mk.oil).diff()),'oil 5 days':q_(np.log(mk.oil).diff(5)),'US 10y yield 5 days':q_(Y10['USD'].diff(5)),'US 2y yield 1 day':q_(yy['USD'].diff()),'Japan 10y yield 5 days':q_(Y10['JPY'].diff(5)),'yield gap change 5 days':P28(dy(yy,5)),'yield gap change 20 days':P28(dy(yy,20)),'10y gap change 5 days':P28(dy(Y10,5)),'month stretch':P28(m(20)),'3-month stretch':P28(m(60)),'move not explained by yields':P28(resid(20)),'funds position change':P28(cl-cl.shift(5)),'funds position extreme':P28(pct(cl)),'managers position change':P28(ca-ca.shift(5)),'distance to month open':(Lp-pd.DataFrame(Lp).groupby(np.asarray(ix.year*12+ix.month)).transform('first').to_numpy())/sd,'distance to 200h average':(Lp-pd.DataFrame(Lp).ewm(span=8).mean().to_numpy())/sd,'credit spread 5 days':q_(mk.hy.diff(5))})
vv=np.nan_to_num(lx.diff(5).to_numpy())[:,None];qv=np.abs(dl)/pd.DataFrame(np.abs(dl)).rolling(20).mean().to_numpy();CN={'all':1,'Asia':1,'London':1,'NY':1,'day before up':1,'day before down':1,'fear rising':vv>.03,'fear falling':vv<-.03,'pair quiet':qv<.8,'pair wild':qv>1.2};yr=np.asarray(ix.year);T=len(ix);O=[]
def test(f,ctx,p,h,side):
    n,hl=f.rsplit(' ',1)
    if n not in FD or ctx not in CN or h<24:return None
    x=pd.Series(FD[n][:,p]);r_=x.rolling(60,min_periods=30);on=(x>r_.quantile(.95).shift()) if hl=='HIGH' else (x<r_.quantile(.05).shift());on=on.to_numpy()&np.broadcast_to(CN[ctx],(T,28))[:,p] if not np.isscalar(CN[ctx]) else on.to_numpy();k=h//24;y=np.full(T,nan);y[:-k]=(Lp[k:,p]-Lp[:-k,p]);y=y-np.nanmean(y);y=np.clip(y/sd[:,p],-6,6)*side;R=[];last=-9;keep=[]
    for t in np.flatnonzero(on):
        if t-last>=k:keep.append(t);last=t
    keep=np.array(keep,int)
    for a,b in((2002,2012),(2013,2023),(2002,2023)):v=y[keep[(yr[keep]>=a)&(yr[keep]<=b)]];v=v[np.isfinite(v)];R+=[v.mean() if len(v)>15 else nan,v.mean()/v.std()*len(v)**.5 if len(v)>15 else nan]
    return R+[len(v)]
FK=os.environ.get('FAKE');D=pd.concat([pd.read_csv(f'results/seeds{s}.csv').assign(set=s or 'P') for s in('','B')]).reset_index(drop=True) if not FK else pd.concat([pd.read_csv(f'/tmp/claude-0/s/676557179081/scratchpad/sel{s}.csv').assign(set=s or 'P') for s in('','B')]).reset_index(drop=True).assign(side=lambda d:d.side.map({1:'買い',-1:'売り'}))
for i,s in D.iterrows():
    r=test(s.feature,s.context,PAIRS.index(s.pair),s.hold,1 if s.side=='買い' else -1);O.append(r or [nan]*7)
D[['m02','t02','m13','t13','mold','told','nold']]=O;D.to_csv('results/seeds_checked.csv' if not FK else '/tmp/claude-0/s/676557179081/scratchpad/sel_old.csv',index=False);k=D.told.notna();print(len(D),'seeds; checkable',k.sum());
for s in 'PB':g=D[k&(D.set==s)];print(s,len(g),'same side 2002-23: %.2f  mean %.3f  t>1: %d (chance %.0f) t>2: %d (chance %.1f)  t<-1: %d'%((g.mold>0).mean(),g.mold.mean(),(g.told>1).sum(),.159*len(g),(g.told>2).sum(),.023*len(g),(g.told<-1).sum()))
if not FK:pd.set_option('display.width',260);print(D[k].sort_values('told',ascending=False)['id set feature context hold side n_mo win_pips loss_pips win net24 net25 net26 t m02 t02 m13 t13 told'.split()].head(24).round(2).to_string(index=False))
