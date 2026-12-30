"""FUNDAMENTAL layer on 27 years of official daily data. Score per currency -> dollar-neutral, equal-risk book. Decide after the fix of day t, trade at the fix of t+1. Real interest difference, minus 1.5%/yr broker markup on the notional, spread 1bp per notional traded.
Select on <=2023 only, confirm on 2024-01..2026-09."""
import numpy as np,pandas as pd;from ext import load,C8
L,o=load();r=L.diff();V=r.rolling(60,min_periods=40).std();ix=L.index;R3=o['r3'].reindex(columns=C8);Y2=o['y2'].reindex(columns=C8);Y10=o['y10'].reindex(columns=C8);mk=o['mk'];z=lambda x:x.sub(x.mean(axis=1),axis=0).div(x.std(axis=1)+1e-12,axis=0);z0=lambda x:x.sub(x.mean(axis=1),axis=0)
yy=Y2.copy();yy[['AUD','CHF','GBP','NZD']]=Y10[['AUD','CHF','GBP','NZD']]   # one maturity per currency, no splice
vx=mk.vix;calm=(vx<vx.rolling(250).median());vz=np.log(vx/vx.rolling(60).mean());m=lambda k:(L-L.shift(k))/(V*k**.5);ones=lambda s:pd.DataFrame({c:s for c in C8});B=dict(zip(C8,(0,-.2,.2,1,-1,.6,-1,.8)));beta=pd.DataFrame({c:pd.Series(B[c],ix) for c in C8});com=pd.Series({'AUD':1,'CAD':1,'NZD':.7,'JPY':-1,'EUR':-.5,'CHF':-.3,'USD':0,'GBP':0}).reindex(C8)
dy=lambda Y,k:(Y-Y.shift(k));eq=lambda k:np.log(mk.ndx/mk.ndx.shift(k));cl,ca=[x.reindex(columns=C8) for x in(o['cot_lev_money'],o['cot_asset_mgr'])];pct=lambda x,k=750:(x-x.rolling(k,min_periods=250).mean())/x.rolling(k,min_periods=250).std();me=pd.Series(ix,ix).dt.to_period('M');left=pd.Series(ix,ix).groupby(me).transform(lambda s:np.arange(len(s))[::-1]);p250=L-L.rolling(1250,min_periods=750).mean()
def resid(k):
    "part of the k-day move not explained by the change of the 2/10y gap"
    a,b=z0(L-L.shift(k)),z0(dy(Y10,k));be=(a*b).rolling(500,min_periods=250).sum().sum(axis=1)/(b*b).rolling(500,min_periods=250).sum().sum(axis=1);return a.sub(b.mul(be.shift(1),axis=0))/(V*k**.5)
H={ # frame: {name: score}
'carry':{'3m rate':z(R3),'3m rate / volatility':z0(R3)/V,'10y yield':z(Y10),'real slope 10y-3m':z(Y10-R3),'carry only when VIX is calm':z(R3).mul(calm,axis=0),'carry, turned round when VIX jumps':z(R3).mul(np.sign(.1-vz),axis=0)},
'policy repricing':{f'2y gap change {k}d':z0(dy(yy,k)) for k in(5,20,60,120)}|{'10y gap change 20d':z0(dy(Y10,20)),'3m gap change 120d':z0(dy(R3,120)),'curve steepening 60d':z0(dy(Y10-R3,60))},
'price not yet caught up':{f'yield-explained gap closes {k}d':-resid(k) for k in(5,20,60)}|{'yields up, currency not':z(dy(yy,20))-z(m(20))},
'trend':{f'momentum {k}d':m(k) for k in(20,60,120,250)}|{'momentum agrees with yields':m(60).where(np.sign(z0(m(60)))==np.sign(z0(dy(yy,60))),0)},
'overreaction':{f'reversal {k}d':-m(k) for k in(1,5)}|{'reversal 5d only when VIX jumped':(-m(5)).mul((vz>.15)*1.,axis=0),'reversal 5d if yields did not move':-m(5).where(z0(dy(yy,5)).abs()<.05,0)},
'fair value':{'5y value':-p250,'value once trend turned':(-p250).where(np.sign(z0(-p250))==np.sign(z0(m(60))),0)},
'positioning':{'funds: follow level':cl,'funds: crowded reverts':-pct(cl),'funds: follow 4w change':cl-cl.shift(20),'managers: follow 4w change':ca-ca.shift(20),'managers: crowded reverts':-pct(ca),'funds against managers':pct(ca)-pct(cl)},
'risk mood':{'VIX jump -> havens':beta.mul(-vz,axis=0),'VIX jump -> buy risk back':beta.mul(vz,axis=0),'stocks 20d -> risk currencies':beta.mul(eq(20),axis=0),'stocks 1d late reaction':beta.mul(eq(1),axis=0)},
'terms of trade':{'oil 20d':pd.DataFrame(np.outer(np.log(mk.oil/mk.oil.shift(20)),[0,-.5,0,0,-1,1,0,0]),ix,C8),'metals 60d':pd.DataFrame(np.outer(np.log(mk.cop/mk.cop.shift(60))+np.log(mk.iron/mk.iron.shift(60)),com),ix,C8)},
'forced flows':{'month end: hedge rebalancing after US rally':pd.DataFrame(np.outer(np.where(left<3,eq(15),0),[-1]+[1/7]*7),ix,C8)}}
def book(s,hl=3):
    w=z0(s.where(L.notna()&s.notna())).div(V).fillna(0);w=z0(w);w=w.ewm(halflife=hl).mean();e=(w*r).sum(axis=1);cov=np.sqrt(((w.to_numpy()[:,:,None]*w.to_numpy()[:,None,:])*COV).sum((1,2)));w=w.div(np.where(cov>1e-12,cov,np.nan),axis=0).fillna(0)*.01/1.;return w.clip(-20,20)
rr=r.fillna(0).to_numpy();COV=np.stack([pd.DataFrame(rr[:,i:i+1]*rr).ewm(halflife=40).mean().to_numpy() for i in range(8)],1)
def pnl(w,mark=.015,sp=1e-4):
    h=w.shift(2);g=(h*r).sum(axis=1);car=(h*z0(R3.ffill()).fillna(0)/100/252).sum(axis=1);n=h.abs().sum(axis=1)/2;t=h.diff().abs().sum(axis=1)/2;return g+car-n*mark/252-t*sp,g+car
P=[('1999-01-01','2012-12-31'),('2013-01-01','2023-12-31'),('2024-01-01','2025-12-31'),('2026-01-01','2026-09-30')];sh=lambda x:x.mean()/(x.std()+1e-12)*252**.5
if __name__=='__main__':
    out=[];W={}
    for f,d in H.items():
        for n,s in d.items():
            w=book(s);p,g=pnl(w);W[n]=p;out.append([f,n]+[round(sh(p[a:b]),2) for a,b in P]+[round(sh(g[:'2023-12-31']),2),round(w.diff().abs().sum(axis=1).mean()*126,0)])
    T=pd.DataFrame(out,columns=['frame','view','99-12','13-23','24-25','26','gross<=23','turn/yr']);pd.set_option('display.width',200);print(T.sort_values('13-23',ascending=False).to_string(index=False));X=pd.DataFrame(W);X.to_pickle('/tmp/claude-0/s/676557179081/scratchpad/lf27.pkl')
    tr=X[:'2023-12-31'];t=tr.mean()/tr.std()*252**.5;print('rank corr of views <=2023 vs 2024-26:',round(t.corr(X['2024':].mean()/X['2024':].std(),method='spearman'),2));k=t[t>.2].index
    for nm,c in(('all views',X.columns),('positive <=2023',k)):q=(X[c]/tr[c].std()).mean(axis=1);print(nm,len(c),[round(sh(q[a:b]),2) for a,b in P])
