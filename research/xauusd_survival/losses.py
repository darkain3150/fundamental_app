"""Anatomy of losing trades (design period 2024-25).  usage: python losses.py DATA_DIR"""
import sys,warnings;warnings.filterwarnings('ignore')
import engine as E,logic_v2 as V,logic as G,swing as W,pandas as pd,numpy as np
SP=E.SP
def paths(M,t):
    """per trade: MFE/MAE in R while open, minutes to MFE, and what price did after a stop until the daily close"""
    last=pd.Series(np.arange(len(M.o))).groupby(M.dk).last().to_numpy();o=[]
    for f,x,D,sl,p in t[['f','x','D','sl','p']].to_numpy():
        f,x=int(f),int(x);e=min(last[M.dk[f]],M.at(M.dk[f],1410));fav=(M.h[f:x+1]-p if D>0 else p-M.l[f:x+1]-SP)/sl;adv=(p-M.l[f:x+1] if D>0 else M.h[f:x+1]+SP-p)/sl
        q=slice(min(x+1,e),e+1);aft=((M.h[q] if D>0 else -M.l[q]-SP)-D*p)/sl;deep=((-M.l[q] if D>0 else M.h[q]+SP)+D*p)/sl
        o.append((fav.max(),adv.max(),fav.argmax(),x-f,aft.max() if len(aft) else np.nan,deep.max() if len(deep) else np.nan))
    return pd.DataFrame(o,columns='mfe mae t_mfe mins after_best after_worst'.split(),index=t.index)
def state(M,s,C1,C4):
    t=pd.concat([s[c].assign(s=c) for c in 'ACDE'],ignore_index=True);X=W.context(M,t,C1,C4);f=t.f.astype(int).to_numpy();dk=M.dk[f];D=t.D.to_numpy();at=M.atr[dk]
    d0=M.at(dk,0);X['hour']=M.mod[f]/60;X['weekday']=M.ts.dt.dayofweek.to_numpy()[f]
    hi=np.array([M.h[a:b].max() if b>a else M.h[b] for a,b in zip(d0,f)]);lo=np.array([M.l[a:b].min() if b>a else M.l[b] for a,b in zip(d0,f)])
    X['range_used']=(hi-lo)/at;X['from_open']=D*(t.p.to_numpy()-M.D.o.to_numpy()[dk])/at
    X['run30']=D*(t.p.to_numpy()-M.o[np.maximum(f-30,0)])/at;X['run120']=D*(t.p.to_numpy()-M.o[np.maximum(f-120,0)])/at
    X['atr_chg']=at/pd.Series(M.atr).shift(10).to_numpy()[dk];X['prevday_dir']=D*np.sign(M.D.c-M.D.o).shift().to_numpy()[dk];X['prevday_range']=((M.D.h-M.D.l)/M.D.atr).shift().to_numpy()[dk]
    v=sum(np.sign(M.D.c.shift()-M.D.c.shift().rolling(k).mean()).fillna(0) for k in (3,5,10,20,50)).to_numpy();X['vote_strength']=np.abs(v[dk]);X['long']=D
    X['day_ext']=D*((M.D.c.shift()-M.D.c.shift().rolling(20).mean())/M.D.atr).to_numpy()[dk]
    return t,X
if __name__=='__main__':
    R=sys.argv[1];pd.set_option('display.width',220);M=E.Mkt(E.load(R,'2024-01-01','2026-01-01'));s=V.signals(M);C1,C4=W.Ctx(M,60),W.Ctx(M,240)
    t,X=state(M,s,C1,C4);P=paths(M,t);t=pd.concat([t,P],axis=1);t['sl_hit']=t.R<=-1;t['win']=t.R>0
    L=t[t.sl_hit];g=L.groupby('s')
    print(pd.DataFrame(dict(n=t.groupby('s').size(),win=t.groupby('s').win.mean(),sl=t.groupby('s').sl_hit.mean(),mfe_med=g.mfe.median(),never_03=g.mfe.apply(lambda x:(x<.3).mean()),reached_05=g.mfe.apply(lambda x:(x>=.5).mean()),reached_1=g.mfe.apply(lambda x:(x>=1).mean()),within30m=g.mins.apply(lambda x:(x<=30).mean()),within2h=g.mins.apply(lambda x:(x<=120).mean()),back_to_entry=g.after_best.apply(lambda x:(x>=0).mean()),back_to_1R=g.after_best.apply(lambda x:(x>=1).mean()),went_2R_worse=g.after_worst.apply(lambda x:(x>=2).mean()))).round(2).to_string())
    print('winners MAE quantiles',t[t.win].groupby('s').mae.quantile([.5,.75,.9]).unstack().round(2).to_dict())
    h=np.minimum((t.ts.dt.year-2024)*2+(t.ts.dt.month>6),3);r=[]
    for c in X:
        x=X[c].astype(float)
        try:q=pd.qcut(x.rank(method='first') if x.nunique()>8 else x.rank(),3,labels=False,duplicates='drop')
        except Exception:continue
        z=t.groupby(q);w=z.win.mean();a=z.R.mean();k=w.index.max();A,B=t.R[q==k],t.R[q==0];tt=(A.mean()-B.mean())/(A.var()/len(A)+B.var()/len(B))**.5
        hs=sum(np.sign(t.R[(q==k)&(h==i)].mean()-t.R[(q==0)&(h==i)].mean())==np.sign(tt) for i in range(4));ps=sum(np.sign(t.R[(q==k)&(t.s==i)].mean()-t.R[(q==0)&(t.s==i)].mean())==np.sign(tt) for i in 'ACDE')
        r.append((c,x[q==0].median(),x[q==k].median(),w[0],w.get(1,np.nan),w[k],a[0],a.get(1,np.nan),a[k],tt,hs,ps))
    print(pd.DataFrame(r,columns='feature lowval highval win_lo win_mid win_hi R_lo R_mid R_hi t halves strat'.split()).sort_values('t',key=abs,ascending=False).head(20).round(2).to_string())
    t['day']=M.dk[t.f.astype(int)];n=t.groupby('day').agg(k=('R','size'),sl=('sl_hit','sum'),R=('R','sum'));print('days with all of >=2 trades stopped:',((n.k>=2)&(n.sl==n.k)).sum(),'of',len(n),'| R lost there',n.R[(n.k>=2)&(n.sl==n.k)].sum().round(0),'| total SL R',t.R[t.sl_hit].sum().round(0))
    o=t.sort_values('f');pr=[];
    for i,z in o.groupby('day'):
        q=z.f.to_numpy();pr+= [((z.x<f)&z.sl_hit).any() for f in q]
    o['after_loss']=pr;print(o.groupby('after_loss').agg(n=('R','size'),win=('win','mean'),R=('R','mean')).round(3).to_string())
