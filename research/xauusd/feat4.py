"""T018 1時間足で判断する箱の状態量(XAU_TF=60)。確定した足だけ。feat.py の値に足す分。"""
from feat import *
assert TF==60
def feats4(A,F):
    t=F['t'];n=len(t);o,h,l,c,v,a,da=[F[k] for k in('o','h','l','c','v','a','da')];day=pd.DatetimeIndex(F['day']);D=A.D;m=F['m'];X={}
    G=lambda x:pd.Series(np.asarray(x,float)).groupby(day.values);s=lambda x,i=1:np.asarray(pd.Series(x).reindex(D.index).shift(i).reindex(day).values,float);nb=F['nb'].astype(float);tp=(h+l+c)/3
    dH,dL=G(h).cummax().values,G(l).cummin().values;X['dH'],X['dL']=dH,dL;last=lambda b:G(np.where(b,nb,np.nan)).ffill().values;X['tdh'],X['tdl']=nb-last(h>=dH),nb-last(l<=dL);X['use'],X['pos'],X['dr']=(dH-dL)/da,(c-dL)/np.maximum(dH-dL,.01),(c-F['do'])/da
    R=D.h-D.l;X['pclv'],X['pb'],X['pr'],X['pr2']=s((D.c-D.l)/R),s((D.c-D.o)/D.atr),s(R/D.atr),s(R/D.atr,2);q=pd.DataFrame(dict(d=day.values,pv=tp*v,v=v)).groupby('d').sum();X['pvw'],X['pvw2']=s(q.pv/q.v),s(q.pv/q.v,2)
    X['h3'],X['l3']=s(D.h.rolling(3).max()),s(D.l.rolling(3).min());X['h5'],X['l5']=s(D.h.rolling(5).max()),s(D.l.rolling(5).min());X['m10'],X['m5']=s(D.c.rolling(10).mean()),s(D.c.rolling(5).mean());X['c5']=s((D.c-D.c.shift(5))/D.atr)
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D')).values;mo=day.to_period('M').values;W=lambda y,k:pd.Series(np.asarray(y,float)).groupby(k)
    for nm,k in(('w',wk),('mm',mo)): X[nm+'H'],X[nm+'L'],X[nm+'v']=W(h,k).cummax().values,W(l,k).cummin().values,(W(tp*v,k).cumsum()/W(v,k).cumsum()).values
    X['mo']=W(o,mo).transform('first').values
    b=np.sign(c-o);k0=lambda q:pd.Series(q.astype(int)).groupby((~pd.Series(q)).cumsum()).cumsum().values;X['hl'],X['lh_']=k0(l>P(l)),k0(h<P(h));X['hh_'],X['ll_']=k0(h>P(h)),k0(l<P(l));X['ab20'],X['be20']=k0(c>F['e20']),k0(c<F['e20']);X['ab50'],X['be50']=k0(c>F['e50']),k0(c<F['e50'])
    X['upv']=rm(np.where(b>0,v,0.),24,'sum')/rm(v,24,'sum');X['bodyr']=rm(np.abs(c-o),6,'sum')/rm(F['rng'],6,'sum');X['mxd']=rm(np.maximum(o-c,0),24,'max')/a;X['mxu']=rm(np.maximum(c-o,0),24,'max')/a
    X['eng']=((c>P(o))&(o<=P(c)+.05*a)&(P(c)<P(o))).astype(float);X['engd']=((c<P(o))&(o>=P(c)-.05*a)&(P(c)>P(o))).astype(float);X['insd']=((h<P(h))&(l>P(l))).astype(float)
    X['d24h'],X['d24l']=P(rm(h,24,'max')),P(rm(l,24,'min'));X['d120h'],X['d120l']=P(rm(h,120,'max')),P(rm(l,120,'min'));X['cmp']=rm(h-l,6)/rm(h-l,48);X['slp']=(F['e50']-P(F['e50'],12))/a;X['e100']=ema(c,100)
    X['ag24']=np.log(F['ag']/P(F['ag'],24));X['g24']=np.log(c/P(c,24));X['jp24']=np.log(F['jp']/P(F['jp'],24));sd=lambda x:x/rm(x,480,'std',300)
    for k in('ag24','g24','jp24'): X[k]=sd(X[k])
    return X
