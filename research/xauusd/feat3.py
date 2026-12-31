"""T017 月・前週・銀とドル円の当日・当日の押しの深さ・売買の偏りの状態量。その足の確定時点で分かる値だけ。"""
from feat2 import *
def feats3(A,F,X):
    t=F['t'];n=len(t);o,h,l,c,v,a,da=[F[k] for k in('o','h','l','c','v','a','da')];day=pd.DatetimeIndex(F['day']);D=A.D;m=F['m'];Y={}
    al=lambda x:np.asarray(pd.Series(x).reindex(day).values,float);G=lambda x:pd.Series(np.asarray(x,float)).groupby(day.values);s=lambda x,i=1:al(pd.Series(x).reindex(D.index).shift(i))
    mo=day.to_period('M').values;W=lambda y,k:pd.Series(np.asarray(y,float)).groupby(k)
    Y['mo']=W(o,mo).transform('first').values;Y['mH'],Y['mL']=W(h,mo).cummax().values,W(l,mo).cummin().values;Y['mpos']=(c-Y['mL'])/np.maximum(Y['mH']-Y['mL'],.01);tp=(h+l+c)/3;Y['mvw']=(W(tp*v,mo).cumsum()/W(v,mo).cumsum()).values
    dm=pd.Series(1,D.index).groupby(D.index.to_period('M')).cumsum();Y['mdd']=al(dm);Q=D.groupby(D.index.to_period('M')).agg(h=('h','max'),l=('l','min'),c=('c','last'));pm=pd.PeriodIndex(mo);
    for k in 'hlc': Y['pm'+k]=Q[k].shift().reindex(pm).values.astype(float)
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D'));dw=D.index-pd.to_timedelta(D.index.dayofweek,unit='D');Z=D.groupby(dw).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'));f=lambda x:x.shift().reindex(wk).values.astype(float)
    Y['pwb']=f(Z.c-Z.o)/da;Y['pwk']=f((Z.c-Z.l)/(Z.h-Z.l))
    for k in('ag','jp'):
        x=F[k];g=G(x);H,L_=g.cummax().values,g.cummin().values;Y[k+'p']=(x-L_)/np.maximum(H-L_,1e-9);op=g.transform('first').values;r=pd.Series(x).groupby(day.values).agg(['max','min','last']);sd=((r['max']-r['min'])/r['last']).rolling(20).mean().shift();Y[k+'d']=(x/op-1)/pd.Series(sd).reindex(day).values
        nb=F['nb'].astype(float);Y[k+'th']=(nb-G(np.where(x>=H-1e-12,nb,np.nan)).ffill().values)/4;Y[k+'tl']=(nb-G(np.where(x<=L_+1e-12,nb,np.nan)).ffill().values)/4
        Y[k+'r1']=pd.Series(r['last'].pct_change().shift()/sd).reindex(day).values
    gv=pd.to_numeric(pd.read_csv(S+'gvz_t.csv',index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();u=pd.Series(gv.values,gv.index+pd.offsets.BDay(2));u=u[~u.index.duplicated(keep='last')].reindex(D.index,method='ffill',tolerance=pd.Timedelta('4D'));rg=(D.h-D.l)/D.c.shift()*100;Y['iv']=al(u/252**.5/rg.rolling(20).mean().shift())
    # 当日の押しと戻りの深さ
    dH,dL=X['dH'],X['dL'];Y['pull']=G((dH-l)/a).cummax().values;Y['bnc']=G((h-dL)/a).cummax().values;Y['dr']=(c-F['do'])/da;Y['upx'],Y['dnx']=(dH-F['do'])/da,(F['do']-dL)/da
    Y['tw']=G(c).cumsum().values/(F['nb']+1);Y['vws']=(F['vw']-P(F['vw'],8))/a
    k=G(v).cummax().values;isx=v>=k;Y['vpx']=G(np.where(isx,tp,np.nan)).ffill().values;Y['vpA']=(F['nb']-G(np.where(isx,F['nb'],np.nan)).ffill().values)/4
    for nm,q in(('ph',F['ph']),('pl',F['pl'])): Y['x'+nm]=G((c>q)!=(P(c)>q)).cumsum().values
    # 市場時間ごとの値幅と売買の量(過去20日比)
    for nm,x0,x1 in(('a',180,540),('e',600,900)):
        k=(m>=x0)&(m<x1);dd=pd.DataFrame(dict(d=day.values[k],h=h[k],l=l[k],v=v[k])).groupby('d').agg(h=('h','max'),l=('l','min'),v=('v','sum'));vr=(dd.v/dd.v.rolling(20,min_periods=10).mean().shift());z=m>=x1-TF
        Y[nm+'rg']=np.where(z,(dd.h-dd.l).reindex(day).values/da,np.nan);Y[nm+'vo']=np.where(z,vr.reindex(day).values,np.nan)
    b=(D.c-D.o);dv=pd.Series(v).groupby(day.values).sum().reindex(D.index);Y['uv5']=s((dv*(b>0)).rolling(5).sum()/dv.rolling(5).sum());Y['b5']=s((D.c-D.c.shift(5))/D.atr)
    run=lambda q:q.astype(int).groupby((~q).cumsum()).cumsum();Y['hlc']=s(run(D.l>D.l.shift()));Y['lhc']=s(run(D.h<D.h.shift()));Y['uwd']=s((D.h-np.maximum(D.o,D.c))/(D.h-D.l));Y['lwd']=s((np.minimum(D.o,D.c)-D.l)/(D.h-D.l));Y['ins']=s(((D.h<D.h.shift())&(D.l>D.l.shift())).astype(float));Y['out']=s(((D.h>D.h.shift())&(D.l<D.l.shift())).astype(float));Y['pdv']=s(dv/dv.rolling(20).mean().shift())
    hr=pd.Series(c).groupby(day.values);Y['plh']=s(pd.Series((hr.last()-hr.apply(lambda x:x.iloc[-min(5,len(x))])).values,index=D.index[-len(hr):] if len(hr)==len(D) else pd.DatetimeIndex(sorted(set(day))))/D.atr)
    return Y
