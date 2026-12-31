"""T016 既存の箱が使っていない状態量。すべて、その15分足の確定時点で分かる値だけ。"""
from feat import *
def feats2(A,F):
    d=A.d;t=F['t'];n=len(t);o,h,l,c,v,a,da=[F[k] for k in('o','h','l','c','v','a','da')];day=pd.DatetimeIndex(F['day']);D=A.D;al=lambda x:np.asarray(pd.Series(x).reindex(day).values,float);G=lambda x:pd.Series(np.asarray(x,float)).groupby(day.values);X={}
    # 前日・複数日の形
    q=pd.DataFrame(dict(d=d.srv.dt.normalize().values,m=A.m,c=A.c,h=A.h,l=A.l,o=A.o,v=d.v.values.astype(float)));q['pv']=(q.h+q.l+q.c)/3*q.v;g=q.groupby('d')
    vwd=g.pv.sum()/g.v.sum();hm=q.loc[g.h.idxmax()].set_index('d').m;lm=q.loc[g.l.idxmin()].set_index('d').m;n0=q[q.m>=930].groupby('d').o.first();n1=q[q.m>=1080].groupby('d').agg(h=('h','max'),l=('l','min'))
    q['bin']=np.round(q.c/ (.05*q.d.map(D.atr)));k=q.dropna().groupby(['d','bin']).size();poc=k.groupby(level=0).idxmax().map(lambda x:x[1])*.05*D.atr.reindex(k.index.levels[0])
    R=D.h-D.l;s=lambda x,i=1:al(pd.Series(x).reindex(D.index).shift(i));X|=dict(pclv=s((D.c-D.l)/R),pr=s(R/D.atr),pr2=s(R/D.atr,2),pb=s((D.c-D.o)/D.atr),pvw=s(vwd),pvw2=s(vwd,2),phm=s(hm),plm=s(lm),pny=s((D.c-n0)/D.atr),pam=s((n0-D.o)/D.atr),pnh=s(n1.h),pnl=s(n1.l),poc=s(poc))
    x=np.sign(D.c.diff()).fillna(0).values;z=np.zeros(len(x))
    for i in range(1,len(x)): z[i]=z[i-1]+x[i] if z[i-1]*x[i]>0 else x[i]
    X['dun']=s(pd.Series(z,D.index));X['dsh']=s(D.h.rolling(20).apply(lambda y:19-np.argmax(y),raw=True));X['dsl']=s(D.l.rolling(20).apply(lambda y:19-np.argmin(y),raw=True));X['nr7']=s((R<=R.rolling(7).min()).astype(float));X['gap']=(F['do']-F['pc'])/da
    X['mid2']=s((D.h.rolling(2).max()+D.l.rolling(2).min())/2);X['h3']=s(D.h.rolling(3).max());X['l3']=s(D.l.rolling(3).min())
    # 当日の時間の使い方
    dH,dL=G(h).cummax().values,G(l).cummin().values;X['dH'],X['dL']=dH,dL;nb=F['nb'].astype(float);nh=G(h).cummax().values>np.nan_to_num(F['dh'],nan=-1);nl=(dL<np.nan_to_num(F['dl'],nan=1e9))
    last=lambda b:G(np.where(b,nb,np.nan)).ffill().values;X['tdh'],X['tdl']=(nb-last(nh))/4,(nb-last(nl))/4;X['nnh'],X['nnl']=G(nh).cumsum().values,G(nl).cumsum().values
    ab=c>F['vw'];X['tav']=G(ab).cumsum().values/(nb+1);X['xv']=G((ab!=(P(ab)>0))&(nb>0)).cumsum().values;X['uv']=G(np.where(c>o,v,0)).cumsum().values/G(v).cumsum().values;X['use']=(dH-dL)/da;X['pos']=(c-dL)/np.maximum(dH-dL,.01)
    m=F['m'];at=lambda mm,y:G(np.where(m==mm,y,np.nan)).ffill().values;p9,p15=at(525,c),at(915,c);X['p9'],X['p15']=p9,p15;X['amv']=(p9-F['do'])/da;X['emv']=(p15-p9)/da
    X['tch']=G((h>F['dh']-.1*a)&(h<=F['dh']+.05*a)).cumsum().values;X['tcl']=G((l<F['dl']+.1*a)&(l>=F['dl']-.05*a)).cumsum().values
    # 足の中の1分の並び
    w=pd.DataFrame(dict(b=F['bar'],h=A.h,l=A.l,c=A.c,o=A.o,i=np.arange(len(A.o))));gb=w.groupby('b');X['mlf']=(gb.l.idxmin().values<gb.h.idxmax().values).astype(float);w['r']=w.h-w.l;X['jmp']=gb.r.max().values/F['rng'];w['u']=(w.c>w.o)*1.;X['mup']=w.groupby('b').u.mean().values
    # 停滞・重なり・ひげ・空白・大きな足
    st=np.zeros(n);H_,L_=h[0],l[0]
    for i in range(1,n):
        H1,L1=max(H_,h[i]),min(L_,l[i])
        if H1-L1<=1.1*a[i]: st[i]=st[i-1]+1;H_,L_=H1,L1
        else: H_,L_=h[i],l[i]
    X['stay']=st;ov=np.clip(np.minimum(h,P(h))-np.maximum(l,P(l)),0,None)/F['rng'];X['ovl']=rm(np.clip(ov,0,1),8);X['lws']=rm(F['lw']*F['rng'],8,'sum')/rm(F['rng'],8,'sum');X['uws']=rm(F['uw']*F['rng'],8,'sum')/rm(F['rng'],8,'sum');X['vd']=rm(F['rv'],8)
    ff=lambda b,y:pd.Series(np.where(b,y,np.nan)).ffill().values;ib=np.arange(n,dtype=float)
    gu=l>P(h,2)+.1*a;gd=h<P(l,2)-.1*a;X['gub'],X['gut'],X['guA']=ff(gu,P(h,2)),ff(gu,l),ib-ff(gu,ib);X['gdb'],X['gdt'],X['gdA']=ff(gd,h),ff(gd,P(l,2)),ib-ff(gd,ib)
    bg=F['rng']>.9*a;bu,bd=bg&(F['body']>.6*F['rng']),bg&(F['body']<-.6*F['rng']);X['buo'],X['buh'],X['buA']=ff(bu,o),ff(bu,h),ib-ff(bu,ib);X['bdo'],X['bdl'],X['bdA']=ff(bd,o),ff(bd,l),ib-ff(bd,ib)
    # 週
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D')).values;W=lambda y:pd.Series(y).groupby(wk);tp=(h+l+c)/3;X['wvw']=(W(tp*v).cumsum()/W(v).cumsum()).values;wh,wl=W(h).cummax().values,W(l).cummin().values;X['wH'],X['wL']=wh,wl;X['wpos']=(c-wl)/np.maximum(wh-wl,.01);X['wuse']=(wh-wl)/da
    X['rec']=(c-F['ll16'])/np.maximum(F['hh16']-F['ll16'],.01);X['agr']=F['ag16']-F['g16'];X['h12']=rm(h,12,'max');X['l12']=rm(l,12,'min');X['l24']=rm(l,24,'min');X['h24']=rm(h,24,'max')
    X['eff']=np.abs(c-P(c,8))/np.maximum(rm(v,8,'sum')/rm(v,96),1e-9)/a;X['effr']=X['eff']/rm(X['eff'],96)
    X['uvx']=np.where((F['body']>0)&(F['rv']>1.1),1.,0.)
    return X
