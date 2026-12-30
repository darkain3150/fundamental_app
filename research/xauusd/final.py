from port import *
def streak(x):
    b=w=cb=cw=0
    for p in x:
        if p>0: cb+=1;cw=0
        else: cw+=1;cb=0
        b=max(b,cb);w=max(w,cw)
    return b,w
def rep(A,r,a,b,nm):
    T=r['T'].copy();T['t']=A.t[T.i];T['xt']=A.t[T.x];T=T[(T.t>=np.datetime64(a))&(T.t<=np.datetime64(b+'T23:59'))].sort_values('x');m=r['m'];m=m[[a[:7]<=x<=b[:7] for x in m.index]]
    T['pips']=T.usd/.1;W=T[T.pnl>0];L=T[T.pnl<=0];hold=(T.xt-T.t).dt.total_seconds()/3600;B=T[T.d>0];Z=T[T.d<0]
    s=pd.Series(r['q'][1:],index=pd.DatetimeIndex(A.t[1:]));d=s.resample('1D').last().dropna();dr=d.diff().fillna(d.iloc[0]-INIT)/INIT;dr=dr[a:b]
    acts=pd.Series(np.sort(np.r_[T.t.values,T.xt.values]));wk,lk=streak(T.pnl)
    # DD in window from equity incl. withdrawals added back, minute close
    v=s[a:b+' 23:59']; 
    print(f'== {nm} {a[:7]}..{b[:7]} months{len(m)}');o={
    '月間平均取引数':round(len(T)/len(m),1),'勝率buy%':round(100*(B.pnl>0).mean(),1),'勝率sell%':round(100*(Z.pnl>0).mean(),1),'n buy/sell':(len(B),len(Z)),
    '平均pips w/l':(round(W.pips.mean(),1),round(L.pips.mean(),1)),'最大pips w/l':(round(W.pips.max(),1),round(L.pips.min(),1)),
    '平均PnL w/l':(int(W.pnl.mean()),int(L.pnl.mean())),'最大PnL w/l':(int(W.pnl.max()),int(L.pnl.min())),'平均保有h':round(hold.mean(),1),'中央保有h':round(hold.median(),1),
    '最大連勝/連敗':(wk,lk),'PF':round(W.pnl.sum()/-L.pnl.sum(),2),'Sharpe':round(dr.mean()/dr.std()*252**.5,2),'総損益':int(T.pnl.sum()),
    '月平均%':round(m.mean()*100,2),'月最小%':round(m.min()*100,2),'2%達成':f'{(m>=.02).sum()}/{len(m)}','同一分内決済の数量比%':round(100*T.lots[T.i==T.x].sum()/T.lots.sum(),2),'最大無取引日数':round(acts.diff().dt.total_seconds().max()/86400,1),
    'コスト2倍時PF':(lambda p:round(p[p>0].sum()/-p[p<=0].sum(),2))(T.pnl-.4*JPY*T.lots),'要素別損益':T.groupby('s').pnl.sum().astype(int).rename(lambda i:NM[i]).to_dict()}
    for k,x in o.items(): print('  ',k,x)
    return m
if __name__=='__main__':
    C=dict(A=dict(risk=(.005,.005,.005,0,0),lock=0.),B=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021))
    A=Data('2026-10-31 23:59');e=signals(A)
    print('raw signals');[st(A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi),s) for s,q in e.groupby('s')]
    X=Data('2026-10-31 23:59','2025-11-15');ex=signals(X);ex=ex[X.t[ex.ei]>=np.datetime64('2026-01-01')]
    for n,p in C.items():
        r=go(A,e,dlim=.03,tlim=.065,**p); line(r,n+' full 46m'); print('  maxopen',r['maxopen'],'maxlots',r['maxlots'],'notional@100oz/lot x eq ~',round(r['maxlots']*A.c.max()*100*150/1e7,1),'出金',int(r['wd']))
        m=rep(A,r,'2023-01-01','2026-10-31',n);print((m*100).round(2).to_dict());rep(A,r,'2023-01-01','2025-12-31',n)
        r2=go(X,ex,dlim=.03,tlim=.065,**p);line(r2,n+' 2026 fresh start');print('  maxopen',r2['maxopen'],'maxlots',r2['maxlots']);m=rep(X,r2,'2026-01-01','2026-10-31',n+'(2026 fresh)');print((m*100).round(2).to_dict())
        for sw in (.25,.5,1.): line(go(A,e,dlim=.03,tlim=.065,swap=sw,**p),f'{n} swap -{sw}$/oz/day')
