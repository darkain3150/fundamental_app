"""233巡目: 落とした10形を3版の部品と入れ替える。決めごとは TICK_RESULTS.md"""
import book209 as b9,numpy as np,pandas as pd
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import recent as r,base,r100,acct203 as C;from r64 import pnl
    NM=['案5','案12','案13','191ホ','192ヘ','194広','195失','196上','形60','形15'];G={S:r.G(S+'.npz') for S in'AB'}
    with ProcessPoolExecutor(3) as Q: Z=list(Q.map(b9.job,[(n,S) for n in NM+['案2'] for S in'AB']))
    def fold(y): y=y.copy();i=y.index+pd.to_timedelta(np.select([y.index.dayofweek==6,y.index.dayofweek==5],[1,2],0),unit='D');return y.groupby(i).sum()
    R=dict(A=('2021-10-01','2024-01-01'),B=('2024-01-01','2026-01-01'))
    dff,D,U,V,_=base.get();SL=r100.make(D);sd=lambda w:pnl(D['old'],w,dff,base.A0,base.A2,.0053,True).std();c=(1/sd(U['old']),1/sd(V['old']),1/sd(SL['old']));s=sd(c[0]*U['old']+c[1]*V['old']+c[2]*SL['old'])*252**.5
    a=np.load(C.F(1))['w']/2;o=np.load(C.W+'a203_old.npz');a0=pd.Series(o['w1'],index=o['k']).reindex(D['22']['ms']//300000).fillna(0).values/2
    def two(x22,xn): u=pnl(D['22'],x22,dff,'2021-10-01','2023-01-01',.0086,True);v=pnl(D['now'],xn,dff,'2023-01-01','2026-01-01',.0086,True);return fold(pd.concat([u,v]).groupby(level=0).sum())
    P={'流れ':two(c[1]*V['22']/s,c[1]*V['now']/s),'傾き':two(c[2]*SL['22']/s,c[2]*SL['now']/s),'案2':two(a0,a)};ix=P['流れ'].index[P['流れ'].index.dayofweek<5]
    Y={}
    for n,S,v in Z: Y[n,S]=fold(pd.Series(sum(np.asarray(x[0]) for f,x in v)/len(v),index=pd.to_datetime(G[S].ud,unit='D')))
    X={n:pd.concat([Y[n,'A'],Y[n,'B']]).groupby(level=0).sum().reindex(ix).fillna(0) for n in NM+['案2']};P={k:v.reindex(ix).fillna(0) for k,v in P.items()}
    import os;os.environ.get('P3_OUT') and np.savez(os.environ['P3_OUT'],d=ix.values.astype('datetime64[D]').astype(int),y=sum(P.values()).values);m={k:np.asarray((ix>=p)&(ix<q)) for k,(p,q) in R.items()};O=dict(A='B',B='A');sh=lambda y:float(y.mean()/y.std()*252**.5);print('案2 2つの計算の相関',[round(float(np.corrcoef(X['案2'][m[S]],P['案2'][m[S]])[0,1]),3) for S in'AB'],'日数',[int(m[S].sum()) for S in'AB'])
    base3=sum(P.values());print('3版',[round(sh(base3[m[S]]),2) for S in'AB'])
    px=pd.Series(D['now']['O'],index=pd.to_datetime(D['now']['ms'],unit='ms'));p22=pd.Series(D['22']['O'],index=pd.to_datetime(D['22']['ms'],unit='ms'));px=pd.concat([p22[(p22.index>='2021-10-01')&(p22.index<'2023-01-01')],px[(px.index>='2023-01-01')&(px.index<'2026-01-01')]]);dd=px.groupby(px.index.normalize()).first();dd=dd[dd.index.dayofweek<5];M=dd.index.to_period('M');e=(px.groupby(px.index.to_period('M')).last()-px.groupby(px.index.to_period('M')).first()).abs()/dd.diff().abs().groupby(M).sum();low=e.index[e<=e.quantile(1/3)];L=ix.to_period('M').isin(low)
    lv=lambda y:round(float(y[L].mean()/y.std()*252**.5),2);print('進まない月',len(low),'/',len(e),'その月の年率(3版・部品)',lv(base3),{k:lv(v) for k,v in P.items()})
    K=[]
    for n in NM:
        for how in('足す','流れ','傾き','案2'):
            d=[]
            for S in'AB':
                i,j=m[S],m[O[S]];tv=np.mean([P[k][j].std() for k in P]) if how=='足す' else P[how][j].std();y=X[n][i]/X[n][j].std()*tv;new=base3[i]+y-(0 if how=='足す' else P[how][i]);new=new*base3[i].std()/new.std();d.append((new-base3[i])/base3[i].std())
            q=pd.concat(d);K.append((n,how,round(sh(X[n][m['A']]),2),round(sh(X[n][m['B']]),2),round(float(d[0].mean()*252**.5),2),round(float(d[1].mean()*252**.5),2),round(float(q.mean()/q.std()*len(q)**.5),2),lv(X[n])))
    K=pd.DataFrame(K,columns='形 使い方 単独A 単独B 差A 差B ÷誤差 進まない月'.split());print('両側プラス',int(((K.差A>0)&(K.差B>0)).sum()),'/',len(K),'進む',int(((K.差A>0)&(K.差B>0)&(K['÷誤差']>=3)).sum()));print(K.sort_values('÷誤差',ascending=False).head(10).to_string(index=False));print(K.drop_duplicates('形')[['形','単独A','単独B','進まない月']].to_string(index=False))
