"""T045の点検: SL×TPの表で後から見つけたTP20$が、売り買い・偽のレベル・遅れ・口座で残るか"""
from user_fr import *
for S_ in(3.,8.):
    a=dict(S=S_,X=20.);T,D,_=run(**a);line(f'SL{S_:.0f} TP20',T,D)
    for m_,s in(('買い',1),('売り',-1)): x=T[T.側==s].reset_index(drop=True);line('  '+m_,x,np.bincount(dm[x.k],x.損益/x.R,ND))
    for nm,b in {'1分遅れ':dict(delay=1),'越えていたら成行':dict(mkt=True),'トレンド判定なし':dict(trend=False),'距離3$':dict(dist=3.),'距離10$':dict(dist=10.),'N=10日':dict(N=10)}.items(): say('  '+nm,**a,**b)
    for s,m_ in((1,'買い'),(-1,'売り')):
        z=lambda sh:(lambda x:round(float((x.損益/x.R).mean()),3))((lambda T:T[T.側==s])(run(**a,shift=sh)[0]));print('  偽のレベル',m_,'実際',z(0.),'内1.5/1/0.5・外0.5/1/1.5ATR',[z(k) for k in(-1.5,-1.,-.5,.5,1.,1.5)])
    print('  判定',why.brief(why.norm_(pd.Series(D,DS)).loc['2023-07-01':]))
    for m_,r in(('1%',.01),('0.5%',.005)): m,Lz,p,dd_,wd_,wy,k,cl=account(T,r,0.);print('  口座',m_,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'2%達成',int((m>=.02).sum()),'/',len(m),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1))
