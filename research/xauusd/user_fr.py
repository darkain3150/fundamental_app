"""T045 ユーザー提示のマーキング用ツールの提案を、機械的に全部発注した場合。 --count は損益を見ない。
指定: H1のEMA9/20/200でトレンド。上昇ならフラクタル高値、下降なら安値。到達後の最初のM5終値で、1時間前の価格が距離より離れていれば、レベルの外にストップ注文、SL・TP1はポイント数、有効期限あり。
主の値(損益を見る前に決めた。指定なし): N=5日、距離5$、注文はレベルの0.5$外、SL5$、TP1 7$、期限60分。フラクタルは左右2本(計5本、2本後に確定)。一度触れたレベルは使わない。注文か建玉がある間は次を出さない。足すのは R14 と N16 だけ。
約定: 買いはAsk(Bid+0.3)が注文値に届いた分、売りはBid。滑り0.05。同じ1分でSLとTPの両方に届いたらSL。"""
from user_ch import *
Q=BR['1時間'];E={k:Q.c.ewm(span=k,adjust=False).mean() for k in(9,20,200)};rdy=np.arange(len(Q))>=200
TR_=np.where(rdy&(E[9]>E[20])&(Q.c>E[200]),1,np.where(rdy&(E[9]<E[20])&(Q.c<E[200]),-1,0));NX=Q.nx.values
pc=Q.c.shift();AT=(np.maximum(Q.h,pc)-np.minimum(Q.l,pc)).rolling(14).mean().values
k5=t.floor('5min');cut5=np.r_[0,np.flatnonzero(k5[1:]!=k5[:-1])+1];nx5=np.r_[cut5[1:],n];m5=np.repeat(np.arange(len(cut5)),nx5-cut5);ts=t.values.astype('datetime64[m]').astype(np.int64)
def fr(g):
    x=(Q.h if g>0 else -Q.l).values;j=np.arange(2,len(x)-2);j=j[(x[j]>x[j-1])&(x[j]>x[j-2])&(x[j]>x[j+1])&(x[j]>x[j+2])];return g*x[j],NX[j+2],AT[j+2]
FR={g:fr(g) for g in(1,-1)}
@njit(cache=True)
def touch(h,l,c,ts,L,st,g,N):
    r=np.full(len(L),-1)
    for i in range(len(L)):
        k=st[i]
        if k<1 or k>=len(h) or g*(L[i]-c[k-1])<=0: continue
        e=ts[k]+N*1440
        while k<len(h) and ts[k]<=e:
            if (h[k]>=L[i] if g>0 else l[k]<=L[i]): r[i]=k;break
            k+=1
    return r
def sig(N=5,dist=5.,trend=True,shift=0.,atr=False):
    P=[]
    for g in(1,-1):
        L,s,A=FR[g];L=L+shift*g*np.nan_to_num(A);tc=touch(h,l,c,ts,L,s,g,N);ok=tc>=0;L=L[ok];b=m5[tc[ok]];q=pd.DataFrame(dict(b=b,L=L*g)).groupby('b').L.min().reset_index();e=nx5[q.b.values];q['e']=e;q['g']=g;q['L']=q.L*g;P.append(q[e<n])
    q=pd.concat(P).sort_values(['e','g']).reset_index(drop=True);e=q.e.values;j=np.searchsorted(NX,e,side='right')-1;p1=np.searchsorted(ts,ts[e-1]-60,side='right')-1;q['A']=AT[np.maximum(j,0)];ok=(j>=0)&(p1>=0)
    if trend: ok&=TR_[np.maximum(j,0)]==q.g.values
    ok&=(q.g.values*(q.L.values-c[np.maximum(p1,0)]))>(dist*q.A.values if atr else dist)
    return q[ok&np.isfinite(q.A.values)]
@njit(cache=True)
def play(o,h,l,c,ei,g_,P,S,X,ex,ts,dm,nd,no,dl,sp,sl_,mkt):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(6)   # 提案/注文か建玉あり/停止で出せない/既に越えて出せない/期限切れ・停止で取消/約定
    for j in range(len(ei)):
        cn[0]+=1;i=ei[j]+dl;g=g_[j]
        if i<free: cn[1]+=1;continue
        if i>=n or no[i]: cn[2]+=1;continue
        if (o[i]+sp>=P[j] if g>0 else o[i]<=P[j]): 
            cn[3]+=1
            if not mkt: continue
            P[j]=o[i]+sp if g>0 else o[i]
        k=i;fill=False;e_=ts[i]+ex
        while k<n and ts[k]<e_ and not no[k]:
            if (h[k]+sp>=P[j] if g>0 else l[k]<=P[j]): fill=True;break
            k+=1
        if not fill: cn[4]+=1;free=k;continue
        cn[5]+=1;i=k;e=max(P[j],o[k]+sp)+sl_ if g>0 else min(P[j],o[k])-sl_;st=P[j]-g*S[j];tp=P[j]+g*X[j];R=S[j];mk=e;f=0. if g>0 else sp
        while True:
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=2.;break
            if k==n-1: x=c[k]+f;w=5.;break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=g*(c[k]+f-mk)/R
                mk=c[k]+f
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-mk)/R
        T.append((float(g),i,k,e,x,R,w));free=k+1
    return T,D,cn
def run(N=5,dist=5.,off=.5,S=5.,X=7.,ex=60,trend=True,shift=0.,atr=False,delay=0,sp=.3,sl_=.05,q=None,mkt=False):
    q=sig(N,dist,trend,shift,atr) if q is None else q;u_=q.A.values if atr else np.ones(len(q))
    T,D,cn=play(o,h,l,c,q.e.values.astype(np.int64),q.g.values.astype(np.int64),q.L.values+q.g.values*off*u_,S*u_,X*u_,ex,ts,dm,ND,no,delay,sp,sl_,mkt)
    T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
yr=DS.year.values;Y=lambda D:[round(float(D[yr==z].sum()),1) for z in(2023,2024,2025)]
def say(nm,**a):
    T,D,_=run(**a);w=T.損益>0;print(f'{nm} | {len(T)}回 勝率{w.mean()*100:.1f}% 1回平均pips{T.損益.mean()*10:.1f} PF{T.損益[w].sum()/-T.損益[~w].sum():.2f} 年別R{Y(D)} 計{D.sum():.1f}')
ATR_=dict(dist=1.,off=.1,S=1.,X=1.4,atr=True)
if __name__=='__main__':
    if '--count' in sys.argv:
        print('フラクタル 高/安',len(FR[1][0]),len(FR[-1][0]),'トレンド 上/下/不明%',[round((TR_[200:]==z).mean()*100,1) for z in(1,-1,0)])
        for nm,a in {'主の値':{},'ATR割合':ATR_}.items():
            T,D,cn=run(**a);d=T.k-T.i;print(nm,'提案/注文か建玉あり/停止/既に越えた/取消/約定',cn.astype(int).tolist(),'期間内',len(T),T.groupby(t[T.i].year).size().tolist(),'買/売',int((T.側>0).sum()),int((T.側<0).sum()),'保有中央分',d.median(),'最長h',round(d.max()/60,1),'1分以内で終わる',int((d==0).sum()),'日またぎ%',round((dm[T.i]!=dm[T.k]).mean()*100,1))
        for d_ in(0,3,5,10): print('距離',d_,'提案',len(sig(dist=d_)),'トレンド判定なし',len(sig(dist=d_,trend=False)))
        sys.exit()
    for nm,a in {'主の値':{},'ATR割合(距離1・外0.1・SL1・TP1.4)':ATR_}.items():
        T,D,_=run(**a);line(nm,T,D);print('  決済 SL/TP1',[int((T.理由==z).sum()) for z in(1,2)],'最大勝/負pips',round(T.損益.max()*10),round(T.損益.min()*10),'1分以内で終わる%',round((T.k==T.i).mean()*100,1))
        for m_,s in(('買い',1),('売り',-1)): x=T[T.側==s].reset_index(drop=True);line('  '+m_,x,np.bincount(dm[x.k],x.損益/x.R,ND))
    for nm,a in {'費用0':dict(sp=0.,sl_=0.),'越えていたら成行':dict(mkt=True),'越えていたら成行 費用0':dict(mkt=True,sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'トレンド判定なし':dict(trend=False),'距離条件なし':dict(dist=0.),'距離3$':dict(dist=3.),'距離10$':dict(dist=10.),'距離20$':dict(dist=20.),'N=2日':dict(N=2),'N=10日':dict(N=10),'N=20日':dict(N=20),'期限15分':dict(ex=15),'期限240分':dict(ex=240),'注文 0.1$外':dict(off=.1),'注文 1$外':dict(off=1.),'注文 2$外':dict(off=2.)}.items(): say(nm,**a)
    for at in(False,True):
        b=ATR_ if at else {};q=sig(**({'dist':1.,'atr':True} if at else {}));W=[(S_,X_,*(lambda z:(len(z[0]),(z[0].理由==2).mean()*100,100*S_/(S_+X_),z[1].sum(),*Y(z[1])))(run(**{**b,'S':S_,'X':X_,'q':q}))) for S_ in((.5,1.,1.5,2.) if at else(3.,5.,8.,12.)) for X_ in((.7,1.4,2.,3.) if at else(4.,7.,10.,20.))]
        W=pd.DataFrame(W,columns='SL TP 回数 利確% 分岐% 計R y23 y24 y25'.split()).round(1);W.to_csv(f'user_fr_grid{"_atr" if at else ""}.csv',index=False);print('SL×TP','ATR割合' if at else '$','黒字',int((W.計R>0).sum()),'/16 3年とも黒字',int((W[['y23','y24','y25']]>0).all(axis=1).sum()));print(W.to_string(index=False))
    for nm,a in {'主の値':{},'ATR割合':ATR_}.items():
        for s,m_ in((1,'買い'),(-1,'売り')):
            z=lambda sh:(lambda x:round(float((x.損益/x.R).mean()),3))((lambda T:T[T.側==s])(run(**{**a,'shift':sh})[0]));print('偽のレベル',nm,m_,'1回あたりR 実際',z(0.),'±0.5/1/1.5ATRずらし',[z(k) for k in(-1.5,-1.,-.5,.5,1.,1.5)])
    for nm,a in {'主の値':{},'ATR割合':ATR_}.items():
        T=run(**a)[0]
        for m_,r in(('1%',.01),('0.5%',.005)): m,Lz,p,dd_,wd_,wy,k,cl=account(T,r,0.);print('口座',nm,m_,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1),'1日最大損失%',round(wd_*100,1),'lot中央',round(np.median(Lz),2))
    why.write('user_fr',[why.report(f'フラクタルの提案 {nm}',why.norm_(pd.Series(run(**a)[1],DS))) for nm,a in {'主の値':{},'ATR割合':ATR_}.items()],' user_fr.py。');run()[0].to_csv('user_fr_trades.csv',index=False)
