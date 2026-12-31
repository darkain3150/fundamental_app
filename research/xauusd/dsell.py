"""T013 下降の場面での売り(買いの裏返しではなく、下げの理由から書く)。1分空けて入り、決済は構造の崩れ(直近の戻り高値の上抜け)か引け前。比較=同じ場面・同じ時刻に無条件で売る。"""
from eng import *
from events import events,blocked
A=Data('2025-12-31 23:59');D=A.D;t=pd.DatetimeIndex(A.t);TF=15
g=pd.DataFrame(dict(o=A.o,h=A.h,l=A.l,c=A.c,i=np.arange(len(A.o))),t).groupby(t.floor('15min')).agg(o=('o','first'),h=('h','max'),l=('l','min'),c=('c','last'),i1=('i','last'));T=g.index;day=T.normalize();m=(T.hour*60+T.minute).values
o,h,l,c=[g[k].values for k in 'ohlc'];al=lambda s:s.reindex(day).values;at=al(D.atr);C=D.c
sc={'日足20日平均の下':al((C<C.rolling(20).mean()).shift())==1,'20日平均が下向き':al((C.rolling(20).mean().diff(3)<0).shift())==1,'10日安値から2日以内':al(((D.l.rolling(2).min()<=D.l.rolling(10).min())).shift())==1,'20日高値から2ATR超の下げ':al(((D.h.rolling(20).max()-C)/D.atr>2).shift())==1,'前日が大幅安(0.8ATR)':al(((C.shift()-C)/D.atr>.8).shift())==1}
sc={k:np.asarray(v,bool) for k,v in sc.items()};sc['2つ以上が成立']=sum(v.astype(int) for v in sc.values())>=2;sc['場面を問わない']=np.ones(len(T),bool)
R_=lambda x,n,f:getattr(pd.Series(x).rolling(n),f)().values;P=lambda x,n=1:np.r_[np.full(n,np.nan),x[:-n]]
pl,ph,pc=al(D.l.shift()),al(D.h.shift()),al(C.shift());dh=pd.Series(h).groupby(day).cummax().values;dl=pd.Series(l).groupby(day).cummin().values;do=pd.Series(o).groupby(day).transform('first').values
lo8,hi8=P(R_(l,8,'min')),P(R_(h,8,'max'));em=pd.Series(c).ewm(span=20).mean().values
E={'戻りの失速(当日0.3ATR戻した後、2時間の安値を割る)':(c<lo8)&(P(R_(h,16,'max'))-P(R_(l,48,'min'))>.3*at)&(c<pc),
'支えの崩れ(前日安値を割り、15分で戻れない)':(c<pl)&(P(c)<pl)&(P(c,2)>=pl),
'買い手の諦め(欧州で前日終値を超えられず米国で当日安値)':(m>=930)&(m<1080)&(dh<pc+.2*at)&(l<=dl)&(c<do),
'投げの連鎖(1時間で0.5ATR落ち、戻りが2割以下)':(P(c,4)-c>.5*at)&(c-R_(l,4,'min')<.1*at),
'始値回復の失敗(下げて始まり始値の手前で反落)':(dl<do-.4*at)&(h>do-.1*at)&(c<do-.1*at)&(c<o)}
blk=blocked((T+pd.Timedelta('16min')).values,events());ok=(m>=540)&(m<1290)&~blk&np.isfinite(at)&(T>='2023-01-20');last=pd.Series(np.arange(len(A.t))).groupby(A.day).max().reindex(day).values
@njit(cache=True)
def sim(O,H,ei,sl,le,look):
    n=len(ei);p=np.zeros(n);x=np.zeros(n,np.int64)
    for k in range(n):
        i=ei[k];e=O[i]-.05;st=e+sl[k];j=i;tot=st
        while True:
            if j>=le[k]: px=O[j]+.35;break
            if H[j]+.3>=st: px=max(O[j]+.3,st)+.05;break
            if j-i>=look and (j-i)%15==0:
                hh=H[j-look]
                for q in range(j-look,j+1): hh=max(hh,H[q])
                if hh+.35<st: st=hh+.35
            j+=1
        p[k]=(e-px);x[k]=j
    return p,x
def go(sig,look):
    k=np.flatnonzero(sig&ok);dd=day[k];k=k[~pd.Index(dd).duplicated()];ei=g.i1.values[k]+2;le=last[k]-25;q=ei<le;k,ei,le=k[q],ei[q],le[q];sl=.6*at[k];p,x=sim(A.o,A.h,ei.astype(np.int64),sl,le.astype(np.int64),look);return p/sl,day[k].year.values,p,x-ei
rows=[];nT=0
for sn,s in sc.items():
    for en,e in E.items():
        f=np.nan_to_num(e).astype(bool);r,y,p,hd=go(s&f,120)
        # 無条件: 同じ日・同じ時刻の分布を保ち、場面の中の別の日で売る
        o_=[f'{r[y==z].mean():+.3f}(t{r[y==z].mean()/r[y==z].std()*(y==z).sum()**.5:+.1f} n{(y==z).sum()})' if (y==z).sum()>=15 else f'件数不足 n{(y==z).sum()}' for z in(2023,2024,2025)];w=p>0;print(f'{sn[:14]:14s} {en[:14]:14s}',' '.join(o_),f'| pips 勝{p[w].mean()*10:.0f} 負{p[~w].mean()*10:.0f} 勝率{w.mean()*100:.0f}% 保有{np.mean(hd)/60:.1f}h')
    b=[go(s&(m==z),120) for z in range(540,1290,60)];r=np.concatenate([x[0] for x in b]);y=np.concatenate([x[1] for x in b]);print(f'{sn[:14]:14s} 【無条件の売り】 ',' '.join(f'{r[y==z].mean():+.3f}' for z in(2023,2024,2025)))
