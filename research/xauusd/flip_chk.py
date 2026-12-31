"""T040 入れ替えの寄与を分ける。後から分けた分なので候補にしない(R33)。
単独=入れ替え条件が新しく成り立った足で、最初の建玉と関係なく同じ損切り・決済で建てる。ずらし=最初の合図を同じ時刻の別の日へずらした11通りで、同じ手順(理由を見て入れ替え)を動かす。"""
from box17 import *
M=prep17(Free());L=Life(M);f=lambda e:np.asarray(np.broadcast_to(ev(e,M.G),M.n),float).copy();b0=np.nan_to_num;DS=M.ds;Z=np.zeros((K+1,M.n),bool)
def stand(x):
    A=lambda e:np.array([L.e(e,k) for k in range(K+1)]);en=(b0(f(x[8]))>0)&~(b0(f(x[11]))>0);en=en&~(b0(P(en))>0)&M.ok
    T,D,_=simf(*M.raw[:4],M.raw[4],M.i0,L.dy,np.flatnonzero(en),f(x[10]),A(x[11]),Z,Z,np.full((K+1,M.n),np.nan),Z,-1 if x[0]=='B' else 1,M.dm,len(DS),M.no,0,0);return np.array(T,float).reshape(-1,7),D
key=pd.DatetimeIndex(M.b.F['day']);hm=np.asarray(M.G['ny'],float);days=pd.factorize(key)[0];pos={(d,m):i for i,(d,m) in enumerate(zip(days,hm))}
def shifted(x,k):
    en=b0(f(x[4]))>0;en=en&~(b0(P(en))>0)&M.ok;sg=np.array(sorted({pos[days[i]+k,hm[i]] for i in np.flatnonzero(en) if (days[i]+k,hm[i]) in pos}));sg=sg[M.ok[sg]] if len(sg) else sg
    c0=f('c');s0=f(x[5]);dist=pd.Series(np.abs(c0-s0)/f('a'),index=np.arange(M.n));sd=np.full(M.n,np.nan);d=1 if x[0]=='B' else -1;md=np.nanmedian(dist[np.flatnonzero(en)]);sd[sg]=c0[sg]-d*md*f('a')[sg]   # 損切り幅は元の合図の中央(1時間の値幅に対する比)
    A=lambda e:np.array([L.e(e,j) for j in range(K+1)])
    T,D,D2=simf(*M.raw[:4],M.raw[4],M.i0,L.dy,sg,sd,A(x[6]),A(x[7]),A(x[8]),np.array([np.asarray(np.broadcast_to(ev(x[10],s),M.n),float) for s in L.G]),A(x[11]),d,M.dm,len(DS),M.no,1,0);return np.array(T,float).reshape(-1,7),D2
from concurrent.futures import ThreadPoolExecutor
SH=[-23,-17,-13,-9,-6,-4,5,8,11,16,21];mon=lambda D:pd.Series(D,DS).groupby(DS.to_period('M')).sum()
for sd,nm in(('S','売りの失敗→買い'),('B','買いの失敗→売り')):
    X=[x for x in L17 if x[0]==sd];a=np.zeros(len(DS));b=a.copy();na=nb=0;SD={k:a.copy() for k in SH};SN={k:0 for k in SH}
    for x in X:
        r,_,_,D2=go(L,x,1);t,D=stand(x);n=int((r[:,6]==1).sum());a+=D2;b+=D;na+=n;nb+=len(t);print(nm,x[2][:16],'入れ替え',n,round(D2.sum(),1),'単独',len(t),round(D.sum(),1))
        for k in SH: q,D=shifted(x,k);SD[k]+=D;SN[k]+=int((q[:,6]==1).sum())
    y=lambda D:pd.Series(D,DS).groupby(DS.year).sum().round(1).tolist();sh=lambda D:round(why.brief(why.norm_(pd.Series(D,DS)).loc['2023-07-01':])['シャープ'],2)
    print(nm,'入れ替え',na,y(a),'1回',round(a.sum()/na,3),'シャープ',sh(a),'| 単独',nb,y(b),'1回',round(b.sum()/nb,3),'シャープ',sh(b))
    v=[round(SD[k].sum()/max(SN[k],1),3) for k in SH];print('  ずらし11通り 1回あたり',v,'合計',[round(SD[k].sum(),1) for k in SH],'回数',list(SN.values()),'シャープ',[sh(SD[k]) for k in SH],'1回あたりが実際以上',sum(q>=a.sum()/na for q in v))
    if sd=='S':
        ds,U=pickle.load(open(S+'box16.pkl','rb'));p=mon(a);q=pd.Series(U['B',0],ds).groupby(ds.to_period('M')).sum().reindex(p.index);l1,l2=p<0,q<0;print('  月',len(p),'買いの箱(T037)の負け月',l2.sum(),'入れ替え分の負け月',l1.sum(),'両方',(l1&l2).sum(),'無関係なら',round(l1.mean()*l2.mean()*len(p),1),'箱が負けた月の入れ替え分',round(p[l2].sum(),1))
