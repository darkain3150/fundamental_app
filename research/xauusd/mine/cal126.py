"""126巡目: COMEXの満期・通知日・乗り換えの前後。決めごとは TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE));import cells,rb_sig as g
from pandas.tseries.holiday import USFederalHolidayCalendar,GoodFriday
from score import Box
from ext124 import sr,stat
M=rb_path.M;C=.0086;ACT={2,4,6,8,12}
B=Box(M+'lex3_tmp.npz');q=pd.DatetimeIndex(g.ny(B.ms));q=q.tz_localize(None) if q.tz is not None else q;d=(q+pd.Timedelta('6h')).normalize()
h=USFederalHolidayCalendar().holidays('2014-01-01','2027-12-31');h=[x for x in h if x.month!=10 and not(x.month==11 and x.day<20)]+list(GoodFriday.dates('2014-01-01','2027-12-31'))  # コロンブスの日・退役軍人の日は取引がある
bd=pd.bdate_range('2014-01-01','2027-12-31');bd=bd[~bd.isin(h)];pos=pd.Series(np.arange(len(bd)),index=bd);last=pos.groupby(bd.to_period('M')).last()
def ev(adj):
    o=[]
    for m,l in last.items():
        e=l-3
        if adj and (bd[e].dayofweek==4 or (bd[e+1]-bd[e]).days>1): e-=1
        o.append((e,l,(m+1).month in ACT))
    return o
di=pos.reindex(d).values                                             # 営業日の番号(休日は欠け)
new=np.r_[True,d[1:]!=d[:-1]];f=np.flatnonzero(new);gid=np.cumsum(new)-1;px=B.x[f].astype(float);tr=np.zeros(len(f));tr[5:]=np.sign(px[5:]-px[:-5]);tr=tr[gid]
WIN={}
for adj in(0,1): WIN|={('満期の前3日',adj):(0,-3,-1),('満期の日',adj):(0,0,0),('満期の後3日',adj):(0,1,3)}
WIN|={('通知日の後3日',0):(1,1,3),('乗り換え',0):(1,-8,-4)}
def rows(sh=0):
    G=[];K=[];W=[];nm=[];nb=[]
    for (n,adj),(w,a0,a1) in WIN.items():
        y=np.zeros(len(bd));z=np.zeros(len(bd))
        for e in ev(adj):
            s=e[w]+sh;y[max(s+a0,0):s+a1+1]=1;z[max(s+a0,0):s+a1+1]=1 if e[2] else -1
        for mo,v in(('全部',y),('多い限月',(z>0)*1.),('差',z)):
            b=np.where(np.isnan(di),0.,v[np.nan_to_num(di).astype(int)])
            for dr,s in(('買い',1.),('流れ',tr)):
                u=np.where(B.N>0,b*s/np.where(B.N>0,B.N,1),0.);a=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(u,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,C,a,k);G.append(a);K.append(k);W.append(u);nm.append((n,'調整' if adj else '',mo,dr));o=(u!=0);st=o&~np.r_[False,o[:-1]];nb.append([int((st&(B.b==i)).sum()) for i in range(3)])
    return np.array(G),np.array(K),np.array(W),nm,nb
D=[np.flatnonzero(B.wk&(B.db==i)) for i in range(3)];bar=np.array([(B.dO[(B.b==i)&(B.N>0)]/B.N[(B.b==i)&(B.N>0)]).mean() for i in range(3)]);m=bar[B.b]*B.N
X_=lambda G,W:np.array([G[j]-np.bincount(B.di,W[j]*m,minlength=B.nd) for j in range(len(G))])
if __name__=='__main__':
    G,K,W,nm,nb=rows();X=X_(G,W);rng=np.random.default_rng(126);F=rng.choice([-1.,1.],(1000,B.nd));print('例 満期(調整なし/あり)・通知日',[(str(bd[a[0]].date()),str(bd[b[0]].date()),str(bd[a[1]].date()),a[2]) for a,b in list(zip(ev(0),ev(1)))[111:117]])
    dif=np.array([n[2]=='差' for n in nm]);S=[]
    for s in range(1,16): r_=rows(s);S.append(X_(r_[0],r_[2]))
    for t,ix in(('全部48',np.ones(len(nm),bool)),('差だけ',dif),('全部の月だけ',np.array([n[2]=='全部' for n in nm]))):
        r,_=stat(X[ix],D);U=np.array([stat(X[ix]*x,D)[0] for x in F]);V=np.array([stat(s[ix],D)[0] for s in S]);print(t,'残り方',round(r,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<r).mean()*100,1),'ずらした15通り 中央',np.median(V).round(3),'最大',V.max().round(3),'下回る数',int((V<r).sum()),flush=True)
    z=stat(X,D)[1]
    for i,n in enumerate(nm): print(*n,'賭け',nb[i],z[:,i].round(2),'費用',[round(float(K[i][d_].mean()/G[i][d_].std()*252**.5),2) for d_ in D])
    for t,ix in(('全部',slice(None)),('差',dif)):
        o=[]
        for h_ in range(3):
            s=np.sign(z[[x for x in range(3) if x!=h_]].sum(0))[ix];d_=D[h_];o.append((round(float(sr((s[:,None]*X[ix][:,d_]).mean(0))),2),round(float(sr((s[:,None]*G[ix][:,d_]-K[ix][:,d_]).mean(0))),2)))
        print('他の2期間が決めた向き(費用前, 費用後)',t,o)
