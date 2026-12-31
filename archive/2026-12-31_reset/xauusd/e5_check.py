"""E5 の中身の分解と、A+E5 のロット近傍・月の並びの偶然性(2023〜2025年)"""
import sys
from port import *
from newsig import gen
from events import events,blocked
from crit import *
A=Data('2025-12-31 23:59');E=events();G=gen(A)['E5'];D=A.D
if sys.argv[1]=='a':
    ix=[(g[0],g[5]) for g in G];ds=D.index;R=[]
    px=lambda d,m:A.c[np.searchsorted(A.t,np.datetime64(d+pd.Timedelta(minutes=m)).astype(A.t.dtype))-1]
    nx=dict(zip(ds[:-1],ds[1:]))
    for i,x in ix:
        d=pd.Timestamp(A.t[i]).normalize();n=nx[d];p=[A.o[i],px(d,1440),px(n,65),px(n,120),px(n,360),px(n,600),px(n,1380)];R.append([n]+[np.log(b/a)*1e4 for a,b in zip(p[:-1],p[1:])])
    q=pd.DataFrame(R,columns=['d','23:00-引け','引け-01:05','01:05-02:00','02:00-06:00','06:00-10:00','(参考)10:00-23:00']).set_index('d')
    print('平均bps(t) 往復コスト bps:',{y:round(.4/D.c[D.index.year==y].mean()*1e4,1) for y in(2023,2024,2025)})
    print(q.groupby(q.index.year).agg(lambda x:f'{x.mean():+.2f}({x.mean()/x.std()*len(x)**.5:+.1f})').to_string());sys.exit()
e=signals(A);e=e[e.s!='C2'];x=pd.DataFrame(G,columns=['ei','d','sl','tp','tr','xi']).drop(columns='tp');x['s']='C2'
e=pd.concat([e,x]).sort_values('ei',kind='stable').reset_index(drop=True);e=e[~blocked(A.t[e.ei],E)].reset_index(drop=True)
print('A+E5 停止なし ロット近傍(登録外の追加7通り)')
rng=np.random.default_rng(0)
for sc in(.0040,.0042,.0044,.0046,.0048,.0050,.0052):
    r=go(A,e,[sc,sc,sc,0,2*sc],dlim=.03,tlim=.065);m=r['m'].values;P=[crit(rng.permutation(m)) for _ in range(2000)];ok=np.mean([c['neg2']+c['low2']==0 for c in P]);print(f" {sc*100:.2f}% {txt(m)} 同じ月次成績を並べ替えて連続なしとなる確率{ok*100:.0f}% 失格{r['ndis']} DD{r['mdd']*100:.1f}")
r=go(A,e,[.0044,.0044,.0044,0,.0088],dlim=.03,tlim=.065,swap=.25);print(' 0.44% スワップ-0.25$:',txt(r['m']))
s0=signals(A);p=dict(risk=(.004,.004,.004,.002,0),maxpos=(1,2,1,1,1),lock=.021,dlim=.03,tlim=.065)
for n,s in(('なし',s0),('あり',s0[~blocked(A.t[s0.ei],E)])):
    r=go(A,s,**p);w=r['w'][1:];i=int(np.argmin(w))+1;q=r['q'].copy();k=np.flatnonzero(np.diff(q)!=0)
    u=A.d.utc;z=[(str(u[j].date()),int(q[j-1])) for j in np.flatnonzero(A.m1)];print('候補B 指標停止',n,'最低',A.t[i],round(w[i-1]),'月初の累計資金(出金戻し後)2025年',{a[:7]:round(b/1e4) for a,b in z if a>='2025'})
