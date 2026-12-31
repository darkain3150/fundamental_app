"""T022 混み具合での取り出し。278本(4〜7巡目、1時間足)の取引を、合図の時点の箱の建玉の状態だけで入れる・見送る。決まりは成績を見る前に固定(R29)。"""
import io,contextlib,pickle
with contextlib.redirect_stdout(io.StringIO()): from port5 import *
from logics6 import L6
from logics7 import L7
from logics8 import L8
bars=pickle.load(open(S+'bars60.pkl','rb'));dv=pd.DatetimeIndex(bars['t']).normalize()
def load(fs):
    rows=[]
    for fn,L_ in fs:
        R=pickle.load(open(S+fn,'rb'));assert len(R)==len(L_)
        for x,q in zip(L_,R):
            for z in (q[0] if isinstance(q,tuple) else q): rows.append((int(z[0]),1 if x[0]=='B' else -1,z[3]/z[4]))
    Q=pd.DataFrame(rows,columns=['b','s','R']);Q['d']=dv[Q.b.values];return Q[(Q.d>=ds[0])&(Q.d<=ds[-1])].reset_index(drop=True)
Q=load((('box4_tr.pkl',L4),('box5h_tr.pkl',L5),('box6h_tr.pkl',L6),('box7h_tr.pkl',L7)))
def day_(q): return q.groupby('d').R.sum().reindex(ds).fillna(0)
def nrm(x): sd=x.rolling(120,min_periods=30).std().shift();return (x/sd).replace([np.inf,-np.inf],np.nan).clip(-6,6).fillna(0)
def st(X): return {k:(np.where(Q.s>0,X[k+'B'][Q.b],X[k+'S'][Q.b]),np.where(Q.s>0,X[k+'S'][Q.b],X[k+'B'][Q.b])) for k in('g','q','k3','rr','n','mx')}   # (同じ向き, 反対向き)
RU={'A 同じ向きの建玉が含み益の時だけ':lambda z:z['g'][0]>0,'B 同じ向きの混みが普段の半分以下の時だけ':lambda z:z['q'][0]<=.5,'C 当日の同じ向きの確定損益がマイナスなら休む':lambda z:z['rr'][0]>=0,'D 同じ向きが含み益で反対向きが含み損':lambda z:(z['g'][0]>0)&(z['g'][1]<0),'E 同じ向きの損切りが3時間で3本出たら休む':lambda z:z['k3'][0]<3,'F Aと、混みが普段の最大以下':lambda z:(z['g'][0]>0)&(z['q'][0]<=1)}
SH=(0,40,80,120,160,200,240,300,360,420,480,540);Z={k:st(pickle.load(open(S+f'st8_{k}.pkl','rb'))) for k in SH}
w=lambda x:x[x.index>='2023-07'];mc=lambda x:(lambda y:((y<0).sum(),cons(y<0)))(x.groupby(x.index.to_period('M')).sum())
for sd,nm0 in((0,'買いと売り'),(1,'買いだけ')):
    m0=(Q.s==1) if sd else pd.Series(True,Q.index);print('=====',nm0);rep('常に全部',nrm(day_(Q[m0])),'2023-07');x=w(day_(Q[m0]));print('  1回あたり',round(Q[m0].R.mean(),4),'合計',round(x.sum(),1),mc(x))
    for nm,f in RU.items():
        k=m0&f(Z[0]);o=nrm(day_(Q[k]));print('■',nm,'取引',int(k.sum()),'1回あたり',round(Q[k].R.mean(),4));rep('  取り出す',o,'2023-07');rep('  既存の流れ+',q0+.5*o/max(o.std(),1e-9),'2023-07')
        x=w(day_(Q[k]));r=[]
        for j in SH[1:]: kk=m0&f(Z[j]);y=w(day_(Q[kk]));r.append((y.sum(),*mc(y),Q[kk].R.mean()))
        r=np.array(r);a,c_=mc(x);print(f'  実際 {x.sum():+.1f}R マイナス月{a} 隣{c_} / 差し替え11通り 合計{r[:,0].min():+.1f}〜{r[:,0].max():+.1f} 実際以上{(r[:,0]>=x.sum()).sum()} マイナス月{r[:,1].min():.0f}〜{r[:,1].max():.0f} 実際以下{(r[:,1]<=a).sum()} 1回あたり実際以上{(r[:,3]>=Q[k].R.mean()).sum()}')
# 8巡目そのもの
N=load((('box8h_tr.pkl',L8),))
for nm,q in(('8巡目の全部',N),('8巡目の買い',N[N.s==1])):
    o=nrm(day_(q));print('=====',nm);rep('常に',o,'2023-07');rep('既存の流れ+',q0+.5*o/max(o.std(),1e-9),'2023-07')
M=lambda q:day_(q).groupby(mon).sum();x,y=M(N[N.s==1]),M(Q[Q.s==1]);print('8巡目の買いのマイナス月',(x<0).sum(),'/ 4〜7巡目の買い',(y<0).sum(),'両方',((x<0)&(y<0)).sum(),'独立なら',round((x<0).mean()*(y<0).mean()*len(x),1),'買いが負けた月の合計',round(x[y<0].sum(),1))
