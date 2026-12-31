"""T013 投げの連鎖の売り: 近い設定27通り、時刻別、発生日。比較=同じ時刻に無条件で売る。日次損益を保存。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from dsell import *
Tn=0
def sg(n,a,b): return np.nan_to_num((P(c,n)-c>a*at)&(c-R_(l,n,'min')<b*at)).astype(bool)
for look in(60,120,240):
    for n in(2,4,8):
        for a in(.4,.5,.6):
            r_,y,p,hd=go(sg(n,a,.1),look);v=[r_[y==z].mean() for z in(2023,2024,2025)];Tn+=1;print(f'決済の見返し{look}分 {n*15}分で{a}ATR',' '.join(f'{x:+.3f}(n{(y==z).sum()})' for x,z in zip(v,(2023,2024,2025))),f'全体t{r_.mean()/r_.std()*len(r_)**.5:+.1f}')
s=sg(4,.5,.1);k=np.flatnonzero(s&ok);k=k[~pd.Index(day[k]).duplicated()];r_,y,p,_=go(s,120);print('時刻の分布',pd.Series(m[k]//60).value_counts().sort_index().to_dict())
base=[]
rg=np.random.default_rng(0);md=m[k];ds=pd.DatetimeIndex(pd.unique(day[ok]));pos={(d,z):i for i,(d,z) in enumerate(zip(day,m))}
for _ in range(200):
    f=np.zeros(len(T),bool)
    for d0,z in zip(day[k],md):
        c_=ds[ds.year==d0.year];i=pos.get((c_[rg.integers(len(c_))],z))
        if i is not None:f[i]=True
    base.append(go(f,120)[0].mean())
base=np.array(base);print(f'同じ時刻・別の日の売り 平均{base.mean():+.3f}R 95%点{np.percentile(base,95):+.3f} 実際{r_.mean():+.3f} 上回る割合{(base>=r_.mean()).mean()*100:.1f}%');w=p>0;print(f'件数{len(p)} 勝率{w.mean()*100:.0f}% 平均pips 勝{p[w].mean()*10:.0f} 負{p[~w].mean()*10:.0f} 上位5件を除く平均{np.sort(r_)[:-5].mean():+.3f}R')
kk=k[g.i1.values[k]+2<last[k]-25];pd.Series(r_,day[kk]).to_pickle(S+'casc.pkl')
