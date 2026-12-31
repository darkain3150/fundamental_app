"""T013 GVZ/実際の値幅の比: 時期ずらし(20日以上の回転)と比べる。仮説は測定後に変えたので、偶然の比較は3指標×3区分×流れの選び直しを含める。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from gvz import *
R=X['実際の値幅との比'];r=np.random.default_rng(0);Y=days.year.values;s0=lambda x:np.divide(x.mean(0),x.std(0))*252**.5
fl=[c for c in Q.columns if c not in('週末PXの戻り',)];q=np.nan_to_num(Q[fl].reindex(days).values)
def tab(sh):
    o=[]
    for n,x in X.items():
        v_=np.roll(x.values,sh);e=np.nanquantile(v_[Y<2025],[1/3,2/3]);b=np.where(np.isnan(v_),-1,np.digitize(v_,e))
        for i in range(3): o.append([s0(q[(Y==y)&(b==i)]) if ((Y==y)&(b==i)).sum()>25 else np.full(q.shape[1],-9.) for y in(2023,2024,2025)])
    return np.array(o).min(1)   # (指標×区分, 流れ) の3年の最小
t=tab(0);hi=t[5];sh=r.integers(20,len(days)-20,400);Z=[tab(k) for k in sh]
print('比が高い区分の3年の最小シャープ',dict(zip(fl,hi.round(2))))
print('時期ずらしで同等以上(同じ流れ・同じ区分)',{c:f'{np.mean([z[5,i]>=hi[i] for z in Z])*100:.0f}%' for i,c in enumerate(fl)})
print(f'流れの平均で見る: 実際{hi.mean():+.2f} 同じ区分{np.mean([z[5].mean()>=hi.mean() for z in Z])*100:.1f}% どれかの区分(9通りの最大){np.mean([z.mean(1).max()>=t.mean(1).max() for z in Z])*100:.1f}%')
