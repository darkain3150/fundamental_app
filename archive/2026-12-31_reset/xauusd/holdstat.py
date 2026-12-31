"""ロジック別・候補別の平均獲得pips、保有時間、日またぎ(サーバー日付)。2023〜2025年、R14適用、往復0.4$込み。1pips=0.1$。"""
from def_c import *
g=q[q.s!='C2'].copy();g['pip']=g.R*g.sl*10;g['ov']=pd.DatetimeIndex(g.t).normalize()!=pd.DatetimeIndex(g.xt).normalize()
def st(n,p,d,h,ov,pn=None):
    w=p>0;sh=f'{w[d<0].mean()*100:.1f}' if (d<0).any() else '-'
    o=f'{n:10s} n{len(p)} 勝率{w.mean()*100:.1f}%(買{w[d>0].mean()*100:.1f}/売{sh}) 平均pips 勝+{p[w].mean():.1f} 負{p[~w].mean():.1f} 全体{p.mean():+.1f} 最大 勝+{p[w].max():.0f} 負{p[~w].min():.0f} 中央 勝+{p[w].median():.1f} 負{p[~w].median():.1f} | 保有 平均{h.mean():.1f}h 中央{h.median():.1f}h 最長{h.max():.0f}h 日またぎ{ov.mean()*100:.1f}% PF(pips){p[w].sum()/-p[~w].sum():.2f}'
    print(o+(f' 損益{pn.sum()/1e4:.0f}万円' if pn is not None else ''))
print('■取引単位')
for s,z in g.groupby('s'):
    st(s,z.pip,z.d,z.hr,z.ov)
    for y,v in z.groupby('y'): st(f'  {s} {y}',v.pip,v.d,v.hr,v.ov)
mk=lambda **k:pd.Series({**dict(C1=0.,C2L=0.,C3=0.,C4=0.,E5=0.),**k})
for n,w in(('A',mk(C1=1.,C2L=1.,C3=1.)),('A+E5',W['A+E5(基準)']),('C1+C3',mk(C1=1.,C3=1.)),('C1+C3+C4',mk(C1=1.,C3=1.,C4=1.))):
    r=run(w,.005);T=r['T'];p=T.usd*10;x=A.t[T.x.values.astype(int)];i=A.t[T.i.values.astype(int)];h=pd.Series((T.x-T.i).values/60,T.index);h=pd.Series((pd.DatetimeIndex(x)-pd.DatetimeIndex(i)).total_seconds()/3600,T.index);ov=pd.Series(pd.DatetimeIndex(i).normalize()!=pd.DatetimeIndex(x).normalize(),T.index)
    print('■口座計算',n,'0.5%',txt(r['m']),f"月平均{len(T)/36:.1f}回 DD{r['mdd']*100:.1f}% マイナス月{(r['m']<0).sum()} 損益 日またぎ分{T.pnl[ov].sum()/1e4:.0f}万円 当日分{T.pnl[~ov].sum()/1e4:.0f}万円");st('  全体',p,T.d,h,ov,T.pnl)
    for m,k in(('当日決済',~ov),('日またぎ',ov)):
        if k.any() and not k.all(): st('  '+m,p[k],T.d[k],h[k],ov[k],T.pnl[k])
