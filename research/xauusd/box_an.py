"""T010 優位性の所在。box_an.py main / rand0..3(無作為な入り口との比較) / ind(独立本数)"""
from box import *
b=Box();R=pickle.load(open(S+BX,'rb'));A=b.A;ks=list(R)
def tab():
    o=[]
    for q,(i,j) in enumerate(ks):
        r=R[i,j];z=b.th[i];o.append(pd.DataFrame(dict(q=q,i=i,j=j,s=z['sg'],f=z['f'],k=z['k'],b=r[:,0].astype(int),t=A.t[r[:,1].astype(int)],xt=A.t[r[:,2].astype(int)],pnl=r[:,3],rk=r[:,4],why=r[:,5].astype(int),mfe=r[:,6],mae=r[:,7])))
    T=pd.concat(o,ignore_index=True);T['R']=T.pnl/T.rk;T['day']=T.t.dt.normalize();T['y']=T.t.dt.year;T['hr']=(T.xt-T.t).dt.total_seconds()/3600;return T
def ct(x,d):
    """日でまとめたt値(同じ日の取引は独立でないため)。"""
    g=(x-x.mean()).groupby(d.values).sum();return x.mean()*len(x)/np.sqrt((g**2).sum()) if len(g)>5 else np.nan
if __name__=='__main__':
    T=tab();T.to_pickle(S+BX.replace('box','boxT'));m=sys.argv[1]
    if m=='main':
        T['p']=np.where(T.y<2025,'設計','2025');nm={1:'買',-1:'売'}
        def row(g): 
            o=''
            for p in('設計','2025'): x=g[g.p==p];o+=f" {p} {x.R.mean():+.3f}(t{ct(x.R,x.day):+.1f}) n{len(x)}"
            return o
        print('■全体',row(T))
        for s in(1,-1):
            g=T[T.s==s];w=g.pnl>0;print(f' {nm[s]}{row(g)} 勝率{w.mean()*100:.0f}% 平均pips 勝+{g.pnl[w].mean()*10:.0f} 負{g.pnl[~w].mean()*10:.0f} 全体{g.pnl.mean()*10:+.1f} 保有 平均{g.hr.mean():.1f}h 中央{g.hr.median():.1f}h | コスト前{((g.pnl+.4)/g.rk).mean():+.3f}R')
        w=T.groupby(['s','why']).agg(n=('R','size'),R=('R','mean'),h=('hr','mean'));w['割合']=w.n/w.groupby('s').n.transform('sum')*100;w.index=[f"{nm[a]} {['','損切り','理由・場面の終わり','引け前(保険)','追従線'][c]}" for a,c in w.index];print('■決済の内訳\n'+w.round(3).to_string())
        print('■場面×売買');[print(f'  {f}の{nm[s]}{row(g)}') for (f,s),g in T.groupby(['f','s'])]
        print('■考え方×売買');[print(f'  {k} {nm[s]}{row(g)}') for (k,s),g in T.groupby(['k','s'])]
        Z=T.pivot_table(index='q',columns='p',values='R',aggfunc=['mean','size']);a,c=Z['mean']['設計'],Z['mean']['2025'];print(f"■ロジック単位 平均プラス 設計{(a>0).mean()*100:.0f}% 2025{(c>0).mean()*100:.0f}% 両方{((a>0)&(c>0)).mean()*100:.0f}% 順位相関{a.corr(c,method='spearman'):+.3f}")
        s=pd.Series([b.th[ks[q][0]]['sg'] for q in Z.index],Z.index)
        for v in(1,-1): print(f'   {nm[v]}だけの順位相関 {a[s==v].corr(c[s==v],method="spearman"):+.3f}')
        for u,l in((.1,'設計上位1割'),(.25,'設計上位25%')): k=a>=a.quantile(1-u);print(f'  {l}: 設計{a[k].mean():+.3f} → 2025 {c[k].mean():+.3f} / 全体の2025 {c.mean():+.3f}')
        k=a<=a.quantile(.1);print(f'  設計下位1割 設計{a[k].mean():+.3f} → 2025 {c[k].mean():+.3f}')
    elif m=='th':
        T['p']=np.where(T.y<2025,'a','b');o=[]
        for i,g in T.groupby('i'):
            x,y=g[g.p=='a'],g[g.p=='b'];z=b.th[i];o.append(dict(売買='買' if z['sg']>0 else '売',場面=z['f'],考え方=z['k'],名前=z['nm'],n=len(g),本数=g.q.nunique(),設計=x.R.mean(),t設=ct(x.R,x.day),y25=y.R.mean(),t25=ct(y.R,y.day),勝pips=g.pnl[g.pnl>0].mean()*10,負pips=g.pnl[g.pnl<=0].mean()*10,時間=g.hr.mean()))
        O=pd.DataFrame(o);O['mn']=O[['設計','y25']].min(axis=1);O.to_csv(S+BX.replace('.pkl','_th.csv'),index=False)
        for v in('買','売'):
            q=O[O.売買==v];print(v,'仮説',len(q),'設計プラス',(q.設計>0).sum(),'両期間プラス',(q.mn>0).sum(),'偶然の見込み(符号が独立)',round((q.設計>0).mean()*(q.y25>0).mean()*len(q)),'順位相関',round(q.設計.corr(q.y25,method='spearman'),3));print(q.sort_values('mn',ascending=False).head(18).drop(columns='mn').round(3).to_string(index=False))
