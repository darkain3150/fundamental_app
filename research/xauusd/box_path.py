"""T010 入ってからの経過時間ごとの含み損益(損切り・決済なし、コスト前、R単位)。無作為な時刻に入った場合との差で見る。"""
from box_an import *
T=pd.read_pickle(S+'boxT.pkl');T['w']=1/T.groupby(['b','s']).R.transform('size');F=b.F;c=A.c;o=A.o;hs=(30,60,120,240,480);last=b.last1[T.b.values];i0=np.minimum(np.searchsorted(A.t,T.t.values)+1,last)   # 約定した足の次の1分足から(約定を知った上で約定前の価格を使わない)
al=np.flatnonzero(b.ok);al=al[al+1<len(F['i0'])];ab,al1=F['i0'][al+1],b.last1[al];ya=b.y[al]
for s,nm in((1,'買い'),(-1,'売り')):
    print('■',nm,'約定後、1時間ATR単位、足ごとに重みをそろえた平均(括弧=同じ年の無作為な時刻の平均)')
    k=(T.s==s).values
    for f in [None]+list(SC):
        m=k if f is None else k&(T.f==f).values;l=''
        for p,yy in(('設計',T.y.values<2025),('2025',T.y.values==2025)):
            q=m&yy;w=T.w.values[q];l+=f' | {p}'
            for h in hs:
                v=s*(c[np.minimum(i0[q]+h,last[q])]-o[i0[q]])/F['a'][T.b.values[q]];ra=(ya<2025) if p=='設計' else ya==2025;u=np.mean(s*(c[np.minimum(ab[ra]+h,al1[ra])]-o[ab[ra]])/F['a'][al[ra]]);l+=f' {h//60 if h>=60 else .5}h {np.average(v,weights=w):+.3f}({u:+.3f})'
        print(f'  {f or "全体"}'+l)
print('往復コスト0.4$は、1Rの',f"買い{(.4/T.rk[T.s>0]).mean()*100:.1f}% 売り{(.4/T.rk[T.s<0]).mean()*100:.1f}%、1時間ATRの設計{(.4/F['a'][T.b[T.y<2025]]).mean()*100:.1f}% 2025年{(.4/F['a'][T.b[T.y==2025]]).mean()*100:.1f}%")
