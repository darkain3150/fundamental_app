import sys,pickle
from lst import *
import lst
m=sys.argv[1]
if m=='look':
    A=Data('2025-12-31 23:59');G=gen27(A);bad=0
    for cut in('2024-03-13 11:07','2024-09-18 16:22','2025-05-07 14:41'):
        B=Data(cut);g=gen27(B);c=np.datetime64(cut)
        for k in G:
            if k=='26': pass
            f=lambda X,q:q[X.t[q.ei]<c-np.timedelta64(2,'m')];a,b=f(A,G[k]),f(B,g[k]);a=a.iloc[-200:];b=b.iloc[-200:]
            ok=len(a)==len(b) and np.array_equal(a.ei.values,b.ei.values) and np.allclose(a[['d','sl']].values.astype(float),b[['d','sl']].values.astype(float))
            if not ok: bad+=1;print('不一致',cut,k,len(a),len(b))
    print('先読み点検: ロジック数',len(G),'× 3時点、不一致',bad);sys.exit()
A=Data('2025-12-31 23:59');E=events();E=E[E.t<'2026'];cal=A.D.index
daily=lambda b:b.groupby(pd.DatetimeIndex(b.xt).normalize()).R.sum().reindex(cal).fillna(0)
sh=lambda x:x.mean()/x.std()*252**.5
G=gen27(A);C=[('18H1','時刻'),('18H4','提示'),('18H4','時刻'),('20','時刻')];flt=lambda q:q[~blocked(A.t[q.ei],E)].reset_index(drop=True)
if m=='rand':
    rng=np.random.default_rng(0);wd=cal[cal.dayofweek<5]
    print('無作為比較(同じ方向・時刻、前後40営業日で日をずらす、300回)')
    for k,z in C:
        q=flt(G[k]);b=exits(A,k,q,z);q=q[q.ei.isin(b.ei)].reset_index(drop=True);t=pd.DatetimeIndex(A.t[q.ei]);p=wd.get_indexer(t.normalize(),method='ffill');mi=t-t.normalize();N=[]
        for _ in range(300):
            j=np.clip(p+rng.integers(-40,41,len(p)),25,len(wd)-3);r=q.copy();r['ei']=A.at(wd[j]+mi);r=r[r.ei<len(A.t)-5].sort_values('ei').reset_index(drop=True);N.append(exits(A,k,r,z).R.mean())
        x=b.R.mean();g=[(b.R[b.d==d].mean(),int((b.d==d).sum())) for d in(1,-1)];print(f' {k} {z}: 実際{x:+.3f} 無作為の平均{np.mean(N):+.3f} 実際以上の割合{np.mean(np.array(N)>=x)*100:.1f}% 買い{g[0][0]:+.3f}({g[0][1]}) 売り{g[1][0]:+.3f}({g[1][1]})')
    ALL=pickle.load(open(S+'list_all.pkl','rb'));print('決済の比較(ロジックごとの平均Rの中央値、2023〜25年 / 平均Rが正の割合)')
    tr=['1H1','1M15','2a','2b','6','8H1','8M15','9H1','9M15','12H1','12M15','15','16H1','16H4','18H1','18H4','19','20','21','22'];rv=['3a','3b','7','13H1','13M15','24','25','27']
    for n,L in(('順張り20',tr),('反発・逆張り8',rv)):
        for z in('時刻','2R','TR','反対'):
            v=[];w=[]
            for k in L:
                b=ALL.get((k,z)); b=ALL.get((k,'提示')) if b is None else b
                v.append(b.R.mean());w.append(sh(daily(b)))
            print(f'  {n} {z}: 平均R中央値{np.median(v):+.3f} シャープ中央値{np.median(w):+.2f} 正{np.mean(np.array(v)>0)*100:.0f}%')
    X=pd.DataFrame({k:daily(ALL[(k,'時刻')]) for k in tr if (k,'時刻') in ALL}).corr().values;print('順張り同士の日次相関の平均(時刻決済) %.2f'%X[np.triu_indices(len(X),1)].mean())
    n=[(k,d,b.R[b.d==d].mean()) for (k,z),b in ALL.items() if z=='時刻' for d in(1,-1) if (b.d==d).sum()>=20];print('時刻決済で平均Rが正: 買い',sum(x>0 for _,d,x in n if d>0),'/',sum(d>0 for _,d,_ in n),' 売り',sum(x>0 for _,d,x in n if d<0),'/',sum(d<0 for _,d,_ in n))
    print('買い持ちだけ(2023-25、日次終値) 金のシャープ %.2f'%sh(np.log(A.D.c).diff().dropna()))
if m=='near':
    print('18の近傍(期間30/40/50 × 幅1.5/2/2.5ATR): 平均R 23-24 / 25')
    for t,b in(('H1',bars(A,'1h')),('H4',bars(A,'4h'))):
        e=ema(b.c,200)
        for z in('2R','時刻'):
            o=f' 18{t} {z}'
            for n in(30,40,50):
                for w in(1.5,2,2.5):
                    M=ema(b.c,n);U,L=M+w*b.atr,M-w*b.atr;B=(b.c>U)&(b.c.shift()<=U.shift())&(b.c>e);Z=(b.c<L)&(b.c.shift()>=L.shift())&(b.c<e);d=np.where(B,1,np.where(Z,-1,0));q=pd.DataFrame(dict(ei=b.ei.values,d=d,sl=2*b.atr.values,atr=b.atr.values,xs='2R'))[d!=0];r=exits(A,'18',flt(q[q.ei<len(A.t)-1]),z);y=pd.DatetimeIndex(r.t).year;o+=f' | {n},{w}: {r.R[y<2025].mean():+.2f}/{r.R[y==2025].mean():+.2f}'
            print(o)
    e=signals(A);e=e[(e.s!='C2')&~blocked(A.t[e.ei],E)];b0={k:daily(A.bt(q.ei,q.d,q.sl,tr=q.tr,xi=q.xi)) for k,q in e.groupby('s')};q=flt(pd.DataFrame(gen(A)['E5'],columns=['ei','d','sl','tp','tr','xi']));b0['E5']=daily(A.bt(q.ei,q.d,q.sl,xi=q.xi))
    n=lambda x:x/x.std();P=sum(n(b0[k]) for k in('C1','C2L','C3','E5'));print('変動をそろえた合成(決済日基準) A+E5 シャープ %.2f'%sh(P))
    for k,z in C: x=daily(exits(A,k,flt(G[k]),z));print(f' +{k} {z}: 単独{sh(x):.2f} 合成後{sh(P+n(x)):.2f} 合成との相関{np.corrcoef(P,x)[0,1]:+.2f}')
