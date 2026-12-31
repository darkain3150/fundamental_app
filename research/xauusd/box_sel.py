"""T010 状況別の成績と、取り出しの試作。box_sel.py state / fit 1|-1 / port"""
from box_an import *
F=b.F;T=pd.read_pickle(S+'boxT.pkl')
sh=pd.DataFrame({f:np.mean([q[1] for q in b.sc[f]],axis=0) for f in('上昇中','下降中','レンジ中','高値圏','安値圏')})
X=pd.DataFrame(dict(時刻=F['m'],曜日=F['dow'],短期値幅=F['vr'],帯幅順位=F['bwr'],進み=F['er'],自己相関=F['ac'],出来高=F['rv'],ドル円相関=F['cj'],r1h=F['r4'],r4h=F['r16'],r12h=F['r48'],平均コスト差=(F['c']-F['vw'])/F['vs'],日足位置=(F['c']-F['d20'])/F['dsd'],値幅20日内=(F['c']-F['dl20'])/(F['dh20']-F['dl20']),日足進み=F['d10e'],日足値幅=F['datr5'],ドル円1h=F['jp4'],ドル円4h=F['jp16'],銀1h=F['ag4'],銀4h=F['ag16'],金銀比=F['gsz'],長期=F['fL'],中期=F['fM'],短期=F['fS'],指標後h=F['evh'],rsi=F['rsi'],H1帯=F['Hbw'],H4帯=F['Qbw'],当日消化=(F['dh']-F['dl'])/F['da'])).join(sh)
if sys.argv[1]=='state':
    T['p']=np.where(T.y<2025,'設計','2025');m=F['m'][T.b]
    st={'時間帯':pd.cut(m,[0,540,660,900,1020,1140,1300],labels=['アジア','欧州朝','欧州昼','米国朝','米国昼','米国午後']),'日足':np.where(sh.上昇中.values[T.b]>.6,'上昇の定義が6割超',np.where(sh.下降中.values[T.b]>.6,'下降の定義が6割超','どちらでもない')),'短期の値幅':pd.cut(F['vr'][T.b],[0,.8,1.2,9],labels=['縮小','普段','拡大']),'日足の進み':pd.cut(F['d10e'][T.b],[0,.25,.5,1.01],labels=['小','中','大']),'材料(長+中+短)':np.sign(F['fL']+F['fM']+F['fS'])[T.b],'当日の消化':pd.cut(X.当日消化.values[T.b],[0,.5,1,9],labels=['半分未満','半分〜1日分','1日分超'])}
    for n,v in st.items():
        print('■'+n)
        for (s,g),z in T.groupby(['s',np.asarray(v)]):
            o=f"  {'買' if s>0 else '売'} {g:12}" if isinstance(g,str) else f"  {'買' if s>0 else '売'} {g:+.0f}"
            for p in('設計','2025'): x=z[z.p==p];o+=f" | {p} {x.R.mean():+.3f}(t{ct(x.R,x.day):+.1f}) n{len(x)}"
            print(o)
elif sys.argv[1]=='fit':
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    s=int(sys.argv[2]);Z=T[T.s==s].sort_values('t').reset_index(drop=True);Z['w']=1/Z.groupby('b').R.transform('size');V=X.values[Z.b];V=np.c_[V,Z.rk.values/F['a'][Z.b]];y=Z.R.clip(-1.2,4).values;P3=np.full(len(Z),np.nan);P2=P3.copy()
    for c in pd.date_range('2023-07-01','2025-12-01',freq='MS'):
        tr=(Z.xt<c).values;te=((Z.t>=c)&(Z.t<c+pd.offsets.MonthBegin())).values
        # K2: 仮説→仮説×場面へ段階的に縮小
        a=Z[tr];mu=np.average(a.R);g=a.groupby('i').agg(x=('R','sum'),d=('day','nunique'),n=('R','size'));ti=mu+(g.x/g.n-mu)*g.d/(g.d+150);h=a.groupby('q').agg(x=('R','sum'),n=('R','size'),i=('i','first'));bt=ti.reindex(h.i).values;tq=bt+(h.x/h.n-bt)*h.n/(h.n+300);P2[te]=Z.q[te].map(tq).fillna(Z.i[te].map(ti)).fillna(mu)
        if c.month%3==1: M=H(max_iter=120,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=2000,l2_regularization=50,random_state=0).fit(np.c_[V[tr],Z.i[tr].map(ti).fillna(mu)],y[tr],sample_weight=Z.w[tr]);tk=ti
        P3[te]=M.predict(np.c_[V[te],Z.i[te].map(tk).fillna(mu)])
    Z['K2'],Z['K3']=P2,P3;f=Z.f.values;own=np.array([sh[k].values[q] if k in sh else np.nan for k,q in zip(f,Z.b)]);opp={'上昇中':'下降中','下降中':'上昇中','高値圏':'安値圏','安値圏':'高値圏','レンジ中':None};op=np.array([sh[opp[k]].values[q] if opp.get(k) else 0. for k,q in zip(f,Z.b)]);Z['K1']=np.where(np.isnan(own),.4,own-op);Z.to_pickle(S+f'sel{s}.pkl')
else:
    from crit import txt
    Z=pd.concat([pd.read_pickle(S+f'sel{s}.pkl') for s in(1,-1)]);Z=Z[Z.t>='2023-07-01'].copy();r=np.random.default_rng(0);Z['全部']=r.random(len(Z));mi=pd.period_range('2023-07','2025-12',freq='M');Z['c0']=.4/Z.rk
    def port(z,cap=3):
        """時刻順。同じ足は売買ごとに点数最上位1本、同方向は最大cap本。保有中系は実際に同じ向きを持つ時だけ。"""
        z=z.sort_values(['b','sc'],ascending=[True,False]);op={1:[],-1:[]};o=[];lb=(-1,0)
        for x in z[['b','s','f','t','xt','q']].itertuples():
            for k in op: op[k]=[e for e in op[k] if e>x.t]
            if (x.b,x.s)==lb or len(op[x.s])>=cap: continue
            if x.f=='買い保有中' and not op[1] or x.f=='売り保有中' and not op[-1]: continue
            op[x.s].append(x.xt);o.append(x.Index);lb=(x.b,x.s)
        return z.loc[o]
    Z=Z.reset_index(drop=True)
    for nm,sc,th in(('全部から無作為に1本','全部',-1),('K1 構造一致0.6以上','K1',.6),('K2 実績の縮小推定>0','K2',0),('K3 学習>0','K3',0),('K3 学習>0.05','K3',.05),('K3 学習>0.1','K3',.1)):
        z=Z.assign(sc=Z[sc]);z=port(z[z.sc>th])
        if len(z)<50: print(nm,'件数不足',len(z));continue
        M=z.R.groupby(z.t.dt.to_period('M')).sum().reindex(mi,fill_value=0.)*.5;o=f'{nm:16s}'
        for p,k in(('23下〜24',z.y<2025),('2025',z.y==2025)): x=z[k];D=x.R.groupby(x.day).sum();o+=f" | {p} n{len(x)} R{x.R.mean():+.3f}(t{ct(x.R,x.day):+.1f}) 買{x.R[x.s>0].mean():+.3f}({(x.s>0).sum()}) 売{x.R[x.s<0].mean():+.3f}({(x.s<0).sum()})"
        c=M.cumsum();w=z.pnl>0;print(o+f"\n    pips 勝+{z.pnl[w].mean()*10:.0f} 負{z.pnl[~w].mean()*10:.0f} 平均{z.pnl.mean()*10:+.1f} 勝率{w.mean()*100:.0f}% 保有{z.hr.mean():.1f}h 月{len(z)/30:.0f}回 | 0.5%リスク単純合計 マイナス月{(M<0).sum()}/30 最悪{M.min():.1f}% 平均{M.mean():+.2f}% {txt(M/100)}")
