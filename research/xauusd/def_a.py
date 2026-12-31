"""①負けの解剖 ②見送り ⑥同時負け(PREREG_DEF.md)"""
from base3 import *
A,e=load();D=A.D;L=[]
for s in('C1','C3','C4','C2L','C2'):
    z=e[e.s==s];q=A.bt(z.ei,z.d,z.sl,tr=z.tr,xi=z.xi);q['s']=nm(s)
    q['mfe']=[(max(A.h[a:x].max() if x>a else A.h[a],A.o[a])-A.o[a]-.35 if d>0 else A.o[a]-(A.l[a:x].min() if x>a else A.l[a])-.35)/sl for a,x,d,sl in zip(q.ei,q.x,q.d,q.sl)];L.append(q)
q=pd.concat(L).reset_index(drop=True);q['y']=pd.DatetimeIndex(q.t).year;q['hr']=(q.x-q.ei)/60;q['day']=pd.DatetimeIndex(q.t).normalize();de=q[q.y<2025]
if __name__=='__main__':
    print('①負けの解剖(設計2023〜24年)')
    for s,g in de.groupby('s'):
        l=g[g.R<=0];print(f" {s:3s} n{len(g)} 負け{len(l)} 平均の負け{l.R.mean():.2f} 負けの合計{l.R.sum():.0f}R 勝ちの合計{g.R[g.R>0].sum():.0f}R | 全損(-0.95R以下)が負け額に占める割合{l.R[l.R<-.95].sum()/l.R.sum()*100:.0f}% | 負けのうち含み益0.3R以上あった{(l.mfe>=.3).mean()*100:.0f}% 0.5R以上{(l.mfe>=.5).mean()*100:.0f}% | 決着までの中央 負け{l.hr.median():.1f}h 勝ち{g.hr[g.R>0].median():.1f}h")
    print(' 経過時間と含み損益ごとの「その後の平均損益R(t)」。マイナスなら撤退が正しい')
    for s in('C1','C3','C4'):
        g=de[de.s==s]
        for T in(30,60,120,240):
            h=g[g.x-g.ei>T];now=h.d*(A.o[h.ei+T]-A.o[h.ei]-.35*h.d+np.where(h.d>0,-.05,.35)-np.where(h.d>0,0,.30))/h.sl
            en=A.o[h.ei]+np.where(h.d>0,.35,-.05);px=A.o[h.ei+T]+np.where(h.d>0,-.05,.35);now=h.d*(px-en)/h.sl;rm=h.R-now;o=''
            for a,b,n in((-9,-.3,'<-0.3'),(-.3,-.1,'-0.3〜-0.1'),(-.1,.1,'±0.1'),(.1,.3,'0.1〜0.3'),(.3,9,'>0.3')):
                k=(now>=a)&(now<b);v=rm[k];o+=f' {n}:{v.mean():+.2f}(t{v.mean()/v.std()*len(v)**.5:+.1f},n{len(v)})' if len(v)>5 else f' {n}:n{len(v)}'
            print(f'  {s} {T:3d}分後',o)
    p=q[q.s.isin(['C1','C3','C4'])].sort_values('ei').copy();dy=p.day
    ma=(D.c.shift()-D.c.rolling(50).mean().shift()).reindex(dy).values;m5=(D.c.shift()-D.c.shift(6)).reindex(dy).values;at=D.atr.reindex(dy).values
    ds=np.searchsorted(A.t,dy.values.astype(A.t.dtype));rng_=np.array([A.h[a:b].max()-A.l[a:b].min() for a,b in zip(ds,p.ei)]);pr=((D.h-D.l).shift()/D.atr).reindex(dy).values
    a60=(D.atr/D.atr.rolling(60,min_periods=40).mean()).reindex(dy).values;ef=((D.c-D.c.shift(10)).abs()/D.c.diff().abs().rolling(10).sum()).shift().reindex(dy).values
    F=pd.DataFrame(index=p.index);F['a 50日平均に逆行']=ma*p.d<0;F['b 5日の向きに逆行']=m5*p.d<0;F['c 値幅を使い切り']=rng_/at>=1;F['d 前日が静か']=pr<.7;F['e 荒れ']=a60>=1.2
    w=p.assign(k=(p.R<=0)).copy();F['f 直前2連敗']=w.groupby('s').k.transform(lambda x:(x.shift(1).fillna(False).astype(bool)&x.shift(2).fillna(False).astype(bool))).astype(bool)
    for n,f in(('g ドル円が同方向','USDJPY'),('h 銀が反対','XAGUSD')):
        u=pd.read_parquet(S+f+'_u.pq').set_index('srv').c;pc=u.resample('1D').last().dropna().shift();v=u.reindex(pd.DatetimeIndex(p.t)-pd.Timedelta('1min'),method='ffill',tolerance=pd.Timedelta('10min')).values/pc.reindex(dy).values-1;ok=v==v;F[n]=ok&((v*p.d>0) if n[0]=='g' else (v*p.d<0));print(f' {n} 欠損{(~ok).sum()}件(見送り判定なしとして扱う)')
    F['i 金曜']=dy.dt.dayofweek.values==4;F['j 方向なし']=ef<.2
    print('②見送り条件: 該当/非該当の平均R、負け率、差のt');keep=[];de_=p.y<2025
    for c in F:
        k=F[c].values;o='';sg=[]
        for n,m in(('設計',de_),('2023',p.y==2023),('2024',p.y==2024),('2025',p.y==2025)):
            a=p.R[m&k];b=p.R[m&~k];df=a.mean()-b.mean();t=df/(a.var()/len(a)+b.var()/len(b))**.5;o+=f' {n} {a.mean():+.3f}/{b.mean():+.3f} 差{df:+.3f}(t{t:+.1f})';sg.append((df,t))
        ok=sg[1][0]<0 and sg[2][0]<0 and sg[0][1]<=-1.5
        if ok: keep.append(c)
        print(f" {c:10s} 該当{k.mean()*100:3.0f}% 負け率{(p.R[de_&k]<=0).mean()*100:.0f}/{(p.R[de_&~k]<=0).mean()*100:.0f}%{o} {'★残す' if ok else ''}")
    print(' 残った条件',keep);bad=F[keep].any(axis=1) if keep else pd.Series(False,p.index)
    def m(g):
        c=g.sort_values('x').R.cumsum();dd=(c.cummax().clip(lower=0)-c).max();mo=g.R.groupby(pd.DatetimeIndex(g.xt).to_period('M')).sum();return f'n{len(g)} 合計{g.R.sum():+.1f}R 負け合計{g.R[g.R<0].sum():.0f}R 下落{dd:.1f}R 利益/下落{g.R.sum()/dd:.2f} マイナス月{(mo<0).sum()}/{len(mo)} 最悪月{mo.min():+.1f}R'
    r=np.random.default_rng(0)
    for n,mm in(('設計',de_),('2025',p.y==2025)):
        g=p[mm];h=p[mm&~bad];sc=lambda g:g.R.sum()/(lambda c:(c.cummax().clip(lower=0)-c).max())(g.sort_values('x').R.cumsum());R=[sc(g.iloc[np.sort(r.choice(len(g),len(h),replace=False))]) for _ in range(1000)];print(f' {n} 全部 {m(g)}\n {n} 見送り後 {m(h)} | 無作為95%点 {np.percentile(R,95):.2f} 上回る無作為{(np.array(R)>=sc(h)).mean()*100:.0f}%')
    print('⑥同日・同方向の重なり(C1・C3・C4)');z=p.groupby(['day','d']).agg(R=('R','sum'),n=('R','size'),y=('y','first'));z['a']=z.R/z.n
    for n,g in z.groupby('n'): print(f' {n}本 {len(g)}日 1本あたり{g.a.mean():+.3f}R 全部負けの日{(g.a<-.3).mean()*100:.0f}% 年別',g.groupby('y').a.mean().round(3).to_dict())
    b=p.groupby('day').d.nunique();c=p[p.day.isin(b[b>1].index)];print(f' 買いと売りが混在した日 {(b>1).sum()}日 平均{c.R.mean():+.3f}R 年別',c.groupby('y').R.mean().round(3).to_dict())
