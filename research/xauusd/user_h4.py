"""T046 ユーザー指定: H4の終値が前の20本の高値を超え、EMA200より上なら成行で買い。SL 2×ATR(20)、TP 2R、同時1建玉。 --count は損益を見ない。
補った値: ATRは単純平均、EMAは200本目以降だけ、SL/TPは約定値から、終了間近=その日の最後の足まで60分以内、H4の区切りはサーバー時間0時起点(1〜3時間ずらしも測る)。足すのは R14 と N16 だけ。
再現できないもの: 約定後のSL/TP設定の失敗、変動するスプレッド(固定3pips)。"""
from user_55 import play,t,h,l,c,o,n,dm,ND,DS,no,ENT,line,account,why,np,pd,sys
day=pd.factorize(t.normalize())[0];mi=np.asarray(t.hour*60+t.minute);last=mi[np.r_[np.flatnonzero(day[1:]!=day[:-1]),n-1]][day];left=last-mi+1   # その日の残り分
def bar(off):
    k=(t-pd.Timedelta(hours=off)).floor('4h');cut=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];nx=np.r_[cut[1:],n]
    H=np.maximum.reduceat(h,cut);L=np.minimum.reduceat(l,cut);C=c[nx-1];pc=np.r_[np.nan,C[:-1]];tr=pd.Series(np.fmax(H,pc)-np.fmin(L,pc))
    return pd.Series(H),pd.Series(L),C,tr.rolling(20).mean().values,pd.Series(C).ewm(span=200,adjust=False).mean().where(np.arange(len(C))>=200).values,np.where(nx<n,ENT[np.minimum(nx,n-1)],n+9)
HB={k:bar(k) for k in range(4)};CN={}
def run(N=20,SL=2.,RR=2.,off=0,ema=True,side='買い',end=60,delay=0,sp=.3,sl_=.05):
    H,L,C,A,E,en=HB[off];b=C>H.shift().rolling(N).max().values;s=C<L.shift().rolling(N).min().values
    if ema: b=b&(C>E);s=s&(C<E)
    g=np.where(b&(side!='売り'),1,np.where(s&(side!='買い'),-1,0));g=np.where(np.isfinite(A)&(en<n),g,0);x=np.minimum(en,n-1)
    f1=.3>.1*SL*A;f2=left[x]<=end;CN.update(合図=int((g!=0).sum()),スプレッドで見送り=int((f1&(g!=0)).sum()),終了間近で見送り=int((f2&(g!=0)).sum()));g=np.where(f1|f2,0,g)
    T,D,cn=play(o,h,l,c,en.astype(np.int64),g,A,SL,SL*RR,dm,ND,no,delay,sp,sl_);CN.update(保有中=int(cn[1]),停止=int(cn[2]));T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D
yr=DS.year.values;Y=lambda D:[round(float(D[yr==z].sum()),1) for z in(2023,2024,2025)]
def say(nm,**a):
    T,D=run(**a);w=T.損益>0;m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();print(f'{nm} | {len(T)}回 勝率{w.mean()*100:.1f}% PF{T.損益[w].sum()/-T.損益[~w].sum():.2f} 年別R{Y(D)} 計{D.sum():.1f} シャープ{why.sh(pd.Series(D,DS)):.2f} マイナス月{int((m<0).sum())}')
if __name__=='__main__':
    if '--count' in sys.argv:
        for k in range(4): T,D=run(off=k);d=T.k-T.i;print('区切り+',k,CN,'期間内',len(T),T.groupby(t[T.i].year).size().to_dict(),'SL中央$',T.R.groupby(t[T.i].year).median().round(1).to_dict(),'保有中央h',round(d.median()/60,1),'最長暦日',int((t[T.k]-t[T.i]).days.max()),'理由',T.理由.value_counts().to_dict())
        sys.exit()
    T,D=run();line('指定どおり',T,D);w=(T.損益>0).astype(int);import itertools;print('  決済 SL/TP/期末',[int((T.理由==z).sum()) for z in(1,2,5)],'最大勝/負pips',round(T.損益.max()*10),round(T.損益.min()*10),'最大連勝/連敗',[max(len(list(g)) for v,g in itertools.groupby(w) if v==z) for z in(1,0)])
    for nm,a in {'費用0':dict(sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'EMAなし':dict(ema=False),'売りも許可':dict(side='両'),'売りだけ':dict(side='売り'),**{f'区切り+{k}h':dict(off=k) for k in(1,2,3)}}.items(): say(nm,**a)
    W=[(N,S_,R_,*(lambda q:(len(q[0]),*Y(q[1]),q[1].sum(),why.sh(pd.Series(q[1],DS))))(run(N,S_,R_))) for N in(10,20,30,55) for S_ in(1.,2.,3.) for R_ in(1.,1.5,2.,3.,4.)]
    W=pd.DataFrame(W,columns='N SL RR 回数 y23 y24 y25 計 シャープ'.split());W.round(2).to_csv('user_h4_grid.csv',index=False);print('値の違い60通り 黒字',int((W.計>0).sum()),'3年とも黒字',int(((W.y23>0)&(W.y24>0)&(W.y25>0)).sum()),'シャープ 中央/最大',round(W.シャープ.median(),2),round(W.シャープ.max(),2));print(W.pivot_table(index=['N','SL'],columns='RR',values='シャープ').round(2).to_string())
    P={(a,b):i for i,(a,b) in enumerate(zip(day,mi))};nz=np.zeros(n,no.dtype)
    def one(i,R): r,_,_=play(o,h,l,c,np.array([i]),np.array([1]),np.array([R/2]),2.,4.,dm,ND,nz,0,.3,.05);return (r[0][4]-r[0][3])/r[0][5]
    b=np.mean([one(i,R) for i,R in zip(T.i,T.R)]);V=[round(float(np.mean([one(P[day[i]+k,mi[i]],R) for i,R in zip(T.i,T.R) if (day[i]+k,mi[i]) in P])),2) for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21)];print('ずらし 1回あたりR 照合',round((T.損益/T.R).mean(),3),'実際',round(b,3),V,'実際以上',sum(x>=b for x in V))
    for nm,r in(('2%',.02),('1%',.01),('0.5%',.005)):
        m,Lz,p,dd_,wd_,wy,k,cl=account(T,r,0.);print('口座',nm,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1),'1日最大損失%',round(wd_*100,1),'lot中央',round(np.median(Lz),2))
    why.write('user_h4',[why.report('H4の20本高値ブレイクの買い 2ATR・2R',why.norm_(pd.Series(D,DS)))],' user_h4.py。');T.to_csv('user_h4_trades.csv',index=False)
