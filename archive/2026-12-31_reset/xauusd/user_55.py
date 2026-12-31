"""T044 ユーザー指定: H4、確定足が過去55本の高値/安値を抜けたら建てる。SL 2.5ATR(14)、TP 6ATR(なしも可)、同時1建玉、持っていない時だけ新規。 --count は損益を見ない。
補った値: ATR14は単純平均、抜けの基準は合図の足を含まない55本、SL/TPは約定値から、H4の区切りはサーバー時間0時起点(1〜3時間ずらしも測る)。足すのは R14 と N16 だけ。
測れないもの: ストップ/凍結レベル、最大スプレッド(Askなし、固定3pips)、証拠金の上限(レバレッジ未指定)。"""
from user_ch import *
@njit(cache=True)
def play(o,h,l,c,en,s,A,SL,TP,dm,nd,no,dl,sp,sl_):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(3)
    for j in range(len(s)):
        if s[j]==0: continue
        cn[0]+=1;i=en[j]+dl;g=s[j]
        if i<free: cn[1]+=1;continue
        if i>=n: continue
        if no[i]: cn[2]+=1;continue
        e=o[i]+sp+sl_ if g>0 else o[i]-sl_;R=SL*A[j];st=e-g*R;tp=e+g*TP*A[j];k=i;mk=e;f=0. if g>0 else sp;w=0.
        while True:
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=2.;break
            if k==n-1: x=c[k]+f;w=5.;break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=g*(c[k]+f-mk)/R
                mk=c[k]+f
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-mk)/R
        T.append((float(g),i,k,e,x,R,w));free=k+1
    return T,D,cn
def h4(off):
    k=(t-pd.Timedelta(hours=off)).floor('4h');cut=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];nx=np.r_[cut[1:],n]
    H=np.maximum.reduceat(h,cut);L=np.minimum.reduceat(l,cut);C=c[nx-1];pc=np.r_[np.nan,C[:-1]];tr=np.fmax(H,pc)-np.fmin(L,pc)
    return pd.Series(H),pd.Series(L),C,pd.Series(tr).rolling(14).mean().values,np.where(nx<n,ENT[np.minimum(nx,n-1)],n+9)
HB={k:h4(k) for k in range(4)}
def run(N=55,SL=2.5,TP=6.,off=0,delay=0,sp=.3,sl_=.05,only=0):
    H,L,C,A,en=HB[off];s=np.where(C>H.shift().rolling(N).max().values,1,np.where(C<L.shift().rolling(N).min().values,-1,0));s=np.where(np.isfinite(A)&((only==0)|(s==only)),s,0)
    T,D,cn=play(o,h,l,c,en.astype(np.int64),s,A,SL,TP if TP else 1e9,dm,ND,no,delay,sp,sl_);T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
yr=DS.year.values;Y=lambda D:[round(float(D[yr==z].sum()),1) for z in(2023,2024,2025)]
def say(nm,**a):
    T,D,_=run(**a);w=T.損益>0;m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();print(f'{nm} | {len(T)}回 勝率{w.mean()*100:.1f}% PF{T.損益[w].sum()/-T.損益[~w].sum():.2f} 年別R{Y(D)} 計{D.sum():.1f} シャープ{why.sh(pd.Series(D,DS)):.2f} マイナス月{int((m<0).sum())}')
if __name__=='__main__':
    if '--count' in sys.argv:
        for tp in(6.,0):
            T,D,cn=run(TP=tp);d=T.k-T.i;print('TP',tp,'合図/保有中/停止',cn.astype(int).tolist(),'約定',len(T),T.groupby(t[T.i].year).size().tolist(),'買/売',int((T.側>0).sum()),int((T.側<0).sum()),'SL中央$ 年別',T.R.groupby(t[T.i].year).median().round(1).to_dict(),'保有中央h',round(d.median()/60,1),'暦日の最長',int((t[T.k]-t[T.i]).days.max()),'1分で終わる',int((d==0).sum()),'理由',T.理由.value_counts().to_dict(),'二重',int((T.i.values[1:]<=T.k.values[:-1]).sum()))
        print('区切りごとの約定',[len(run(off=k)[0]) for k in range(4)]);sys.exit()
    for tp in(6.,0):
        T,D,_=run(TP=tp);line(f'TP{tp or "なし"}',T,D);m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();print('  決済 損切り/利確/期末',[int((T.理由==z).sum()) for z in(1,2,5)],'最大勝/負pips',round(T.損益.max()*10),round(T.損益.min()*10),'上位3件を除く計R',round(D.sum()-np.sort((T.損益/T.R).values)[-3:].sum(),1))
        for nm,s in(('買い',1),('売り',-1)): q=T[T.側==s].reset_index(drop=True);line('  '+nm,q,np.bincount(dm[q.k],q.損益/q.R,ND))
    for nm,a in {'費用0':dict(sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'買いだけ':dict(only=1),'売りだけ':dict(only=-1),**{f'区切り+{k}h':dict(off=k) for k in(1,2,3)},**{f'区切り+{k}h TPなし':dict(off=k,TP=0) for k in(1,2,3)}}.items(): say(nm,**a)
    W=[(N,S_,T_,*(lambda q:(len(q[0]),*Y(q[1]),q[1].sum(),why.sh(pd.Series(q[1],DS))))(run(N,S_,T_))) for N in(20,34,55,80,100) for S_ in(1.5,2.5,3.5) for T_ in(3.,6.,9.,0)]
    W=pd.DataFrame(W,columns='N SL TP 回数 y23 y24 y25 計 シャープ'.split());W.round(2).to_csv('user_55_grid.csv',index=False);print('値の違い60通り 黒字',int((W.計>0).sum()),'3年とも黒字',int(((W.y23>0)&(W.y24>0)&(W.y25>0)).sum()),'シャープ 中央/最大',round(W.シャープ.median(),2),round(W.シャープ.max(),2));print(W.pivot_table(index=['N','SL'],columns='TP',values='シャープ').round(2).to_string())
    T,D,_=run();day=pd.factorize(t.normalize())[0];mi=np.asarray(t.hour*60+t.minute);P={(a,b):i for i,(a,b) in enumerate(zip(day,mi))}
    def one(i,g,R):
        r,_,_=play(o,h,l,c,np.array([i]),np.array([g]),np.array([R/2.5]),2.5,6.,dm,ND,np.zeros(n,no.dtype),0,.3,.05);return r[0][0]*(r[0][4]-r[0][3])/r[0][5]
    for nm,g in(('買い',1),('売り',-1)):
        q=T[T.側==g];b=np.mean([one(i,g,R) for i,R in zip(q.i,q.R)]);V=[round(float(np.mean([one(P[day[i]+k,mi[i]],g,R) for i,R in zip(q.i,q.R) if (day[i]+k,mi[i]) in P])),2) for k in(-23,-17,-13,-9,-6,-4,5,8,11,16,21)];print('ずらし',nm,'1回あたりR 照合',round((q.損益/q.R).mean(),3),'実際',round(b,3),V,'実際以上',sum(x>=b for x in V))
    for tp in(6.,0):
        T=run(TP=tp)[0]
        for nm,a in(('1%',(.01,0.)),('0.5%',(.005,0.)),('固定0.1lot',(0.,.1))):
            m,Lz,p,dd_,wd_,wy,k,cl=account(T,*a);print('口座 TP',tp or 'なし',nm,{0:'完走',1:'失格 日次5%',2:'失格 全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2),'MaxDD%',round(dd_*100,1),'1日最大損失%',round(wd_*100,1),'lot中央',round(np.median(Lz),2),*(['1回の最大リスク%',round(T.R.max()*.1*.15,1)] if a[1] else []))
    why.write('user_55',[why.report(f'H4の55本ブレイク TP{tp or "なし"}',why.norm_(pd.Series(run(TP=tp)[1],DS))) for tp in(6.,0)],' user_55.py。');run()[0].to_csv('user_55_trades.csv',index=False)
