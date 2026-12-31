"""T047 ユーザー提示: H4の20本ドンチャンの最初の抜け。初期ストップ2ATR(20)。決済3種を別々/同時/3分割で比べる。 --count は損益を見ない。
決済: 幅=トレイル(建ててからの最高値-3ATR(20)、H4の確定ごとに更新、緩めない) 路=前の10本の安値/高値に触れたら 的=2R。どれも初期ストップつき。
補った値: トレイル3.0ATR、「最初の終値」=前の足の終値はその時のチャネルを抜けていない、ATRは単純平均。約定は1分足で、同じ1分に両方届いたらストップ。足すのは R14 と N16 だけ。"""
from user_h4_chk import *
BX={}
for k_ in range(4):
    z=(t-pd.Timedelta(hours=k_)).floor('4h');BX[k_]=np.cumsum(np.r_[0,(z[1:]!=z[:-1]).astype(int)])
@njit(cache=True)
def sim(o,h,l,c,bx,H,L,A,cl,ch,en,s,S,tr,use,rr,dm,nd,no,dl,sp,sl_):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(3)
    for j in range(len(s)):
        if s[j]==0: continue
        cn[0]+=1;i=en[j]+dl;g=s[j]
        if i<free: cn[1]+=1;continue
        if i>=n: continue
        if no[i]: cn[2]+=1;continue
        e=o[i]+sp+sl_ if g>0 else o[i]-sl_;R=S*A[j];st0=e-g*R;tp=e+g*rr*R if use[2] else g*1e9;trl=st0;ex=h[i] if g>0 else l[i]+sp;k=i;mk=e;f=0. if g>0 else sp;b=bx[i];w=0.;stp=st0;why_=1.
        first=True
        while True:
            if first or bx[k]!=b:
                if not first:
                    if use[0]:
                        y=ex-g*tr*A[bx[k]-1]
                        if g*(y-trl)>0: trl=y
                first=False;b=bx[k];stp=st0;why_=1.
                if use[0] and g*(trl-stp)>0: stp=trl;why_=2.
                if use[1]:
                    y=cl[b-1] if g>0 else ch[b-1]+sp
                    if g*(y-stp)>0: stp=y;why_=3.
            if (l[k]<=stp if g>0 else h[k]+sp>=stp): x=((min(o[k],stp) if g>0 else max(o[k]+sp,stp)) if k>i else stp)-g*sl_;w=why_;break
            if (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=4.;break
            ex=max(ex,h[k]) if g>0 else min(ex,l[k]+sp)
            if k==n-1: x=c[k]+f;w=5.;break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=g*(c[k]+f-mk)/R
                mk=c[k]+f
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-mk)/R
        T.append((float(g),i,k,e,x,R,w));free=k+1
    return T,D,cn
EXs={'トレイル':(1,0,0),'10本チャネル':(0,1,0),'2R':(0,0,1),'3つ同時':(1,1,1)};CN={}
def run(ex='2R',ema=True,side='両',off=0,first=True,tr=3.,rr=2.,N=20,X=10,delay=0,sp=.3,sl_=.05):
    H,L,C,A,E,en=HB[off];b=C>H.shift().rolling(N).max().values;s=C<L.shift().rolling(N).min().values
    if first: b=b&~np.r_[False,b[:-1]];s=s&~np.r_[False,s[:-1]]
    if ema: b=b&(C>E);s=s&(C<E)
    g=np.where(b&(side!='売り'),1,np.where(s&(side!='買い'),-1,0));g=np.where(np.isfinite(A)&(en<n),g,0)
    T,D,cn=sim(o,h,l,c,BX[off],H.values,L.values,A,L.rolling(X).min().values,H.rolling(X).max().values,en.astype(np.int64),g,2.,tr,np.array(EXs[ex]),rr,dm,ND,no,delay,sp,sl_)
    CN.update(合図=int(cn[0]),保有中=int(cn[1]),停止=int(cn[2]));T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D
def jd(T,r,sk):
    m,Lz,p,dd,wd,wy,k,cl=ac(T,r);m=m[sk:];a=m<0;z=(m>=0)&(m<.01);return dict(リスク=round(float(r)*100,2),失格=int(wy),月=len(m),達成=round(float((m>=.02).mean()*100)),平均=round(float(m.mean()*100),2),マイナス=int(a.sum()),マイナス連続=con(a),小月連続=con(z),混在連続=con(a|z),最悪月=round(float(m.min()*100),1),初期比の落込=round(float(dd*100),1),日次=round(float(wd*100),1))
def best(T,sk):
    X=[jd(T,r,sk) for r in RS];b=[d for d in X if lim(d)];return [d['リスク'] for d in X if ok(d) and lim(d)],(max(b,key=lambda d:d['平均']) if b else None)
def say(nm,**a):
    T,D=run(**a);w=T.損益>0;m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();print(f'{nm} | {len(T)}回 勝率{w.mean()*100:.1f}% 勝/負pips{T.損益[w].mean()*10:.0f}/{T.損益[~w].mean()*10:.0f} PF{T.損益[w].sum()/-T.損益[~w].sum():.2f} 年別R{Y(D)} 計{D.sum():.1f} シャープ{why.sh(pd.Series(D,DS)):.2f} マイナス月{int((m<0).sum())} 保有h{((T.k-T.i)/60).mean():.0f} 日またぎ{(dm[T.i]!=dm[T.k]).mean()*100:.0f}%')
if __name__=='__main__':
    if '--count' in sys.argv:
        for ex in EXs:
            for em in(True,False): T,D=run(ex,em);d=T.k-T.i;print(ex,'EMA' if em else 'なし',CN,'期間内',len(T),T.groupby(t[T.i].year).size().tolist(),'買/売',int((T.側>0).sum()),int((T.側<0).sum()),'保有中央h',round(d.median()/60,1),'最長暦日',int((t[T.k]-t[T.i]).days.max()),'理由 初期SL1/トレイル2/路3/的4/期末5',T.理由.value_counts().sort_index().to_dict(),'最初の足で終わる',int((BX[0][T.i]==BX[0][T.k]).sum()))
        sys.exit()
    for em in(True,False):
        for ex in EXs:
            for sd in('両','買い','売り'): say(f'{"EMA" if em else "なし"} {ex} {sd}',ex=ex,ema=em,side=sd)
        for sd in('両','買い'):
            D=sum(run(ex,em,sd)[1] for ex in list(EXs)[:3])/3;m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();print(f'{"EMA" if em else "なし"} 3分割 {sd} | 年別R{Y(D)} 計{D.sum():.1f} シャープ{why.sh(pd.Series(D,DS)):.2f} マイナス月{int((m<0).sum())} 連続{con((m<0).values)}')
        a=[pd.Series(run(ex,em,'買い')[1],DS).groupby(DS.to_period('M')).sum() for ex in list(EXs)[:3]];print('  月次の相関(買い) トレイルと路/トレイルと2R/路と2R',[round(float(a[i].corr(a[j])),2) for i,j in((0,1),(0,2),(1,2))])
    print('買い・EMAあり: 条件を変えた場合')
    for ex in EXs:
        for nm,a in {'費用0':dict(sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'全部の抜け':dict(first=False),**{f'区切り+{k}h':dict(off=k) for k in(1,2,3)},**({f'トレイル{x}ATR':dict(tr=x) for x in(2.,2.5,4.)} if ex in('トレイル','3つ同時') else {})}.items(): say(f'  {ex} {nm}',ex=ex,side='買い',**a)
    print('口座(準備の月を除く。上限内=日次3.5%・初期比7%・リスク3%以内)')
    for sd in('両','買い'):
        for em in(True,False):
            for ex in EXs:
                T=run(ex,em,sd)[0];q,e=best(T,2 if em else 0);print(sd,'EMA' if em else 'なし',ex,'1%:',jd(T,.01,2 if em else 0),'| 基準を満たすリスク',q,'| 上限内の最大',e)
    print('口座 買いEMA 区切り別・全部の抜け');
    for ex in EXs:
        for nm,a in {**{f'+{k}h':dict(off=k) for k in(1,2,3)},'全部の抜け':dict(first=False)}.items(): q,e=best(run(ex,True,'買い',**a)[0],2);print(ex,nm,'基準を満たすリスク',q,'上限内の最大',{x:e[x] for x in('リスク','達成','平均','マイナス','マイナス連続','小月連続','混在連続')} if e else None)
    why.write('user_dc',[why.report(f'20本ドンチャンの最初の抜け 買い・EMA {ex}',why.norm_(pd.Series(run(ex,True,'買い')[1],DS))) for ex in EXs],' user_dc.py。')
