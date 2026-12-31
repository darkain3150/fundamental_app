"""T041 ユーザー指定: 20本チャネルの抜けで入り、10本チャネルで降りる。同時1建玉。足は1分足から作る(サーバー時間の区切り)。 --count は損益を見ない。
指定: 確定足の終値が直近20本(その足を除く)の高値/安値を抜ける、任意のEMA200、10本の逆側で決済、SL=反対側の境界+バッファー(上限3×ATR14)、ロット=固定かリスク1%。
補った値: 足、バッファー0.1ATR、反対側の境界=20本チャネル、ATRは単純平均、ロットの刻み0.01・最小0.01・最大30(N05)、リスクの基準は建てる時の有効証拠金。R14の停止だけを足す。"""
import os;os.environ['XAU_TF']='60'
from free import *
import why
M=Free();o,h,l,c=M.raw[:4];dd=M.b.A.d;t=pd.DatetimeIndex(dd.srv);u=pd.DatetimeIndex(dd.utc);n=len(o);no=M.no;dm=M.dm;DS=M.ds;ND=len(DS)
TFS={'15分':'15min','30分':'30min','1時間':'1h','4時間':'4h','日足':'1D'}
ud=pd.factorize(u.normalize())[0];um=np.asarray(u.year*12+u.month);newd=np.r_[False,ud[1:]!=ud[:-1]];newm=np.r_[False,um[1:]!=um[:-1]]
def bars(r):
    k=t.floor(r);cut=np.r_[0,np.flatnonzero(k[1:]!=k[:-1])+1];e=np.r_[cut[1:],n]
    return pd.DataFrame(dict(o=o[cut],h=np.maximum.reduceat(h,cut),l=np.minimum.reduceat(l,cut),c=c[e-1],nx=e))
z_=np.asarray(u.hour*60+u.minute)<4;ENT=pd.Series(np.where(z_,np.nan,np.arange(n))).bfill().fillna(n+9).values.astype(np.int64)   # N16: UTC 0:00〜0:03 は建てず0:04に建てる
BR={k:bars(v) for k,v in TFS.items()}
@njit(cache=True)
def sim(o,h,l,c,nx,ent,up,dn,xl,xs,sL,sS,dm,nd,no,dl,sp,sl_,side):
    """sL/sS は損切りの位置(買いはBid、売りはAskで判定)。返り値=取引と日ごとのR"""
    n=len(o);T=[];D=np.zeros(nd);nb=len(nx);bx=np.full(n+1,-1)
    for b in range(nb): bx[nx[b]]=b
    pos=0;e=st=R=mk=0.;ei=0;b0=0;cn=np.zeros(4);pe=px=-1;pb=0;pd_=0
    for k in range(n):
        b=bx[k]
        if b>=0:
            if (pos>0 and xl[b]) or (pos<0 and xs[b]): px=k+dl
            s=1 if up[b] else (-1 if dn[b] else 0)
            if s!=0 and (side==0 or side==s): pe=ent[k]+dl;pb=b;pd_=s
        if pos!=0 and px==k:
            x=o[k]-sl_ if pos>0 else o[k]+sp+sl_
            if dm[k]>=0: D[dm[k]]+=pos*(x-mk)/R
            T.append((pos,ei,k,e,x,R,2.));pos=0
        if pe==k:
            cn[0]+=1
            if pos!=0: cn[1]+=1
            elif no[k]: cn[2]+=1
            else:
                e=o[k]+sp+sl_ if pd_>0 else o[k]-sl_;st=sL[pb] if pd_>0 else sS[pb]
                if st==st and pd_*(e-st)>0 and (o[k]>st if pd_>0 else o[k]+sp<st):
                    pos=pd_;R=abs(e-st)+sl_;mk=e;ei=k;px=-1
                else: cn[3]+=1
        if pos!=0:
            hit=l[k]<=st if pos>0 else h[k]+sp>=st
            if hit:
                q=o[k] if pos>0 else o[k]+sp;x=st if k==ei else (min(q,st) if pos>0 else max(q,st));x-=pos*sl_
                if dm[k]>=0: D[dm[k]]+=pos*(x-mk)/R
                T.append((pos,ei,k,e,x,R,1.));pos=0
            elif k==n-1 or dm[k+1]!=dm[k]:
                y=c[k] if pos>0 else c[k]+sp
                if dm[k]>=0: D[dm[k]]+=pos*(y-mk)/R
                mk=y
                if k==n-1: T.append((pos,ei,k,e,y,R,5.));pos=0
    return T,D,cn
def run(tf,ema=False,buf=.1,far=20,delay=0,sp=.3,sl_=.05,side=0):
    q=BR[tf];pc=q.c.shift();A=(np.maximum(q.h,pc)-np.minimum(q.l,pc)).rolling(14).mean();H=q.h.rolling(20).max();Lo=q.l.rolling(20).min();h10=q.h.rolling(10).max();l10=q.l.rolling(10).min()
    up=q.c>H.shift();dn=q.c<Lo.shift()
    if ema: E=q.c.ewm(span=200,adjust=False).mean().where(np.arange(len(q))>=199);up&=q.c>E;dn&=q.c<E
    a,b=(Lo,H) if far==20 else (l10,h10);sL=np.maximum(a-buf*A,q.c-3*A);sS=np.minimum(b+buf*A,q.c+3*A)
    T,D,cn=sim(o,h,l,c,q.nx.values,ENT,up.values,dn.values,(q.c<l10.shift()).values,(q.c>h10.shift()).values,sL.values,sS.values,dm,ND,no,delay,sp,sl_,side)
    T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);T=T[dm[T.i]>=0].reset_index(drop=True);return T,D,cn,float(((q.c-3*A)>(a-buf*A))[up].mean())
@njit(cache=True)
def acct(o,h,l,c,sd,ei,ek,e,x,R,risk,fix,newd,newm,sp,i0):
    """1分ごとの有効証拠金。UTC0時が日次の基準、月初に+10%なら初期資金へ戻す。失格したら止める。risk>0 はリスク割合、fix はlot"""
    B=1e7;V=15000.;q=0;day0=B;m0=B;hi=B;dd=0.;mr=[];lots=[];pn=[];lot=0.;sh=0.;why_=0;wd=0.;last=-1;k=i0;worst=0.;cl=0
    while k<len(o):
        op=q<len(ei) and k>=ei[q]
        if op and k==ei[q]:
            if risk>0: lot=np.floor(B*risk/(R[q]*V)/.01+1e-9)*.01
            else: lot=fix
            if lot<.01: lot=.01;cl+=1
            lot=min(lot,30.);lots.append(lot)
        fl=0.
        if op: y=o[k] if sd[q]>0 else o[k]+sp;fl=sd[q]*(y-e[q])*lot*V if k>ei[q] else 0.
        E=B+fl
        if newm[k] and k!=last:
            mr.append(E/m0-1)
            if E>=1.1e7: wd=E-1e7;B-=wd;hi=1e7;E=1e7
            m0=E
        if newd[k] and k!=last: day0=E
        last=k
        if op:
            y=x[q] if k==ek[q] else (l[k] if sd[q]>0 else h[k]+sp);E=B+sd[q]*(y-e[q])*lot*V
        dd=max(dd,1-E/hi);worst=max(worst,1-E/day0)
        if E<day0*.95 or E<9e6:
            why_=1 if E<day0*.95 else 2;break
        again=False
        if op and k==ek[q]: p=sd[q]*(x[q]-e[q])*lot*V;B+=p;pn.append(p);q+=1;E=B;again=q<len(ei) and ei[q]==k
        else: E=B+(sd[q]*((c[k] if sd[q]>0 else c[k]+sp)-e[q])*lot*V if op else 0.)
        hi=max(hi,E)
        if not again: k+=1   # 同じ足で決済して建て直す時は、その足をもう一度見る
    if why_==0: mr.append(E/m0-1)
    return np.array(mr),np.array(lots),np.array(pn),dd,worst,why_,k,cl
def account(T,risk=.01,fix=0.):
    i0=int(np.flatnonzero(dm>=0)[0]);a=T[(T.i>=i0)];return acct(o,h,l,c,a.側.values,a.i.values,a.k.values,a.入.values,a.出.values,a.R.values,risk,fix,newd,newm,.3,i0)
def line(nm,T,D):
    y=pd.Series(D,DS).groupby(DS.year).sum().round(1).tolist();w=T.損益>0;r=T.損益/T.R;hr=(T.k-T.i)/60;ov=(dm[T.i]!=dm[T.k]);m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();s=why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
    print(f"{nm} | 回数{len(T)} 勝率{w.mean()*100:.1f}% 勝pips{T.損益[w].mean()*10:.0f} 負pips{T.損益[~w].mean()*10:.0f} PF{T.損益[w].sum()/-T.損益[~w].sum():.2f} 年別R{y} 計{r.sum():.1f} シャープ{why.brief(s)['シャープ']:.2f} マイナス月{(m<0).sum()}/36 保有h平均{hr.mean():.1f} 日またぎ{ov.mean()*100:.0f}% 候補{why.brief(s)['候補']}")
if __name__=='__main__':
    if '--count' in sys.argv:
        for tf in TFS:
            for ema in(False,True):
                T,D,cn,cap=run(tf,ema);d=(T.k-T.i)
                print(tf,'EMA' if ema else 'なし','本数',len(BR[tf]),'合図/保有中/停止/不成立',cn.astype(int).tolist(),'約定',len(T),'年',pd.Series(t[T.i].year).value_counts().sort_index().tolist(),'買/売',(T.側>0).sum(),(T.側<0).sum(),'損切り%',round((T.理由==1).mean()*100),'上限3ATRが効く%',round(cap*100),'SL中央$',round(T.R.median(),1),'保有中央h',round(d.median()/60,1),'最長日',round(d.max()/1380,1),'二重',int((T.i.values[1:]<T.k.values[:-1]).sum()))
        sys.exit()
    F={}
    AC='--acct' in sys.argv
    for tf in TFS:
        for ema in(False,True): T,D,_,_=run(tf,ema);F[tf,ema]=(T,D);AC or line(f'{tf} EMA{"あり" if ema else "なし"}',T,D)
    for tf in(() if AC else TFS):
        for ema in(False,True):
            T,D=F[tf,ema]
            for nm,s in(('買い',1),('売り',-1)):
                q=T[T.側==s];r=q.損益/q.R;w=q.損益>0;print(tf,'EMA' if ema else 'なし',nm,len(q),f'勝率{w.mean()*100:.1f}% 勝{q.損益[w].mean()*10:.0f} 負{q.損益[~w].mean()*10:.0f} PF{q.損益[w].sum()/-q.損益[~w].sum():.2f} 計{r.sum():.1f}R',r.groupby(t[q.i].year).sum().round(1).tolist())
    for tf in(() if AC else TFS):
        for ema in(False,True):
            g=lambda **a:(lambda q:round(float(q[1].sum()),1))(run(tf,ema,**a));print(tf,'EMA' if ema else 'なし','合計R 主',round(float(F[tf,ema][1].sum()),1),'費用0',g(sp=0.,sl_=0.),'1分遅れ',g(delay=1),'バッファー0',g(buf=0.),'0.5',g(buf=.5),'10本の境界',g(far=10))
    print('口座(1,000万円、失格で停止)')
    for tf in TFS:
        for ema in(False,True):
            T=F[tf,ema][0];assert abs((T.損益/T.R).sum()-F[tf,ema][1].sum())<3,(tf,(T.損益/T.R).sum(),F[tf,ema][1].sum())
            for nm,a in(('1%',(.01,0.)),('0.5%',(.005,0.)),('固定0.1lot',(0.,.1))):
                m,L_,p,dd,wd,wy,k,cl=account(T,*a);print(tf,'EMA' if ema else 'なし',nm,'失格' if wy else '完走',{0:'',1:'日次5%',2:'全体10%'}[wy],str(t[min(k,n-1)])[:10],'月',len(m),'2%達成',int((m>=.02).sum()),'マイナス',int((m<0).sum()),'月平均%',round(m.mean()*100,2) if len(m) else '-','MaxDD%',round(dd*100,1),'1日の最大損失%',round(wd*100,1),'lot中央',round(np.median(L_),2),'最小lot適用',cl)
    why.write('user_ch',[why.report(f'20/10本チャネル {tf} EMA{"あり" if e else "なし"}',why.norm_(pd.Series(F[tf,e][1],DS))) for tf in('1時間','4時間','日足') for e in(False,True)],' user_ch.py。')
    pickle.dump({k:v for k,v in F.items()},open(S+'user_ch.pkl','wb'))
