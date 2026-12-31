"""T039 ユーザー指定: 米国午後のH1フェイクブレイク。1時間足は1分足から直接作る。 --count は損益を見ない。
指定: stdev(10)<0.65*stdev(60)、5本以内のフェイクブレイク、逆向きの強い包み足なし、両方成立なら見送り、月〜金17:00〜22:59、23:00決済(短い日は早く)、SL 2ATR、TP 1.5ATR。
補った値: ATR14(単純平均)、stdevは終値、短い日はその日の最後の足の5分前に決済、同時に1つだけ持つ。"""
import os;os.environ['XAU_TF']='60'
from free import *
import why
M=Free();o,h,l,c=M.raw[:4];t=pd.DatetimeIndex(M.b.A.d.srv);n=len(o);no=M.no;dm=M.dm;DS=M.ds
hr=t.floor('h');cut=np.r_[0,np.flatnonzero(hr[1:]!=hr[:-1])+1];H=pd.DataFrame(dict(t=hr[cut],o=o[cut],h=np.maximum.reduceat(h,cut),l=np.minimum.reduceat(l,cut),c=c[np.r_[cut[1:],n]-1]));H['i']=np.r_[cut[1:],n]   # i=次の足の始まり
day=t.normalize();mi=np.asarray(t.hour*60+t.minute);dcut=np.r_[0,np.flatnonzero(day[1:]!=day[:-1])+1];dend=np.r_[dcut[1:],n]-1;DL=pd.DataFrame(dict(h=np.maximum.reduceat(h,dcut),l=np.minimum.reduceat(l,dcut),last=mi[dend],i=dcut),index=day[dcut])
short=DL['last']<23*60;exm=pd.Series(np.where(short,DL['last']-5,23*60),DL.index)
def sig(atr=14,sd='終値',fb='5本以内',eng=0.,vol=True,brk=True,en=True):
    x=H.c if sd=='終値' else H.c.diff();v=x.rolling(10).std(ddof=0)<.65*x.rolling(60).std(ddof=0)
    pc=H.c.shift();tr=np.maximum(H.h,pc)-np.minimum(H.l,pc);A=tr.rolling(atr).mean()
    d=H.t.dt.normalize();pre=DL[['h','l']].shift();PH,PL=pre.h.reindex(d).values,pre.l.reindex(d).values
    up,dn=np.zeros(len(H),bool),np.zeros(len(H),bool)
    for k in range(5 if brk else 24):
        same=(d.shift(k)==d).values;hh,ll,cc=H.h.shift(k).values,H.l.shift(k).values,H.c.shift(k).values
        up|=same&(hh>PH)&((cc<PH) if fb=='同じ足' else True);dn|=same&(ll<PL)&((cc>PL) if fb=='同じ足' else True)
    ins=(H.c.values<PH)&(H.c.values>PL);bd=H.c-H.o;pb=bd.shift();po,pcl=H.o.shift(),H.c.shift();big=bd.abs()>=eng*A
    bull=(bd>0)&(pb<0)&(H.c>=po)&(H.o<=pcl)&big;bear=(bd<0)&(pb>0)&(H.c<=po)&(H.o>=pcl)&big
    B=dn&ins;S=up&ins
    if vol: B=B&v.values;S=S&v.values
    if en: B=B&~bear.values;S=S&~bull.values
    return B&~S,S&~B,B&S,A.values
def run(p={},delay=0,once=False,news=True,sp=.3,sl_=.05,h0=17):
    B,S,both,A=sig(**p);T=[];free=0;D=np.zeros(len(DS));cs=dict(合図=0,停止=0,時間外=0,保有中=0,両方=0)
    for j in np.flatnonzero((B|S|both)&np.isfinite(A)):
        i=H.i.values[j]
        if i>=n: continue
        d=day[i]
        if d!=H.t[j].normalize() or not h0*60<=mi[i]<23*60 or d.weekday()>4: continue
        i+=delay;x=exm[d]
        if both[j]: cs['両方']+=1;continue
        cs['合図']+=1
        if i>=n or day[i]!=d or mi[i]>=x: cs['時間外']+=1;continue
        if news and no[i]: cs['停止']+=1;continue
        if i<free: cs['保有中']+=1;continue
        if once and T and T[-1][5]==d: continue
        s=1 if B[j] else -1;e=o[i]+(sp+sl_ if s>0 else -sl_);sl,tp=e-2*A[j]*s,e+1.5*A[j]*s;k=i;w='';f=0. if s>0 else sp
        while True:
            if day[k]!=d: q=c[k-1]+f-sl_*s;k-=1;w='時刻';break
            if mi[k]>=x: q=o[k]+f-sl_*s;w='時刻';break
            lo,hi,op=l[k]+f,h[k]+f,o[k]+f
            if (lo<=sl if s>0 else hi>=sl): q=((min(op,sl) if s>0 else max(op,sl)) if k>i else sl)-sl_*s;w='損切り';break
            if (hi>=tp if s>0 else lo<=tp): q=tp;w='利確';break
            k+=1
        T.append((s,i,k,s*(q-e),2*A[j],d,w));free=k+1
        if dm[i]>=0: D[dm[i]]+=s*(q-e)/(2*A[j])
    T=pd.DataFrame(T,columns='側 i k 損益 R 日 理由'.split());return T[dm[T.i]>=0],D,cs
def line(nm,T,D):
    y=pd.Series(D,DS).groupby(DS.year).sum().round(1).tolist();w=T.損益>0;pf=T.損益[w].sum()/-T.損益[~w].sum();r=T.損益/T.R
    print(f"{nm} | 回数{len(T)} 買{(T.側>0).sum()} 売{(T.側<0).sum()} 勝率{w.mean()*100:.1f}% 勝pips{T.損益[w].mean()*10:.0f} 負pips{T.損益[~w].mean()*10:.0f} PF{pf:.2f} 年別R{y} 計{r.sum():.1f}")
if __name__=='__main__':
    T,D,cs=run()
    if '--count' in sys.argv:
        print(cs,'約定',len(T),'年',T.日.dt.year.value_counts().sort_index().to_dict(),'買/売',(T.側>0).sum(),(T.側<0).sum(),'保有中央h',((T.k-T.i)/60).median(),'曜日',T.日.dt.weekday.value_counts().sort_index().to_dict())
        z=DL[short&(DL.index>='2023-01-01')&(DL.index<'2026-01-01')];print('短い日',len(z),[f'{a:%y-%m-%d} {b//60}:{b%60:02d}' for a,b in zip(z.index,z['last'])]);print('ATR中央$',T.R.median()/2,'期間',DS[0],DS[-1],'翌日持ち越し',(day[T.k]!=day[T.i]).sum(),'短い日の取引',T.日.isin(z.index).sum())
        for k in ('vol','brk','en'): print(k,'を外した約定',len(run(p={k:False})[0]))
        sys.exit()
    line('主の読み',T,D)
    for nm,q in (('買いだけ',T[T.側>0]),('売りだけ',T[T.側<0])): line(nm,q,np.bincount(dm[q.i],q.損益/q.R,len(DS)))
    print('決済',T.groupby('理由').損益.agg(['size','mean']).round(2).to_dict())
    for nm,a in {'費用0':dict(sp=0.,sl_=0.),'1分遅れ':dict(delay=1),'1日1回':dict(once=True),'19時から(米国東部の正午以降)':dict(h0=19),'指標前後も売買':dict(news=False),'ATR10':dict(p=dict(atr=10)),'ATR20':dict(p=dict(atr=20)),'stdevは1時間の変化':dict(p=dict(sd='変化')),'同じ足で抜けて戻る':dict(p=dict(fb='同じ足')),'包み足は実体0.5ATR以上':dict(p=dict(eng=.5)),'値幅の条件なし':dict(p=dict(vol=False)),'5本以内の条件なし':dict(p=dict(brk=False)),'包み足の条件なし':dict(p=dict(en=False))}.items(): q=run(**a);line(nm,q[0],q[1])
    s=why.norm_(pd.Series(D,DS));m=pd.Series(D,DS).groupby(DS.to_period('M')).sum();z=T.groupby(T.日.dt.to_period('M')).size().reindex(m.index);print('月',len(m),'取引のない月',z.isna().sum(),'マイナス月',(m<0).sum());print(why.brief(s),why.gate(s));why.write('user_fb',[why.report('米国午後のH1フェイクブレイク(主の読み)',s)],' user_fb.py。')
    T.to_csv('user_fb_trades.csv',index=False)
