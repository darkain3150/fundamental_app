"""58巡目: 候補の合図を、ティックから別コードで組み直す(r5〜r57 の計算は使わない)。
決まり(値は全部ここにある):
 節目 = UTCの30分ごと。直前30分に気配があり、節目から5秒以内に次の気配があるものだけ。値は節目の直前の中値。
 1日 = ニューヨーク17:00で区切る。N = 前日までの20日の真の値幅の平均。
 形A(抜け): 過去 48・96・240・480・960 節目の高安を抜けたら向きを持ち、範囲の真ん中を反対へ割ったら0。5つの平均 u(ドル建て)、y(円建て)。
   A1=(u+y)/2  A2=|u|>=0.6 の時だけ u  A3=u×(値幅が荒い時は小さく、0.5〜2倍、0.5刻み)。大きさは /N と 1/Z で割って足す。
 形B(夜昼): ニューヨーク13:30〜翌8:20 は買い。8:20〜13:30 は、直前の夜にBidが下がった時だけ売り。大きさは建てた日の N で割る。
 指標の60分前〜30分後と UTC 00:00〜00:03: 形Aはその節目で変わる持ち高を0に、形Bはその区間を休む。"""
import os,sys,glob,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
R=os.environ['XAU_WORK'].rstrip('/')+'/';NYZ='America/New_York';HALF=1800000;FIVE=300000;OUT=R+'rb_sig.npz'
FILES=sorted(f for f in glob.glob(R+'duka/npz/2*.npz') if '.tmp' not in f)
def scan(f):
    z=np.load(f);t=z['t'].astype('int64');a=z['a'].astype('int64');b=z['b'].astype('int64');m=a+b;k=t//FIVE;s=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);e=np.r_[s[1:],len(t)]-1
    return pd.DataFrame(dict(k=k[s],t0=t[s],bo=b[s],bc=b[e],mc=m[e]/2,mh=np.maximum.reduceat(m,s)/2,ml=np.minimum.reduceat(m,s)/2))
def newsstop(ms,extra=()):
    import events                                             # 日程の読み取りだけ共用(公式の日付の抽出)
    ev=(pd.DatetimeIndex(list(events.events().t)+list(extra))-pd.Timedelta(hours=7)).tz_localize(NYZ).tz_convert('UTC');x=np.zeros(len(ms),bool)
    for v in ev.tz_localize(None).to_numpy('datetime64[ms]').astype('int64'): x|=(ms>=v-3600000)&(ms<=v+1800000)
    return x|(ms%86400000<=180000)
def ny(ms): return pd.to_datetime(ms,unit='ms',utc=True).tz_convert(NYZ).tz_localize(None)
def breakout(x,n):
    """過去n節目の高安。戻り: 向き"""
    from collections import deque
    need=int(n*.8);q=deque(maxlen=n);out=np.zeros(len(x));s=0
    for i,v in enumerate(x):
        good=[z for z in q if z==z] if n<=96 else None
        if good is None: cnt=len(q)-breakout.nan(q);ok=cnt>=need;hi,lo=(np.nanmax(q),np.nanmin(q)) if ok else (0,0)
        else: ok=len(good)>=need;hi,lo=(max(good),min(good)) if ok else (0,0)
        if v!=v or not ok: s=0
        else:
            mid=(hi+lo)/2
            if s>0 and v<mid or s<0 and v>mid: s=0
            if v>hi: s=1
            elif v<lo: s=-1
        out[i]=s;q.append(v)
    return out
breakout.nan=lambda q:int(np.isnan(np.fromiter(q,float)).sum())
def bo(a): return breakout(*a)
def build(as_before,F=None,jp=None,extra=()):
    """as_before=True: 元の計算と同じく、週のファイルの境目(月曜 00:00 UTC)の節目を落とす。False: 落とさない(本番と同じ)"""
    with ProcessPoolExecutor(4) as P:
        F=pd.concat(P.map(scan,FILES) if F is None else [F]).sort_values('k').reset_index(drop=True);assert F.k.is_unique
        F['h']=F.k//6;G=F.groupby('h').agg(t0=('t0','first'),p=('mc','last'),hi=('mh','max'),lo=('ml','min'));nx=G.t0.reindex(G.index+1).values;g=(G.index.values+1)*HALF
        ok=nx-g<=5000                                          # 次の30分の最初の気配が5秒以内
        if as_before: ok&=~((g//86400000+3)%7==0)|(g%86400000!=0)   # 月曜 00:00 UTC
        S=G[ok].copy();S['g']=g[ok];S=S.reset_index(drop=True);n=ny(S.g.values);S['day']=(n+pd.Timedelta('6h59min')).normalize()
        D=S.groupby('day').agg(h=('hi','max'),l=('lo','min'),c=('p','last'));pc=D.c.shift();tr=np.maximum(D.h,pc)-np.minimum(D.l,pc);N=tr.rolling(20).mean();Np=N.shift();S['N']=Np.reindex(S.day).values
        J=pd.concat([pd.read_csv(f,usecols=['timestamp','close']) for f in (jp or sorted(glob.glob(R+'fx/usdjpy_*.csv')))]).drop_duplicates('timestamp').sort_values('timestamp');J['timestamp']+=60000
        jy=pd.merge_asof(S[['g']],J.rename(columns=dict(timestamp='g')).astype(dict(g='int64')),on='g',tolerance=HALF).close.values
        ns=(48,96,240,480,960);B=list(P.map(bo,[(S.p.values/1000,k) for k in ns]+[(S.p.values/1000*jy,k) for k in ns]))
    u,y=np.mean(B[:5],0),np.mean(B[5:],0);v=(S.hi-S.lo).rolling(48,min_periods=40).mean();rough=(v.rolling(960,min_periods=700).mean()/v).clip(.5,2);k3=np.round(rough.values*2)/2
    A=[(u+y)/2,np.where(abs(u)>=.6,u,0),np.where(np.isfinite(k3),u*np.nan_to_num(k3),0)];stop=newsstop(S.g.values,extra);Nv=S.N.values;Nf=S.N.ffill().values;Z=np.load(R+'rb_const.npy');tot=np.zeros(len(S))
    for x,z in zip(A,Z[:3]):
        cur=0.;h=np.zeros(len(x))
        for i,w in enumerate(np.where(np.isfinite(Nv),x,0)):
            if w!=cur: cur=0. if stop[i] else w
            h[i]=cur
        tot+=np.where(Nf>0,h/np.where(Nf>0,Nf,1),0)/z
    ms=F.k.values*FIVE;i=np.searchsorted(S.g.values,ms,side='right')-1;a=np.where(i>=0,tot[np.maximum(i,0)],0)
    q=ny(ms);mi=q.hour.values*60+q.minute.values;day=(q+pd.Timedelta('6h')).normalize();Nd=Np.reindex(day.unique().sort_values(),method=None).ffill().reindex(day).values;st5=newsstop(ms,extra)
    day_=(mi>=500)&(mi<810);b=np.zeros(len(F));start=0;pre=0.;cur=0.
    for i in range(len(F)):
        if i==0 or day_[i]!=day_[i-1]:
            mv=np.sign(F.bc.values[i-1]-F.bo.values[start]) if i else 0.;start=i;w=(-1. if mv<0 else 0.) if day_[i] else 1.
            cur=0. if st5[i] or not Nd[i]>0 else w/Nd[i]
        b[i]=cur
    return F,ms,a/Z[3],b/Z[4],st5,Z
if __name__=='__main__':
    import io,contextlib
    import r56,r22,r13,r15
    z=[r22.sd(r15.day(r13.pnl(b)[0])) for b in r22.bases()];sc=r56.cut(r15.day(r56.grid(r56.R_[0],r56.R_[1])[0])).std()*252**.5;np.save(R+'rb_const.npy',np.array(z+[r56.s0,r56.s3,sc]));print('固定した割る数',np.load(R+'rb_const.npy'))
    for ab in(True,False):
        F,ms,a,b,st,Z=build(ab);T0=pd.Series(r56.SM/Z[5],index=r56.r23.TS);T1=pd.Series((a+b)/Z[5],index=ms);x=pd.concat([T0,T1],axis=1);d=(x[0]-x[1]).abs();sz=x[0].abs().max()
        print('元と同じ節目' if ab else '境目も使う','足',len(T0),len(T1),'片方だけの足',int(x.isna().any(axis=1).sum()),'違う足',int((d>1e-9*sz).sum()),'最大の差/最大の持ち高',round(float(d.max()/sz),4),'相関',round(float(x[0].corr(x[1])),6))
        q=d[d>1e-9*sz];print('  違う足の月',q.groupby(pd.to_datetime(q.index,unit='ms').to_period('M')).size().sort_values(ascending=False).head(5).to_dict());np.savez(OUT.replace('.npz','_same.npz' if ab else '.npz'),ms=ms,w=(a+b)/Z[5],a=a/Z[5],b=b/Z[5],st=st)
    print('終了')
