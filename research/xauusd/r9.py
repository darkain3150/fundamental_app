"""9巡目: 時間や保有の長さが重ならない形。決めごとは TICK_RESULTS.md。使い方: r9.py"""
import numpy as np,pandas as pd,r7,events
from concurrent.futures import ProcessPoolExecutor
NS=200;M=r7.table();ny=pd.to_datetime(M.ts,unit='ms',utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None);ld=pd.to_datetime(M.ts,unit='ms',utc=True).dt.tz_convert('Europe/London');LH=(ld.dt.hour*100+ld.dt.minute).values
HM=M.hm.values;DAYV=M.day.values;p=M.p.values;e=M.e.values
d=M.groupby('day').agg(h=('hi','max'),l=('lo','min'),c=('p','last'));pc=d.c.shift();N=np.maximum(d.h,pc).sub(np.minimum(d.l,pc)).rolling(20).mean();f=lambda s:s.shift().reindex(M.day).values.astype(float)
RG=f((d.h-d.l).rolling(14).mean())/2;N2=f(2*N);TR=f(sum(np.sign(d.c-d.c.shift(n)) for n in(20,60,120)));ok3=f(sum(d.c.shift(n).notna().astype(int) for n in(20,60,120)))==3
UP=(TR>=1)&ok3;DN=(TR<=-1)&ok3   # 3つの符号の和が正=2つ以上が上(引き分けはほぼない)
last=(M.day!=M.day.shift(-1)).values
def band(a,b):
    """始まり a、終わり b(ニューヨーク)。戻り: 買いの条件, 売りの条件, 買いの終わり, 売りの終わり"""
    t=(HM//100*60+HM%100-(a//100*60+a%100))%1440;L=(b//100*60+b%100-(a//100*60+a%100))%1440;u=t<=L;g=pd.DataFrame(dict(day=M.day,t=t,p=p,n=M.n,pv=M.pv))[u];ok=g.groupby('day').t.transform('first')==0;g=g[ok]
    G=g.groupby('day');o=G.p.transform('first');mv=(g.p/o-1).abs();n0=G.n.transform('first');v0=G.pv.transform('first');vw=(G.pv.cumsum()-v0+o)/(G.n.cumsum()-n0+1)
    W=mv.groupby([g.day,g.t]).first().unstack().rolling(14).mean().shift(1);s=W.stack().reindex(pd.MultiIndex.from_arrays([g.day,g.t])).values
    U,D=np.maximum(o*(1+s),vw),np.minimum(o*(1-s),vw);z=lambda x:pd.Series(x,index=g.index).reindex(M.index)
    end=(g.t==L)|~G.cumcount(ascending=False).astype(bool);inn=(g.t>0)&~end
    r=lambda x:z(x).fillna(False).astype(bool).values
    return r((g.p<D)&inn),r((g.p>U)&inn),r((g.p>=D)|end)|last,r((g.p<=U)|end)|last
def at(h): return HM==h
def ideas(i):
    if i==0: op=at(1830);return [('日足の流れ',1,op&UP,N2,op&~UP,None),('日足の流れ',-1,op&DN,N2,op&~DN,None)]
    if i==1:
        op=at(1830);x=np.sign(d.c.diff());m=d.c.rolling(50).mean();b=f(((x==-1)&(x.shift()==-1)&(x.shift(2)==-1)&(d.c>m)).astype(float))==1;s=f(((x==1)&(x.shift()==1)&(x.shift(2)==1)&(d.c<m)).astype(float))==1
        return [('流れの中の押し',1,op&b,N2,op&(f((d.c>d.h.shift()).astype(float))==1),'5日'),('流れの中の押し',-1,op&s,N2,op&(f((d.c<d.l.shift()).astype(float))==1),'5日')]
    if i==2:
        j=at(1000)&np.append(False,HM[:-1]==930);o=np.append(np.nan,p[:-1]);en=at(1600)|last
        return [('寄付き30分',1,j&(p>o),p-M.lo.values,en,None),('寄付き30分',-1,j&(p<o),M.hi.values-p,en,None)]
    if i==3: return [('フィックス',1,LH==1500,RG,(LH==1700)|last,None),('フィックス',-1,LH==1030,RG,(LH==1500)|last,None)]
    if i==4:
        E=events.events();E=set((E.t[E.n!='FOMC']-pd.Timedelta('7h')).dt.normalize()[(E.t-pd.Timedelta('7h')).dt.strftime('%H:%M')=='08:30']);k=ny.dt.normalize().isin(E).values;q=pd.Series(np.where(at(830),p,np.nan)).groupby(M.day).ffill().values;j=at(930)&k&~M.stop.values;print('指標日の節目',j.sum(),'止まっている',(at(930)&k&M.stop.values).sum(),flush=True);en=at(1630)|last
        return [('指標後の続き',1,j&(p>q),RG,en,None),('指標後の続き',-1,j&(p<q),RG,en,None)]
    if i==5: return [('流れの向きの時刻持ち',1,at(1830)&UP,RG,at(300)|last,'なし'),('流れの向きの時刻持ち',-1,at(300)&DN,RG,at(1630)|last,'なし')]
    a,b,n=((300,800,'騒音帯戻り・欧州'),(2000,300,'騒音帯戻り・アジア'))[i-6];B,S,xb,xs=band(a,b);return [(n,1,B,RG,xb,'なし'),(n,-1,S,RG,xs,'なし')]
def one(i):
    O=[];L_=[]
    for nm,dr,c,S,E,opt in ideas(i):
        S=np.nan_to_num(np.asarray(S,float));en=E
        nos=opt=='なし'   # 元の形に損切りがないもの(幅はロットの基準)
        def sm(I,s,ser=True):
            if opt!='5日':
                z=r7.sim(M,dr,I,s*(100 if nos else 1),en,ser)
                if nos and len(z): z['S']=z.S/100
                return z
            o=[];free=-1
            for a,b in zip(I,s):
                if ser and a<free: continue
                E2=en.copy();k=np.searchsorted(M.ts.values,M.ts.values[a]+7*86400000-3600000);E2[min(k,len(M)-2)]=True;z=r7.sim(M,dr,[a],[b],E2,False)
                if len(z): o.append(z);free=np.searchsorted(M.ts.values,z.to.iloc[0])
            return pd.concat(o)
        I=r7.first(np.asarray(c,bool)&~M.stop.values,None,E,S);z=sm(I,S[I]);z['rep']=-1;L=[z];i0=np.searchsorted(M.ts.values,z.ti.values)
        for k in range(NS):
            g=i0+k+1;m=g<len(M)-3;y=sm(g[m],z.S.values[m],False);y['rep']=k;L.append(y)
        Z=pd.concat(L);Z['k']=nm;Z['u']='買' if dr>0 else '売';seg=lambda z,R:[z[(z.ti>=pd.Timestamp(a).value//10**6)&(z.ti<pd.Timestamp(b).value//10**6)] for a,b in R]
        F=lambda R:' '.join(f'{g.q.mean()/100:+.1f}/{g.q1.mean()/100:+.1f}/{g.qr.mean()/100:+.1f}({len(g)})' for g in seg(z,R));A=pd.concat(seg(z,r7.SEL)).q.mean();B=np.array([pd.concat(seg(Z[Z.rep==k],r7.SEL)).q.mean() for k in range(NS)]);pc_=(B<A).mean()
        good=lambda R:all(len(g) and g.q.mean()>0 and g.q1.mean()>0 for g in seg(z,R));a=good(r7.SEL) and pc_>=.95;h=(z.to-z.ti)/3.6e6
        L_.append(f"{nm}{Z.u.iloc[0]} 合図{int(np.asarray(c,bool).sum())} 選ぶ {F(r7.SEL)} 順位{pc_*100:.0f}% | 確かめる {F(r7.CON)} | 最後 {F(r7.FIN)} | 勝率{(z.q>0).mean()*100:.0f} 保有h {h.median():.1f}/{h.max():.1f} S {z.S.median()/100:.0f} {'★選' if a else ''}{'★確' if a and good(r7.CON) else ''}");O.append(Z)
    return pd.concat(O),'\n'.join(L_)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P:
        O=[]
        for Z,s in P.map(one,range(8)): print(s,flush=True);O.append(Z)
    pd.concat(O).to_parquet(r7.D+'r9.pq');print('終了')
