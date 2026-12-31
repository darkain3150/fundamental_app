"""38巡目: 発表の後、上海の昼、ロンドン午後の値決めの前後。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,events,r15,r25,r32
from r26 import *
TS=r23.TS;loc=lambda z:(lambda t:t.hour.values*60+t.minute.values)(pd.to_datetime(TS,unit='ms',utc=True).tz_convert(z));SHA,LON=loc('Asia/Shanghai'),loc('Europe/London')
F={'上海の昼の買い':(SHA,540,360,1.),'値決めの前の売り':(LON,840,60,-1.),'値決めの後の買い':(LON,900,60,1.)}
def tm(k,j=0): m,a,w,d=F[k];return sim(np.where((m-a-5*j)%1440<w,d,0.),O,H,L,C,ST,NN,200.)
def ev():
    x=events.events();x=x[x.n!='FOMC'];t=(pd.DatetimeIndex(x.t)-pd.Timedelta(hours=7)).tz_localize('America/New_York').tz_convert('UTC').tz_localize(None).values.astype('datetime64[ms]').astype(np.int64);o=[]
    for q in np.unique(t):
        i=np.searchsorted(TS,q)
        if i>=len(TS) or TS[i]!=q: continue      # 発表の時刻に足がない日(休場)は使わない
        e=np.searchsorted(TS,q+1800000)          # 9:00 の足。向きは、その直前の終値まで
        n=e
        while n<len(TS) and ST[n]: n+=1
        x_=n
        while x_<len(TS) and mn[x_]<1015 and TS[x_]-q<12*3600000: x_+=1
        if x_>n and x_<len(TS): o.append((n,x_,np.sign(C[e-1]-O[i])))
    return o
E_=ev()
def nw(j=0):
    w=np.zeros(len(C));s=np.array([e[2] for e in E_])
    if j: s=np.concatenate([np.zeros(j),s[:-j]])
    for (a_,z,_),v in zip(E_,s): w[a_:z]=v
    return sim(w,O,H,L,C,ST,NN,200.)
go=lambda k,j=0:nw(j) if k=='発表の後に続く' else tm(k,j)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);B=n(R0)+n(grid(r3,b3)[0]);b=f(r15.day(B));print('今の組',b,'\n発表',len(E_),'向きなし',sum(e[2]==0 for e in E_),'入る時刻(NY分)',pd.Series([mn[e[0]] for e in E_]).value_counts().to_dict())
    with ProcessPoolExecutor(4) as P:
        for k,m in(('発表の後に続く',41),*((k,288) for k in F)):
            r,q_,o,c=go(k);y=r25.day(r);g=f(y);s=np.where(np.diff(np.append(0,np.sign(o)))!=0)[0];s=s[o[s]!=0];d=pd.Series(1,index=r23.UD[s]).sort_index();cn=sum(len(d[a_:z]) for a_,z in(SG['選1'],SG['選2']));T=np.array(list(P.map(sc,[(k,j) for j in range(m)],chunksize=4)));p=(T[1:,0]<T[0,0]).mean();ok=g['選1']>0 and g['選2']>0 and p>=.95 and cn>=20
            print(k,'建てた',c,'選ぶ2区間',cn,g,'順位',round(p*100,1),round((T[1:,1]<T[0,1]).mean()*100,1),'費用後の平均pips',round(float(np.sum(r*NN))/max(c,1)/100,1),'★選' if ok else ('判定不能' if cn<20 else ''))
            if ok: t=f(r15.day(B+n(grid(r,q_)[0])));print('   足した組',t,'★組' if t['全']>b['全'] and sum(t[z]>b[z] for z in('確1','確2','最後'))>=2 else '',flush=True)
    print('終了')
