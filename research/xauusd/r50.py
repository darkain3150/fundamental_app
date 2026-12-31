"""50巡目: 休止をまたぐ買い。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r15,r25,r32
from r26 import *
wd=r23.ny.dayofweek.values;D5=r23.ny
def pos(k,j=0):
    m=(mn-1010-5*j)%1440;w=m<105;st=pd.DatetimeIndex(D5-pd.to_timedelta(m,'min')).dayofweek.values      # 建てた曜日
    # 週末をまたぐ時、日曜の足から戻ると始まりは日曜になる。日曜 18:35 前の足は金曜の建て玉の続き
    we=(st==4)|((st==6)&w);return np.where(w&((k==1)|(we if k==3 else ~we)),1.,0.)
go=lambda k,j=0,c=200.:sim(pos(k,j),O,H,L,C,ST,NN,c)
def sc(a): y=r25.day(go(*a)[0]);return sh(cut(y)),sh(y)
def sw(o,rate):
    d=r23.ny+pd.Timedelta('7h');u=d.tz_localize(None).normalize().values.astype('datetime64[D]').astype(int);n=np.append(0,np.diff(u));return -np.append(0,o[:-1])*np.append(0,C[:-1])*n/365*rate    # 17:00 で変わる日
if __name__=='__main__':
    n=lambda R:R/cut(r15.day(R)).std();R0,_,_=base();r3,b3,_,_=r32.go(3);T=n(R0)+n(grid(r3,b3)[0]);t0=f(r15.day(T));print('今の組',t0)
    with ProcessPoolExecutor(4) as P:
        for k,nm in((1,'毎日'),(2,'平日だけ'),(3,'週末だけ')):
            r,b,o,c=go(k);y=r25.day(r);g=f(y);en=np.where((o!=0)&(np.append(0,o[:-1])==0))[0];q=pd.Series(1,index=r23.UD[en]).sort_index();cn=sum(len(q[a:z]) for a,z in(SG['選1'],SG['選2']));X=np.array(list(P.map(sc,[(k,j) for j in range(288)],chunksize=12)));p=(X[1:,0]<X[0,0]).mean();t=f(r15.day(T+n(grid(r,b)[0])));ok=g['選1']>0 and g['選2']>0 and p>=.95 and cn>=20
            print(nm,'建てた',c,len(en),'選ぶ2区間',cn,g,'順位',round(p*100,1),round((X[1:,1]<X[0,1]).mean()*100,1),'費用0',f(r25.day(go(k,0,0.)[0])),'\n   スワップ3%',f(r25.day(r+sw(o,.03))),'6%',f(r25.day(r+sw(o,.06)))['全'],'今の組との相関',round(cut(y).corr(cut(r15.day(T))),2),'\n   足した組',t,('★選'+('★組' if t['全']>t0['全'] and sum(t[z]>t0[z] for z in('確1','確2','最後'))>=2 else '')) if ok else '',flush=True)
    print('終了')
