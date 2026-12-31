"""19巡目: 抜けの持ち方だけを変える。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,r9,r13,r15,r17,acct11 as a,port9
from concurrent.futures import ProcessPoolExecutor
M=r9.M;p=M.p.values.astype(float);HM=M.hm.values;NS=(48,96,240,480,960)
def rules():
    U=[r17.latch(p/1000.,n) for n in NS];J=p/1000.*r17.fx('usdjpy');Y=[r17.latch(J,n) for n in NS];u=np.mean(U,0);y=np.mean(Y,0)
    yield '長さをならす','ドル',u
    yield '長さをならす','ドルと円',(u+y)/2
    yield 'そろった時だけ','ドル',np.where(np.abs(u)>=.6,u,0)
    N=pd.Series(r13.N).ffill().values;v=(M.hi-M.lo).rolling(48,min_periods=40).mean();lv=v.rolling(960,min_periods=700).mean();s=np.round((lv/v).clip(.5,2).values*2)/2;yield '荒い時に減らす','ドル',np.where(np.isfinite(s),u*s,0)
    r=pd.Series(p).rolling(240,min_periods=192);h,l=r.max().shift().values,r.min().shift().values;w=np.zeros(len(p));c=0;k=0;last=0.
    for i in range(len(p)):
        if not(np.isfinite(h[i]) and N[i]>0): c=0
        elif c and c*(p[i]-last)<=-2*N[i]: c=0          # 最後に足した値から2N逆行で全部閉じる
        elif c and p[i]*c<c*(h[i]+l[i])/2: c=0
        elif c and k<4 and c*(p[i]-last)>=.5*N[i]: k+=1;last=p[i]
        if c==0:
            if p[i]>h[i]: c,k,last=1,1,p[i]
            elif p[i]<l[i]: c,k,last=-1,1,p[i]
        w[i]=c*k/4
    yield '伸びた時に足す','ドル240',w
    w=r17.latch(p/1000.,240);o=np.zeros(len(w));act=(HM>=300)&(HM<=1200);c=0
    for i in range(len(w)):
        if w[i]==0 or w[i]!=c: c=0
        if c==0 and w[i]!=0 and act[i] and (p[i]>h[i] or p[i]<l[i]): c=w[i]
        o[i]=c
    yield '欧米の時間の抜けだけ','ドル240',o
if __name__=='__main__':
    sh=port9.sh;SG=port9.SEG
    with ProcessPoolExecutor(4) as P: O=list(P.map(r15.one,rules()))
    for k,n,r,b,r1,_,g,pc in O:
        y=r15.day(r);sd=pd.concat([y[q:s] for q,s in(SG['選1'],SG['選2'])]).std()*252**.5
        print('==',k,n,{s:round(float(v),2) for s,v in g.items()},'順位',round(pc*100),'30分遅れ',round(float(sh(r15.day(r1))),2),'★選' if g['選1']>0 and g['選2']>0 and pc>=.95 else '');T=[]
        for t in(10,15,20):
            D=a.day(r[:,None],b[:,None],np.ones(1)*t/sd)
            for m in(0,1): T.append(dict(揺れ=t,ロット='余裕' if m else '一定',**a.many(D,m,1),**a.boot(D,m,1,5000)))
        print(pd.DataFrame(T).to_string(),flush=True)
    print('終了')
