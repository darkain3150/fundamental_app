"""98巡目: 発表の直後の向きに数日持つ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,base,ext2,r60,events,rb_sig as g
from concurrent.futures import ProcessPoolExecutor
from r64 import pnl
def make(d,E):
    z=g.ny(d['ms']);z=pd.DatetimeIndex(z.tz_localize(None) if z.tz is not None else z)+pd.Timedelta('7h');t=z.values;C=d['C'].astype(float);N=np.nan_to_num(d['N']).astype(float);w=np.zeros(len(C)+5*276+2);used=0;X=[]
    for e in np.sort(E.t.values.astype('datetime64[ns]')):
        a=np.searchsorted(t,e-np.timedelta64(5,'m'));b=np.searchsorted(t,e+np.timedelta64(35,'m'))
        if a<1 or b>=len(t) or t[b]-e>np.timedelta64(60,'m') or e-t[a]>np.timedelta64(10,'m') or N[b]<=0: continue
        m=np.clip((C[b-1]-C[a-1])/(.5*N[b]),-1,1);used+=1;X.append(m)
        for h in(1,2,3,5): w[b:b+h*276]+=m/N[b]/4
    return w[:len(C)],(used,len(E),round(float(np.mean(np.abs(X))),2),round(float(np.mean(np.array(X)>0)),2))
if __name__=='__main__':
    dff,D,U,V,W=base.get();ext2.dff,ext2.D=dff,D;E0=pd.concat([r60.ev_old(),events.events()]).drop_duplicates();S={};y=lambda k:pd.to_datetime(D[k]['ms'][[0,-1]],unit='ms')
    for k in D:
        a,b=y(k);S[k],q=make(D[k],E0[(E0.t>=a)&(E0.t<=b)]);print(k,a.date(),b.date(),'使った発表/全部/大きさの平均/上の割合',q)
    sd=lambda w:pnl(D['old'],w,dff,ext2.A0,ext2.A2,.0053,True).std();cs=1/sd(S['old'])
    ext2.rep('逆側(合否に使わない)',{k:-S[k] for k in D});o,seg,v=ext2.rep('1 単独',S);b=ext2.rep('元の組',W);r=ext2.rep('2 足す',{k:W[k]+cs*S[k] for k in D})
    q=[pnl(D['now'],x,dff,'2023-04-01','2026-12-01',200.) for x in(S['now'],W['now'])];print('1と組の相関',round(float(q[0].corr(q[1])),2),'2の判定','★' if r[0][0]>b[0][0] and r[0][1]>b[0][1] and r[1]['全']>b[1]['全'] and r[2]>b[2] else '通過なし')
    ext2.W0=S['now'];L=np.linspace(276,60*276,800).astype(int).tolist()
    with ProcessPoolExecutor(3) as E: z=np.array(list(E.map(ext2.rnd,L,chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('1 ずらした比較 中央',round(float(np.median(z)),2),'順位',round(p,1),'★' if min(o)>0 and seg['全']>=.7 and v>0 and p>=95 and sum(seg[t]>0 for t in seg if t!='全')>=4 else '通過なし');print('終了')
