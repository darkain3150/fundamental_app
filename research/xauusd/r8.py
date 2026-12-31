"""8巡目: その日の状態で入る形。使い方: r8.py(決めごとは TICK_RESULTS.md)"""
import os,numpy as np,pandas as pd,r7
from concurrent.futures import ProcessPoolExecutor
NS=200
def ideas(M):
    g=M.groupby('day');p=M.p;vw=(g.pv.cumsum()/g.n.cumsum());dh=g.hi.cummax();dl=g.lo.cummin();ph=dh.groupby(M.day).shift();pl=dl.groupby(M.day).shift();rg=(dh-dl).values/2
    med=lambda s:s.groupby(M.hm).transform(lambda x:x.rolling(20).median().shift());same=(M.hm<1630)|(M.hm>=1830);last=((M.hm==1630)|(M.day!=M.day.shift(-1))).values;u=M.day.values
    n0=med(M.n.astype(float));s0=med(M.es);act=(M.n>=1.5*n0)&(M.es<=s0)&same;ab,be=(p>vw).values,(p<vw).values
    yield '参加の多い抜け',1,(act&(p>ph)).values,rg,last|be,u
    yield '参加の多い抜け',-1,(act&(p<pl)).values,rg,last|ab,u
    mv=p.diff().where(~M.gap);thin=(mv.abs()>=2.5*med(mv.abs()))&(M.n<=1.2*n0)&same
    yield '薄い急変',1,(thin&(mv<0)).values,mv.abs().values,last,None
    yield '薄い急変',-1,(thin&(mv>0)).values,mv.abs().values,last,None
    h=M.hi.rolling(8).max();l=M.lo.rolling(8).min();ok=M.ts.diff(8)==8*1800000;w=(h-l).where(ok);q=(w<.6*med(w)).shift(fill_value=False)&same;h1,l1,w1=h.shift(),l.shift(),w.shift().values
    yield '静けさ抜け',1,(q&(p>h1)).values,w1,last|(p<l1).values,None
    yield '静けさ抜け',-1,(q&(p<l1)).values,w1,last|(p>h1).values,None
    t=(M.hm==830);ca=pd.Series(ab).groupby(M.day).cummin();cb=pd.Series(be).groupby(M.day).cummin()
    yield '終日片側',1,(t&ca).values,rg,last|be,None
    yield '終日片側',-1,(t&cb).values,rg,last|ab,None
def one(a):
    j=a;M=r7.table();nm,d,c,S,E,un=list(ideas(M))[j];S=np.nan_to_num(S);E=np.asarray(E,bool);H=4 if nm=='薄い急変' else 0
    def sm(I,s,serial=True):
        if not H: return r7.sim(M,d,I,s,E,serial)
        o=[];free=-1   # 2時間後か当日の終わりの早い方
        for i,x in zip(I,s):
            if serial and i<free: continue
            e=np.zeros(len(M),bool);e[min(i+H,len(M)-1)]=1;z=r7.sim(M.iloc[i:i+H+3].reset_index(drop=True),d,[0],[x],(e|E)[i:i+H+3])
            if len(z): o.append(z);free=np.searchsorted(M.ts.values,z.to.iloc[0])
        return pd.concat(o)
    I=r7.first(np.asarray(c,bool)&~M.stop.values,un,E,S);z=sm(I,S[I]);z['rep']=-1;L=[z];i0=np.searchsorted(M.ts.values,z.ti.values)
    for k in range(NS): 
        g=i0+k+1;m=g<len(M)-3;y=sm(g[m],z.S.values[m],False);y['rep']=k;L.append(y)
    Z=pd.concat(L);Z['k']=nm;Z['u']='買' if d>0 else '売';seg=lambda z,R:[z[(z.ti>=pd.Timestamp(a).value//10**6)&(z.ti<pd.Timestamp(b).value//10**6)] for a,b in R]
    f=lambda R:' '.join(f'{g.q.mean()/100:+.1f}/{g.q1.mean()/100:+.1f}/{g.qr.mean()/100:+.1f}({len(g)})' for g in seg(z,R));A=pd.concat(seg(z,r7.SEL)).q.mean();B=np.array([pd.concat(seg(Z[Z.rep==k],r7.SEL)).q.mean() for k in range(NS)]);pc=(B<A).mean()
    good=lambda R:all(len(g) and g.q.mean()>0 and g.q1.mean()>0 for g in seg(z,R));a=good(r7.SEL) and pc>=.95;h=(z.to-z.ti)/3.6e6
    return Z,f"{nm}{Z.u.iloc[0]} 合図{int(np.asarray(c,bool).sum())} 選ぶ {f(r7.SEL)} 順位{pc*100:.0f}% | 確かめる {f(r7.CON)} | 最後 {f(r7.FIN)} | 勝率{(z.q>0).mean()*100:.0f} 保有h {h.median():.1f}/{h.max():.1f} S {z.S.median()/100:.0f} {'★選' if a else ''}{'★確' if a and good(r7.CON) else ''}"
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:
        O=[]
        for Z,s in p.map(one,range(8)): print(s,flush=True);O.append(Z)
    pd.concat(O).to_parquet(r7.D+'r8.pq');print('終了')
