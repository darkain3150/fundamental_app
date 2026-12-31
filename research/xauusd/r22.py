"""22巡目: 抜けの組の大きさを、ほかの情報との一致で変える。決めごとは TICK_RESULTS.md"""
import itertools,numpy as np,pandas as pd,r9,r10,r13,r14,r15,r17,r19,r21,acct11 as a,port9
from concurrent.futures import ProcessPoolExecutor
M=r9.M;SG=port9.SEG;sh=port9.sh;sd=lambda y:pd.concat([y[q:v] for q,v in(SG['選1'],SG['選2'])]).std()*252**.5
def bases(): return [np.nan_to_num(np.asarray(w,float)) for k,n,w in r19.rules() if (k,n) in(('長さをならす','ドルと円'),('そろった時だけ','ドル'),('荒い時に減らす','ドル'))]
def signs():
    """節目ごとの +1/-1/0(判定なし)。0 の時は元の大きさのまま。"""
    ag=r14.other('XAGUSD');W=lambda x:np.sign(np.sum([r17.latch(x,n) for n in r19.NS],0));eu=r17.fx('eurusd');ch=lambda s,n:s-s.shift(n);S=lambda s:np.nan_to_num(np.sign(s.reindex(M.day).values))
    n=M.n.astype(float).groupby(M.hm).transform(lambda s:s/s.shift().rolling(20,min_periods=15).median());hot=n.rolling(8,min_periods=6).mean().values
    return {'銀の抜け':W(ag),'ユーロドルの抜け':W(eu),'実質金利20日':S(-r10.asof(ch(r10.fred('DFII10'),20),3)),'GLD保有10日':S(r10.asof(ch(r10.gld(),10),3)),'投機筋の空き':S(r10.asof(.5-r10.cot(),7,0,True)),'更新数の多さ':hot}
def scale(B,nm,s):
    if nm=='更新数の多さ': f=np.where(np.isfinite(s),np.where(s>=1,1,.5),1.);return [b*f for b in B]
    return [b*np.where((s!=0)&(b!=0)&(np.sign(b)!=s),.5,1.) for b in B]
def total(B):
    R=W=0
    for b in B: r,w,_=r13.pnl(b);z=sd(r15.day(r));R=R+r/z;W=W+w/z
    return R,W
def one(x):
    nm,s=x;B=bases();b0=r15.day(total(B)[0]);f=lambda y:{k:float(sh(y[q:v])) for k,(q,v) in SG.items()};sel=lambda y:sh(pd.concat([y[q:v] for q,v in(SG['選1'],SG['選2'])]))
    R,W=total(scale(B,nm,s));y=r15.day(R);fill=np.nan if nm=='更新数の多さ' else 0.
    N=[r15.day(total(scale(B,nm,np.concatenate([np.full(j,fill),s[:-j]])))[0]) for j in range(96,9601,96)]
    return nm,R,W,f(y),(np.array([sel(n) for n in N])<sel(y)).mean(),(np.array([sh(n) for n in N])<sh(y)).mean(),f(b0)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P:
        O=list(P.map(one,signs().items()));r=lambda d:{k:round(v,2) for k,v in d.items()};print('元の組',r(O[0][6]))
        for nm,R,W,g,pc,pa,b in O:
            ok=g['選1']>b['選1'] and g['選2']>b['選2'] and pc>=.95;print('==',nm,r(g),'選ぶ区間の順位',round(pc*100),'全期間の順位',round(pa*100),'★選' if ok else '')
            D=a.day(R[:,None],W[:,None],np.ones(1)/sd(r15.day(R)));J=[(D.r.values,D.l.values,D.index,t,fl,1,3.5) for fl,t in itertools.product((0.,.2),(15,20,25))];print(pd.DataFrame(P.map(r21.cell,J)).to_string(),flush=True)
    print('終了')
