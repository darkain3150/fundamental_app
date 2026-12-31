"""A+E5 1.2倍が近い条件でも成り立つか。"""
import sys
from def_c import *
w=W['A+E5(基準)'];ok=lambda m:'一考' in txt(m) or '合格' in txt(m)
def one(n,sc,dl=0,**k):
    ee=e
    if dl: ee=e.copy();ee['ei']=np.minimum(ee.ei+dl,ee.xi-1)
    r=go(A,ee,[sc*v for v in rk(w)],**{**K,**k});print(f" {'○' if ok(r['m']) else '×'} {n} {txt(r['m'])} 最悪月{r['m'].min()*100:.1f} 最低{r['mintot']*100:.1f} DD{r['mdd']*100:.1f} 失格{r['ndis']} 停止{r['nhalt']}",flush=True);return r
a=sys.argv[1]
if a=='1': [one(f'{z:.2f}倍',.005*z) for z in np.arange(.8,1.601,.05)]
if a=='2': [one(f'1.2倍 遅れ{d}分',.006,d) for d in range(1,11)]
if a=='3': [one(f'1.2倍 スワップ-{s}$',.006,swap=s) for s in(.05,.1,.15,.25)]
if a=='4':
    r=one('1.2倍',.006);x=eq(r);n=len(x);g=np.random.default_rng(1);L=20;C=[];lo=[]
    for _ in range(3000):
        s=g.integers(0,n-L,n//L+1);y=np.concatenate([x[i:i+L] for i in s])[:n];m=np.array([v.sum() for v in np.array_split(y,36)]);C.append(crit(m));b=0;mn=0
        for v in np.array_split(y,36):
            if b>=.10: b=0
            c=b+np.cumsum(v);mn=min(mn,c.min());b=c[-1]
        lo.append(mn)
    C=pd.DataFrame(C);lo=np.array(lo);nc=(C.neg2+C.low2)==0
    print(f' 並べ替え3000通り: マイナス連続なし{(C.neg2==0).mean()*100:.1f}% 0.x%連続なし{(C.low2==0).mean()*100:.1f}% 両方なし{nc.mean()*100:.1f}% かつ平均2%以上{(nc&(C["mean"]>=.02)).mean()*100:.1f}% 混在も含めて連続なし{(C.mix==0).mean()*100:.2f}% | 36か月内に終値で-6.5%到達{(lo<=-.065).mean()*100:.1f}% -10%到達{(lo<=-.10).mean()*100:.1f}%(停止・減額なしの単純計算)')
