"""17巡目: ほかの通貨で見た金の抜け。決めごとは TICK_RESULTS.md。fetch_fx.py の後に使う"""
import os,glob,numpy as np,pandas as pd,r9
from concurrent.futures import ProcessPoolExecutor
O=os.environ['XAU_WORK'].rstrip('/')+'/fx/';M=r9.M;p=M.p.values/1000.
def fx(c):
    s=pd.concat([pd.read_csv(f,usecols=['timestamp','close']) for f in sorted(glob.glob(O+c+'_*.csv'))]).drop_duplicates('timestamp').sort_values('timestamp');t=s.timestamp.values+60000;assert (np.diff(t)>0).all()
    i=np.searchsorted(t,M.ts.values,side='right')-1;j=np.maximum(i,0);return np.where((i>=0)&(M.ts.values-t[j]<=1800000),s.close.values[j],np.nan)
def gold():
    G={'ドル':p};G.update({n:p/fx(c) for n,c in(('ユーロ','eurusd'),('ポンド','gbpusd'),('豪ドル','audusd'))});G.update({n:p*fx(c) for n,c in(('フラン','usdchf'),('円','usdjpy'))});return G
def latch(x,n):
    r=pd.Series(x).rolling(n,min_periods=int(n*.8));h,l=r.max().shift().values,r.min().shift().values;m=(h+l)/2;w=np.zeros(len(x));c=0
    for i in range(len(x)):
        if not(np.isfinite(x[i]) and np.isfinite(h[i])): c=0
        else:
            if c==1 and x[i]<m[i] or c==-1 and x[i]>m[i]: c=0
            if x[i]>h[i]: c=1
            elif x[i]<l[i]: c=-1
        w[i]=c
    return w
def rules():
    G=gold()
    for n in(48,240):
        W={k:latch(x,n) for k,x in G.items()}
        for k,w in W.items(): yield k+'建ての抜け',n,w
        F=np.sum([W[k] for k in W if k!='ドル'],axis=0);yield '5通貨の多数決',n,np.where(F>=3,1,np.where(F<=-3,-1,0));yield '6通貨すべて',n,np.where(F+W['ドル']==6,1,np.where(F+W['ドル']==-6,-1,0))
if __name__=='__main__':
    import r15
    with ProcessPoolExecutor(4) as P:
        for k,n,_,_,r1,_,g,pc in P.map(r15.one,rules()): print(k,n,{s:round(float(v),2) for s,v in g.items()},'順位',round(pc*100),'30分遅れ',round(float(r15.sh(r15.day(r1))),2),'★選' if g['選1']>0 and g['選2']>0 and pc>=.95 else '',flush=True)
    print('終了')
