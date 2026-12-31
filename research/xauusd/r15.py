"""15巡目: ずらした比較を選ぶ区間で超えた決まりだけを、固定の重みで持つ。使い方: r15.py"""
import numpy as np,pandas as pd,r13,r14,acct11 as a,port9
from concurrent.futures import ProcessPoolExecutor
sh=port9.sh;SG=port9.SEG
def sel(y): return sh(pd.concat([y[p:q] for p,q in(SG['選1'],SG['選2'])]))
def day(r): y=pd.Series(r).groupby(a.ix).sum()[:'2026-11-30'];return y[y.index.weekday<5]
def one(x):
    k,n,w=x;w=np.nan_to_num(np.asarray(w,float));r,b,_=r13.pnl(w);y=day(r);A=sel(y);B=np.array([sel(day(r13.pnl(np.concatenate([np.zeros(j),w[:-j]]))[0])) for j in range(48,9601,48)]) if A>0 else np.array([9.]);r1,b1,_=r13.pnl(np.append(0,w[:-1]));g={s:sh(y[p:q]) for s,(p,q) in SG.items()}
    return k,str(n),r,b,r1,b1,g,(B<A).mean()
if __name__=='__main__':
    with ProcessPoolExecutor(4) as P: O=list(P.map(one,list(r13.rules())+list(r14.rules())))
    ok=[o for o in O if o[6]['選1']>0 and o[6]['選2']>0 and o[7]>=.95];print('全部',len(O),'通過',len(ok))
    for o in O: print(o[0],o[1],{s:round(float(v),2) for s,v in o[6].items()},'順位',round(o[7]*100),'★' if any(o is q for q in ok) else '')
    F=list(dict.fromkeys(o[0] for o in ok));sd=lambda y:pd.concat([y[p:q] for p,q in(SG['選1'],SG['選2'])]).std()
    for nm,i in(('そのまま',2),('30分遅れ',4)):
        R=W=0
        for f in F:
            r=w=0
            for o in ok:
                if o[0]==f: s=sd(day(o[2]));r=r+o[i]/s;w=w+o[i+1]/s
            s=sd(day(r));R=R+r/s;W=W+w/s
        y=day(R);v=sd(y)*252**.5;print('==',nm,'考え方',len(F),F,{s:round(float(sh(y[p:q])),2) for s,(p,q) in SG.items()});T=[];one_=np.ones(1)
        for t in(10,12,15,20):
            D=a.day(R[:,None],W[:,None],one_*t/v)
            for m in(0,1): T.append(dict(揺れ=t,ロット='余裕' if m else '一定',**a.many(D,m,1),**a.boot(D,m,1,5000)))
        print(pd.DataFrame(T).to_string())
    print('終了')
