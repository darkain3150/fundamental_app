"""185巡目の順張りを、決まりを変えずに金と通貨7組へ当てる。決めごとは ../xauusd/TICK_RESULTS.md。使い方: jun185fx.py 60|15"""
import sys,os;MID=int(sys.argv[1]);sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../xauusd/mine',H]
import numpy as np,jun185 as J
import mtf184 as T,fx
from concurrent.futures import ProcessPoolExecutor
def job(a):
    j,S=a;P=J.Part(S,MID) if j<0 else J.Part(S,MID,T.pair(j,S),J.engine.Side(J.engine.W+S+'.npz'));f=lambda **k:J.book(P,**k)[:2];o=dict(中心=f(),買い=f(side=(1,)),売り=f(side=(-1,)));o.update({'形'+'ABCD'[z]:f(kind=[z]) for z in range(4)});o.update({c+'を外す':f(drop=(c,)) for c in J.COND});o['形だけ']=f(only=())
    o['ずらし']=[J.book(P,shift=7*w)[0] for w in range(1,25)];return a,o
if __name__=='__main__':
    assert not J.m.UP
    with ProcessPoolExecutor(3) as E: R=dict(E.map(job,[(j,s) for s in'AB' for j in range(-1,7)]))
    G=[J.engine.Side(J.engine.W+s+'.npz') for s in'AB'];nm=lambda j:'金' if j<0 else fx.PAIR[j].upper();f=lambda v,n=4:[round(float(x),n) for x in v]
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];sd=(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12);o.append(round(G[k].gain(ys[k],sd),3))
        return o
    def show(t,js,kind='中心'):
        ys=[sum(R[j,s][kind][0] for j in js)/len(js) for s in'AB'];ps=[np.concatenate([R[j,s][kind][1] for j in js]) for s in'AB'];v=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);sr=[g.whole(y) for y,g in zip(ys,G)];z=''
        if kind=='中心': B=[[G[i].whole(sum(R[j,s]['ずらし'][w] for j in js)/len(js)) for i,s in enumerate('AB')] for w in range(24)];z=('位置',round(np.mean([min(b)<min(sr) for b in B])*100),'ずらしの中央',f(np.median(B,0),2))
        print(MID,t,kind,'回数',[len(p) for p in ps],'1回(N)',f([p.mean() if len(p) else np.nan for p in ps]),'日ごとの平均÷誤差',round(float(v.mean()/v.std()*len(v)**.5),2),'年率',f(sr,2),'候補2への差',gain(ys),*z,flush=True)
    for j in range(-1,7): show(nm(j),[j])
    show('7組',range(7));show('USDJPY・EURUSD・AUDUSD',[1,0,3])
    for k in ['中心','買い','売り']+['形'+x for x in'ABCD']+[c+'を外す' for c in J.COND]+['形だけ']: show('金+7組',range(-1,7),k)
