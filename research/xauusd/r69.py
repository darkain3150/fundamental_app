"""69巡目: 上げの分を引いて時刻を選び、買いと売りを同じ数にする。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,r63,r67
from concurrent.futures import ProcessPoolExecutor
from r61 import rates,SEG
NM=['買い・いつも','売り・いつも']+r67.NM
def tab(which,dff,cost,fixed,real=False):
    a=r63.table(which,dff,cost,fixed,real);a=a[[c for c in a.columns if c[0]<2]];b=r67.table(which,dff,cost,fixed,real);b.columns=pd.MultiIndex.from_tuples([(x+2,t,h) for x,t,h in b.columns]);return pd.concat([a,b],axis=1)
def sh(X): sd=X.std(0);return X.mean(0)/np.where(sd>0,sd,np.nan)*252**.5
def pick(G,COL,GR,h1,ok):
    """G: 費用を引いた損益(日×通り)。同じ考え方・長さの平均を引いて順位を付ける"""
    E=G.copy()
    for ix in GR: E[:,ix]-=E[:,ix].mean(1,keepdims=True)
    s=np.minimum(sh(E[h1]),sh(E[~h1]));s=np.where(ok,s,-np.inf);top=[]
    for side in(0,1):
        n=0
        for i in np.argsort(-np.nan_to_num(s,nan=-np.inf)):
            x=COL[i]
            if x[0]%2!=side: continue
            if all(COL[j][0]!=x[0] or COL[j][2]!=x[2] or min((x[1]-COL[j][1])%48,(COL[j][1]-x[1])%48)>4 for j in top): top.append(i);n+=1
            if n==10: break
    return top,s
def job(seed): f=np.random.default_rng(seed).choice([-1.,1.],len(G0))[:,None];return float(sh(BN[:,pick(G0*f-CO,COL,GR,H1,OK)[0]].mean(1)))
if __name__=='__main__':
    dff=rates();A0,A=[tab('old',dff,c,False)['2015-04-01':'2021-06-30'] for c in(0.,.0106)];COL=list(A.columns);assert COL==list(A0.columns);G0,CO=A0.values,(A0-A).values;H1=np.asarray(A.index<'2018-07-01');OK=(A.values!=0).sum(0)>=200;ix={}
    for i,c in enumerate(COL): ix.setdefault((c[0],c[2]),[]).append(i)
    GR=list(ix.values());assert all(len(v)==48 for v in GR);top,s=pick(A.values,COL,GR,H1,OK)
    B,B0,Q=[tab('now',dff,*a)['2023-01-31':'2026-11-30'] for a in((400.,True),(0.,True),(100.,True,True))];V,V0=[tab('22',dff,c,True)['2021-10-01':'2022-12-31'] for c in(400.,0.)];assert list(B.columns)==COL;BN=B.values;f=lambda y:round(float(sh(np.asarray(y))),2)
    print('通り',len(COL),'回数で外れた',int((~OK).sum()),'両方プラス',int((s>0).sum()))
    for i in top: x=COL[i];print(NM[x[0]],f'{x[1]//2:02d}:{x[1]%2*30:02d}',f'{x[2]/2:.0f}時間','選ぶ(平均との差)',round(s[i],2),'2023-26',f(BN[:,i]),'費用0',f(B0.values[:,i]),'21-22',f(V.values[:,i]))
    E=B0.values.copy()
    for g_ in GR: E[:,g_]-=E[:,g_].mean(1,keepdims=True)
    y=B.iloc[:,top].mean(axis=1);seg={k:f(y[p:str((pd.Timestamp(q)-pd.Timedelta('1D')).date())]) for k,p,q in SEG};v=f(V.iloc[:,top].mean(axis=1));print('平均との差 2023-26(費用なし) 買い10',f(E[:,top[:10]].mean(1)),'売り10',f(E[:,top[10:]].mean(1)),'20',f(E[:,top].mean(1)));print('買い10・売り10',f(BN[:,top[:10]].mean(1)),f(BN[:,top[10:]].mean(1)),'上位20の平均',seg,'21-22',v,'費用0',f(B0.iloc[:,top].mean(axis=1)),'21-22費用0',f(V0.iloc[:,top].mean(axis=1)),'実際の気配',f(Q.iloc[:,top].mean(axis=1)),flush=True)
    with ProcessPoolExecutor(4) as P: z=np.array(list(P.map(job,range(int(sys.argv[1]) if len(sys.argv)>1 else 2000),chunksize=10)))
    p=float((z<seg['全']).mean()*100);print('選び直し 回数',len(z),'中央',round(float(np.median(z)),2),'95%点',round(float(np.quantile(z,.95)),2),'順位',round(p,1));print('★' if seg['全']>=.7 and sum(seg[k]>0 for k in seg if k!='全')>=4 and v>0 and p>=95 else '通過なし');print('終了')
