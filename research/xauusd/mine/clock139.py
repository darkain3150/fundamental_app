"""139巡目: 時刻の20通りを 2006〜2014年と 2015〜2021年の両方で選び直し、候補2に入れる。決めごとは TICK_RESULTS.md"""
import os,sys,pickle,numpy as np,pandas as pd,rb_path;sys.path.insert(0,os.path.dirname(rb_path.HERE))
import cells,judge,r63,r65,r59,r61
from score import Box
(A0,A1),(B0,B1)=pd.read_pickle(rb_path.M+'clock138.pkl');cl=list(A1.columns);B1=B1['2015-04-01':'2021-06-30'];sh=r63.sh;s=pd.Series(np.minimum(sh(A1).values,sh(B1).values),index=range(len(cl)));s[((A1!=0).sum().values<300)|((B1!=0).sum().values<300)]=np.nan
top=[cl[i] for i in s.sort_values(ascending=False).index[:20]];print('選んだ20',[(r63.NM[x[0]],f'{x[1]//2:02d}:{x[1]%2*30:02d}',x[2]/2,round(s[cl.index(x)],2)) for x in top],flush=True);t1=pickle.load(open(rb_path.M+'t1.pkl','rb'));print('今の20と同じ形',len(set(top)&set(t1)))
B=Box(rb_path.M+'lex3_tmp.npz');w=judge.cand2(B);n=len(B.x);L0,O0=r65.load,r63.opens;E={}
for k in('old','now'): r59.N_=r61.OLD;f=L0(k);E[k]=(f,O0(k,f[0]))
r65.load=lambda k:E[k][0];r63.opens=lambda k,F:E[k][1]
ms=E['old'][0][1],E['now'][0][1];I=[np.searchsorted(ms[q],B.ms[m]) for q,m in((0,B.b<2),(1,B.b==2))]
def pos(t): return np.r_[r65.clock('old',t)[I[0]],r65.clock('now',t)[I[1]]]
def pnl(w): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g-k
import base;_,_,U,V,W=base.get();A=np.c_[U['old'],V['old']];c0=np.linalg.lstsq(A,W['old'],rcond=None)[0][0];u=c0*pos(t1);z=w-u;P=[B.wk&(B.db==i) for i in range(3)];sr=lambda y,p:y[p].mean()/y[p].std()*252**.5;pp=P[0]|P[1];su=pnl(u)[pp].std()
r65_u=np.r_[U['old'][I[0]],U['now'][I[1]]];print('時刻の部分の一致',np.abs(pos(t1)-r65_u).max()/np.abs(r65_u).max(),'候補2',[round(float(sr(pnl(w),p)),2) for p in P])
def put(x): y=x*su/pnl(x)[pp].std();a,b=pnl(y),pnl(y+z);return [float(sr(a,p)) for p in P]+[float(sr(b,p)) for p in P]
b0=[float(sr(pnl(w),p)) for p in P];v=np.array(put(pos(top)));print('時刻の部分だけ',v[:3].round(2),'置き換えた候補2',v[3:].round(2),'差',(v[3:]-b0).round(3),flush=True)
M={(x[0],t,x[2]):pos([(x[0],t,x[2])]).astype('f4') for x in set((q[0],0,q[2]) for q in top) for t in range(48)};rng=np.random.default_rng(139);R=np.array([put(np.mean([M[x[0],int(rng.integers(48)),x[2]] for x in top],0).astype(float)) for _ in range(1000)])
q=R[:,5];print('無作為の時刻を入れた時の s3 中央',np.median(q).round(2),'95%点',np.percentile(q,95).round(2),'位置%',(q<v[5]).mean()*100);print('終了')
