import numpy as np,pandas as pd;S='/tmp/claude-0/s/676557179081/scratchpad';R=[pd.read_pickle(d+'/packs.pkl') for d in(S+'/y24',S+'/y25',S)];O=[]
for n in R[0]:
    x=[r[n] for r in R];wk=np.concatenate([np.bincount(np.unique(v['wk'],return_inverse=True)[1],v['r']) for v in x]);q=np.concatenate([v['pips'] for v in x]);O.append([n]+[v['r'].mean() for v in x]+[wk.sum()/np.sqrt((wk**2).sum()),np.concatenate([v['fake'] for v in x]).mean(),q[q>0].mean(),q[q<=0].mean(),(q>0).mean()*100,len(q)/33,sum(len(v['r']) for v in x)/sum(v['n'] for v in x)*100,np.mean([v['days'] for v in x])])
print(pd.DataFrame(O,columns='package 24 25 26 t fake pip+ pip- win n/mo fill% days'.split()).sort_values('t',ascending=False).round(3).to_string(index=False))
