from box7 import *
b,G=G7();k=pd.DatetimeIndex(b.F['t'])>='2023-02-01'
for nm in('箱の下端の下で始まった','箱が長く続いた後の、下端'):
    x=[x for x in L7 if x[2].startswith(nm)][0];q=np.ones(k.sum(),bool)
    for p in re.findall(r'\((?:[^()]|\([^()]*\))*\)(?=&|$)',x[4]): y=np.nan_to_num(np.asarray(ev(p,G),float))[k]>0;q&=y;print(p,y.sum(),'累積',q.sum())
import collections
F=b.F;o=[]
for x in L7:
    en=np.nan_to_num(np.asarray(ev(x[4],G),float))>0;en=en&~(np.nan_to_num(P(en))>0)&b.ok&k_ if 0 else en&~(np.nan_to_num(P(en))>0)&b.ok
    i=np.flatnonzero(en);st=np.asarray(ev(x[6],G),float)[i];d=(F['c'][i]-st)*(1 if x[0]=='B' else -1)/F['a'][i];o.append((x[2][:22],len(i),np.round(np.nanpercentile(d,[10,50,90]),2) if len(i) else None))
for q in o: print(*q)
