import glob,numpy as np,pandas as pd;S='/tmp/claude-0/s/676557179081/scratchpad';sh=lambda x:x.mean()/(x.std()+1e-12)*252**.5
A=pd.read_pickle(S+'/walk2_0.pkl');N=[pd.read_pickle(f) for f in glob.glob(S+'/walk2_[1-9]*.pkl')];ps=(('2007','2015'),('2016','2023'),('2024','2025'),('2026','2026'),('2007','2026'))
def acc(x,risk):
    x=x/x[:'2023'].std()*risk;o=[]
    for _,v in x.groupby(x.index.to_period('M')):
        e=0
        for d in v:
            e=e+max(d,-3.5)
            if e<=-7:break
        o.append(e)
    return np.array(o)
rows=[]
for w in A:
    if w.endswith('gross'):continue
    a=acc(A[w],.6);rows.append([w]+[round(sh(A[w][p:q]),2) for p,q in ps]+[round(sh(A[w+'|gross']),2),round(np.mean([sh(n[w]) for n in N]),2),round(max(sh(n[w]) for n in N),2),round(a.mean(),2),round((a>=2).mean()*100),round(a.min(),1)])
print(len(N),'controls');print(pd.DataFrame(rows,columns='way 07-15 16-23 24-25 26 all gross ctrl_mean ctrl_best month% %>=2 worst'.split()).to_string(index=False))
