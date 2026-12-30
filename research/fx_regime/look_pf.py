from judge_pf import *
pk,live,t,a=pd.read_pickle(S+'/pf_choice.pkl');nm=[x+' 1h' for x in a['names']]+[x+' 4h' for x in a['names']];per_=['no permission','carry side','month stretch side','yields side'];nl,nc=432//2*1,24
def desc(i):l,c=divmod(int(i),24);s,z=divmod(l,4);L_,st,tg=a['CB'][c];return nm[s],per_[z],('limit' if L_ else 'market'),st,tg
R=[[pd.read_pickle(f'{d}/pf{m}_0.pkl') for m in(60,240)] for d in DR]
def tradesof(y,p,i):
    l,c=divmod(int(i),24);s,z=divmod(l,4);q=R[y][s//27];g=(q['ID'][:,1]==p)&(q['ID'][:,0]==s%27)&q['PM'][z]&~np.isnan(q['R'][:,c]);return q['R'][g,c],q['R'][g,c]*q['A'][g],q['mon'][g]
for k in('same logic, own numbers per pair','own logic and own numbers per pair'):
    print('\n##',k);A=[[],[],[]]
    for j,i in enumerate(pk[k]):
        d=desc(i);x=[tradesof(y,live[j],i) for y in range(3)];[A[y].append(x[y]) for y in range(3)];print(f"{PAIRS[live[j]]} {d[0][:44]:44s} {d[1]:18s} {d[2]:6s} stop {d[3]} goal {d[4]} | mean {x[0][0].mean():+.2f} {x[1][0].mean():+.2f} -> {x[2][0].mean():+.2f} n {len(x[0][0])} {len(x[1][0])} {len(x[2][0])}")
    for y,v in enumerate(A):q=np.concatenate([u[1] for u in v]);r=np.concatenate([u[0] for u in v]);mo=np.concatenate([u[2] for u in v]);print(2024+y,f'pips {q[q>0].mean():+.0f}/{q[q<=0].mean():+.0f} n/mo {len(q)/(12 if y<2 else 9):.0f} win {(q>0).mean()*100:.0f} mean {r.mean():+.3f} months',np.round([r[mo==m].sum() for m in range(1,13 if y<2 else 10)],1))
