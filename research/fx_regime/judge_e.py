"""12 reasons x 24 ways out. MATCH was fixed from the meaning of each reason, before looking."""
import numpy as np,pandas as pd;S='/tmp/claude-0/s/676557179081/scratchpad';R=[pd.read_pickle(d+'/thesis.pkl') for d in(S+'/y24',S+'/y25',S)];en=list(dict.fromkeys(k[0] for k in R[0]));ex=list(dict.fromkeys(k[1] for k in R[0]))
MATCH={'yesterday range breaks':(4,16,23),'asia range breaks in london':(4,16,23),'quiet market wakes up':(4,16,23),'break of yesterday fails':(5,6),'shock overshoots':(5,6),'weekend gap closes':(5,6),'fix flow is given back':(5,6,23),'month stretch unwinds':(5,6),'trend resumes after pullback':(9,13),'trend backed by yields':(9,13),'one currency moves everywhere':(9,20),'shock goes on':(4,21,23)}
f=lambda k:np.array([[r[a,b][k].mean() for b in ex] for a in en]);rng=np.random.default_rng(0)
def wt(a,b,ys):
    v=[]
    for y in ys:r=R[y][a,b];v.append(np.bincount(np.unique(r[1],return_inverse=True)[1],r[0]))
    v=np.concatenate(v);return v.sum()/np.sqrt((v**2).sum())
M,C=[],[]
for r in R:M.append(f(0));C.append(f(3))
D=[m-c for m,c in zip(M,C)];T=np.zeros_like(M[0],bool)
for i,a in enumerate(en):T[i,list(MATCH[a])]=True
dc=lambda m:m-m.mean(1,keepdims=True)-m.mean(0,keepdims=True)+m.mean()
for y,m,c,d in zip((2024,2025,2026),M,C,D):g=dc(m);p=np.array([g[T[rng.permutation(len(en))]].mean() for _ in range(5000)]);print(y,'mean %.3f random entries %.3f matched %.3f unmatched %.3f | extra of matched %.4f p %.3f | best way out on random entries %.3f worst %.3f'%(m.mean(),c.mean(),m[T].mean(),m[~T].mean(),g[T].mean(),(p>=g[T].mean()).mean(),c.mean(0).max(),c.mean(0).min()))
print('cells net>0 in all three years:',sum((M[0]>0).ravel()&(M[1]>0).ravel()&(M[2]>0).ravel()),'of',M[0].size)
print('\nWAY OUT averaged over reasons: real, random entries');print(pd.DataFrame({'out':ex,'24':M[0].mean(0),'25':M[1].mean(0),'26':M[2].mean(0),'random':np.mean([c.mean(0) for c in C],0)}).round(3).to_string(index=False))
print('\nREASON averaged over ways out: minus random');print(pd.DataFrame({'in':en,'24':D[0].mean(1),'25':D[1].mean(1),'26':D[2].mean(1),'net':np.mean([m.mean(1) for m in M],0)}).round(3).to_string(index=False))
L=[(wt(a,b,(0,1)),wt(a,b,(2,)),a,b,T[i,j]) for i,a in enumerate(en) for j,b in enumerate(ex)];L.sort(reverse=True);print('\nchosen on 2024+25 -> 2026')
for t,u,a,b,z in L[:10]:
    q=np.concatenate([r[a,b][2] for r in R]);x=np.concatenate([r[a,b][0] for r in R]);print(f'{a:30s} {b:52s} match {int(z)} t {t:+.1f} -> {u:+.1f} net {[round(r[a,b][0].mean(),3) for r in R]} pips {q[q>0].mean():+.0f}/{q[q<=0].mean():+.0f} win {(q>0).mean()*100:.0f} n/mo {len(q)/33:.0f}')
