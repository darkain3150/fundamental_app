"""15 logics chosen on 2025 only, then run unchanged in the 2026 account. usage: pick25.py choose SHIFT (FXY=2025) | run SHIFT (FXY=2026)"""
import sys;import acc15 as Z;from acc15 import *
S0='/tmp/claude-0/s/676557179081/scratchpad';mode,sh=sys.argv[1],int(sys.argv[2]);RK=.004
A={(x[0],x[1]):x[2:] for x in sum([pd.read_pickle(f'{S}/sig{i}.pkl') for i in range(4)],[])};VV=pd.read_pickle(S+f'/sig4{K.TAG}.pkl');Z.A=A;Z.VN=list(VV);Z.VW=[v[1] for v in VV.values()]
def show(B,tag):
    for rk,tg in((.0015,0.),(.0025,0.),(.0025,.022),(.004,.022)):
        r=abc(B,[rk]*len(B),[.021]*len(B),target=tg,tag=f'{tag} r{rk*100:.2f} tg{tg}');print('      months >=2%:',int((r[0][:,-1]>=.0199).sum()),'of',len(r[0]))
if mode=='choose':
    X,II=K.load(sh);Z.II=II;enforce_portfolio(len({x[:2] for x in II}),len(A),['idea','side','exit','permission','rank','solo test','unlike','family cap'],True);t=X.mean(1)/(X.std(1)+1e-9);out=[];C=[];B=[];ui=set();fam={};gt={}
    for i in np.argsort(-t)[:20000]:
        n,f,sg,ex,u,_=II[i]
        if n in ui or fam.get(f,0)>=(6 if f=='B' else 3) or (u and gt.get(u,0)>=2) or any(np.corrcoef(X[i],c)[0,1]>.3 for c in C) or X[i].sum()*RK/NMO<.008:continue
        b=books([i],sh)[0];r=abc([b],[RK],[.021],show_=False);v=r[0][:,-1].mean()
        if v>=.01 and r[2]>.9 and r[1]>-.05:out.append((n,f,sg,ex,u,v));B.append(b);C.append(X[i]);ui.add(n);fam[f]=fam.get(f,0)+1;gt[u]=gt.get(u,0)+1
        if len(out)==15:break
    pd.to_pickle(out,f'{S0}/ch25_{K.TAG}{sh}.pkl');print(len(out),'found in 2025');show(B,f'2025 seen shift {sh}')
else:
    ch=pd.read_pickle(f'{S0}/ch25_{K.TAG}{sh}.pkl');ch=[x for x in ch if (x[0],x[1]) in A];Z.II=[x[:5]+(0,) for x in ch];B=books(range(len(ch)),0)
    if sh==0:
        for x,b in zip(ch,B):r=abc([b],[RK],[.021],show_=False);k=b.pips[r[7]>0];print(f"  {b.name[:88]:88s} 2025 {x[5]*100:+.1f}% -> 2026 {r[0][:,-1].mean()*100:+.1f}%  pips {k[k>0].mean():+.0f}/{k[k<=0].mean():+.0f} n {len(k)/9:.0f} win {(k>0).mean()*100:.0f}")
    show([b for b in B if len(b.q)],f'2026 UNSEEN, chosen on 2025 shift {sh}')
