"""Everything that looked promising on 2026, unchanged, on 2025. part a: earlier books; part b: the 15 of results/final15.csv."""
import sys
if sys.argv[1]=='a':
    from r3 import *;import r1,r6,r7
    T=table(bigpool()+r1.B+r6.B0+r6.B+r7.B);T.to_pickle(f'{S}/books_t.pkl');print(len(T))
else:
    import acc15 as Z;from acc15 import *
    A={(x[0],x[1]):x[2:] for x in sum([pd.read_pickle(f'{S}/sig{i}.pkl') for i in range(4)],[])};VV=pd.read_pickle(S+'/sig4.pkl');Z.A=A;Z.VN=list(VV);Z.VW=[v[1] for v in VV.values()];Z.II=[]
    for x in pd.read_csv('results/final15.csv').logic:
        n,sd,ex,g=x.split(' | ');k=[a for a in A if a[0]==n]
        if not k:print('missing',n);continue
        Z.II.append(k[0]+(1 if sd=='順' else -1,ex,0 if g=='-' else Z.VN.index(g)+1,0))
    B=books(range(len(Z.II)),0)
    for b in B:r=abc([b],[.004],[.021],show_=False);print(f"  {b.name[:90]:90s} {YEAR} {r[0][:,-1].mean()*100:+.2f}%")
    for rk in(.0025,.004):abc(B,[rk]*15,[.021]*len(B),tag=f'{YEAR} the 15 r{rk*100:.2f}')
