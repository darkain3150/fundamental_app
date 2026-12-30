"""Same selection of distinct seeds for the real data (k=0) and 8 shifted versions (fake seeds)."""
from seedlist import *;from seeds import SHF
if __name__=='__main__':
    rows=[]
    for k in range(9):
        ok,t,m,n,m3,n3,g,*_=pick(k);keep=ok&(np.abs(t)>=2.5)&(n3>=6)&(m3>np.broadcast_to(cost,t.shape));sc=np.minimum(np.abs(t)/2.5,2)*np.minimum(np.abs(m),m3)*np.sqrt(np.minimum(n,150)/50)
        for p in range(28):
            L=[tuple(i) for i in np.argwhere(keep[p])];L.sort(key=lambda i:-sc[(p,)+i]);used=[]
            for f,x,z in L:
                s={(y,d//24) for y in range(3) for d in events(y,p,f,x,z)};G=g[p,f,x,z]
                if any(G==G2 and len(s&s2)/min(len(s),len(s2))>.4 for s2,G2 in used):continue
                used.append((s,G));rows.append((k,SHF[k],p,PAIRS[p],f2[f],ct[x],HZ[z],int(G),abs(t[p,f,x,z])))
                if len(used)==6:break
    pd.DataFrame(rows,columns='k shift p pair feature context hold side t'.split()).to_csv(f'{S}/sel{SETN}.csv',index=False);print(SETN,pd.DataFrame(rows).groupby(0).size().tolist())
