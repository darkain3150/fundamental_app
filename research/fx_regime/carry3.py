"""'fear falling + carry side + yields moved to the same side', out when it ends: 27 years daily, all pairs, stop 0.5 / none."""
from pair27 import *
vv=np.nan_to_num(vz.ffill(limit=5).to_numpy())[:,None];cs_=np.sign(np.nan_to_num(g(R3.ffill(limit=5))));ys=np.sign(np.nan_to_num(g(z0(dy(yy,20)))));x=np.where(vv<0,cs_,0);O=[]
for nm,ok in(('carry, fear falling',T),('+ yields same side',ys==cs_),('+ yields other side',ys==-cs_)):
    i,j,p,d=trades(x,ok,F,F,.5,0.,f0);k=~np.isnan(sd[i-1,p]);i,j,p,d=i[k],j[k],p[k],d[k];own,lr=res(i,j,p,d);sr_=np.zeros(len(i))
    for a in range(len(i)):     # stop at 0.6 daily sd-range (daily closes only): first close beyond it
        c=d[a]*(lp[i[a]:j[a]+1,p[a]]-lp[i[a],p[a]])/sd[i[a]-1,p[a]];h=np.flatnonzero(c<=-.75);sr_[a]=own[a] if not len(h) else c[h[0]]-3e-4/sd[i[a]-1,p[a]]
    for v,q in(('no stop',own),('close stop',sr_)):
        row=[nm,v]
        for a,b in((2002,2007),(2008,2012),(2013,2018),(2019,2023),(2024,2026)):u=(yr[i]>=a)&(yr[i]<=b);row+=list(tt(q[u],i[u]))
        O.append(row+[len(i)/297])
print(pd.DataFrame(O,columns='state stop 02-07 t 08-12 t 13-18 t 19-23 t 24-26 t n/mo'.split()).round(2).to_string(index=False))
