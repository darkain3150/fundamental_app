"""Neighbour currencies (own + [14]): two currencies with common drivers drift apart and meet again. 27 years daily; own exit = back at the mean; wrong = gap beyond 3.5 sd or yields explain it. Neighbours are defined by the PAST year only (lowest pair volatility relative to its two currencies)."""
from pair27 import *
dl_=pd.DataFrame(lp);vp=pd.DataFrame(dl).rolling(250,min_periods=200).std();vi=(r.rolling(250,min_periods=200).std()**2).to_numpy();rel=vp.to_numpy()/np.sqrt(vi[:,B1]+vi[:,B2]);rk=pd.DataFrame(rel).rank(axis=1).to_numpy();O=[]
for k in(60,120,250):
    dv=dl_-dl_.rolling(k,min_periods=k//2).mean();x=-(dv/dv.rolling(500,min_periods=250).std()).to_numpy()
    for nm,ok in(('neighbours (closest 7)',rk<=7),('middle',(rk>7)&(rk<=21)),('strangers (farthest 7)',rk>21)):
        for wn,wr in(('until back at mean',lambda s:F),('wrong if beyond 3.5 sd or yields justify',lambda s:(s*x>3.5)|(s*y60<-1.5))):
            i,j,p,d=trades(x,ok,wr(1),wr(-1),2.,0.,f0);q=~np.isnan(sd[i-1,p]);i,j,p,d=i[q],j[q],p[q],d[q];own,lr=res(i,j,p,d);row=[k,nm,wn]
            for a,b in((2002,2012),(2013,2023),(2024,2026)):u=(yr[i]>=a)&(yr[i]<=b);m_,t_=tt(own[u],i[u]);row+=[m_,t_]
            e=np.exp(lp[i,p]);pp=lr*e/np.where(e>20,.01,.0001);O.append(row+[(pp>0).mean()*100,pp[pp>0].mean(),pp[pp<=0].mean(),len(i)/297,(j-i).mean()])
print(pd.DataFrame(O,columns='mean pairs exit 02-12 t 13-23 t 24-26 t win pip+ pip- n/mo days'.split()).round(2).to_string(index=False))
