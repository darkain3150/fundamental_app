"""The three states that paid with their own exit in both 2024 and 2025, on 2002-2026 daily, same broken-pair controls as pair27."""
from pair27 import *
def far(x,on):
    r=np.zeros(x.shape);p=np.zeros(28)
    for t in range(len(x)):v=np.nan_to_num(x[t]);p=np.where((p>0)&(v>=0)|(p<0)&(v<=0),0,p);p=np.where(v>on,-1,np.where(v<-on,1,p));r[t]=p
    return r
vv=np.nan_to_num(vz.ffill(limit=5).to_numpy())[:,None];D={'month stretch comes back':far(g(m(20)),1.5),'carry with fear falling':np.where(vv<0,np.sign(np.nan_to_num(g(R3.ffill(limit=5)))),0),'fear rising: havens':np.where(vv>.05,np.sign(np.nan_to_num(g(beta*-1.))),0)};O=[]
for n,x in D.items():
    i,j,p,d=trades(x,T,F,F,.5,0.,f0);k=~np.isnan(sd[i-1,p])&~np.isnan(lp[i,p])&~np.isnan(lp[j,p]);i,j,p,d=i[k],j[k],p[k],d[k];h=j-i;own,lr=res(i,j,p,d);mix=np.mean([res(i,np.minimum(i+h[rng.permutation(len(h))],N-1),p,d)[0] for _ in range(100)],0)
    for a,b in((2002,2012),(2013,2023),(2024,2026)):
        u=(yr[i]>=a)&(yr[i]<=b);sh_=[np.nanmean(res((i[u]-f0+s)%(N-f0-300)+f0,np.minimum((i[u]-f0+s)%(N-f0-300)+f0+h[u],N-1),p[u],d[u])[0]) for s in range(130,N-f0-400,97)];q=lr[u]*np.exp(lp[i,p][u])/np.where(np.exp(lp[i,p][u])>20,.01,.0001);O.append([n,f'{a}-{b}',u.sum()/((b-a+1)*12 if b<2026 else 33),h[u].mean(),(own[u]>0).mean()*100,q[q>0].mean(),q[q<=0].mean(),*tt(own[u],i[u]),mix[u].mean(),np.mean(sh_),(np.array(sh_)>=own[u].mean()).mean()])
print(pd.DataFrame(O,columns='state yrs n/mo days win pip+ pip- own t mixed shift p'.split()).round(2).to_string(index=False))
