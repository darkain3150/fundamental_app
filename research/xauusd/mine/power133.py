"""133巡目: 広げた語彙の探索で、仕込んだ力が見つかる割合。決めごとは TICK_RESULTS.md。使い方: power133.py 試す組の数 世界の数"""
import os,time
t0_=time.time();p_=os.path.join(os.path.dirname(os.path.abspath(__file__)),'gate127.py');s_=open(p_,encoding='utf-8').read();i_0=s_.index("REL=[0,1,2");exec(compile(s_[:i_0].replace('lex127_tmp','lex133_tmp'),p_,'exec'))
SS=(.5,.8,1.2,1.6,2.);NN=(1,10,100)
def m3(f): return np.array([(Xr[:,d]@f[d])/len(d) for d in D])*252**.5
def ag(q): z=(q-q.mean(1,keepdims=True))/q.std(1,keepdims=True);return ((z[0]*z[1]).mean()+(z[0]*z[2]).mean()+(z[1]*z[2]).mean())/3
def w3(s):
    r=np.random.default_rng([133,s]);q=m3(r.choice(np.array([-1,1],'f4'),Xr.shape[1]));o=[[q.min(0).max(),ag(q),0.]]
    for n in NN:
        I=r.choice(q.shape[1],n,replace=False)
        for v in SS: p=q.copy();p[:,I]+=v;l=p.min(0);o.append([l.max(),ag(p),np.isin(np.argpartition(-l,100)[:100],I).sum()/n])
    return o
if __name__=='__main__':
    db=B.db[B.wk];D=[np.flatnonzero(db==i) for i in range(3)];Xr=G[ID].astype('f4')-K[ID].astype('f4');sd=A[ID][:,1]
    for s in(0,1): Xr[sd==s]-=Xr[sd==s].mean(0)
    for d in D: Xr[:,d]/=Xr[:,d].std(1,keepdims=True)
    q=m3(np.ones(Xr.shape[1],'f4'));a=(float(q.min(0).max()),float(ag(q)))
    with mp.get_context('fork').Pool(4) as P: U=np.array(P.map(w3,range(nw),chunksize=4))
    L=np.percentile(U[:,0],95,axis=0);print('組',len(Xr),'世界',nw,'低い方の最大の線',L[0].round(2),'残り方の線',L[1].round(4));print('本物: 低い方の最大',round(a[0],2),'位置%',round((U[:,0,0]<a[0]).mean()*100,1),'残り方',round(a[1],4),'位置%',round((U[:,0,1]<a[1]).mean()*100,1));j=1
    for n in NN:
        for v in SS: u=U[:,j];j+=1;print('仕込み',n,'組 力',v,'| 最大で見つける%',round((u[:,0]>L[0]).mean()*100,1),'上位100に入る%',round(u[:,2].mean()*100,1),'残り方で見つける%',round((u[:,1]>L[1]).mean()*100,1))
    print('秒',round(time.time()-t0_))
