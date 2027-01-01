"""132巡目: 力を仕込んだ世界で、残り方の線が何割見つけるか。決めごとは TICK_RESULTS.md。使い方: power132.py 世界の数"""
import sys,time,numpy as np,rb_path
from multiprocessing import get_context
z=np.load(rb_path.M+'forms131.npz');X=z['Gx'].astype('f4');db=z['db'];fam=z['fam'];D=[np.flatnonzero(db==i) for i in range(3)];NM=('外部の日次','ほかの市場','暦','値動きの性質','動き方','時刻','全部');SS=(0.,.3,.5,.8,1.2);PP=(.1,.25,.5,1.)
for d in D: X[:,d]/=X[:,d].std(1,keepdims=True)
IX=[np.flatnonzero(fam==i) for i in range(6)]+[np.arange(len(X))]
def job(s):
    r=np.random.default_rng(132000+s);f=r.choice(np.array([-1,1],'f4'),X.shape[1]);Y=[X[:,d]*f[d] for d in D];m=np.array([y.mean(1) for y in Y]);sg=r.choice([-1.,1.],len(X));u=r.random(len(X));o=np.zeros((7,len(SS),len(PP),2))
    for a,I in enumerate(IX):
        rk=u[I].argsort().argsort()
        for c,p in enumerate(PP):
            on=(rk<max(1,round(p*len(I))))*sg[I]
            for b,v in enumerate(SS):
                q=(m[:,I]+on*v/252**.5)*252**.5;o[a,b,c,0]=((q[0]*q[1]).mean()+(q[0]*q[2]).mean()+(q[1]*q[2]).mean())/3;k=[]      # 1日の揺れは1にそろえてある(足した力による揺れの変化は無視できる)
                for h in range(3): g=np.sign(q.sum(0)-q[h]);y=(g[:,None]*Y[h][I]).mean(0);k.append((y.mean()+(g*on).mean()*v/252**.5)/y.std()*252**.5)
                o[a,b,c,1]=np.mean(k)
    return o
if __name__=='__main__':
    t=time.time();n=int(sys.argv[1])
    with get_context('fork').Pool(4) as P: R=np.array(P.map(job,range(n),chunksize=5))
    np.savez(rb_path.M+'power132.npz',R=R)
    for a,nm in enumerate(NM):
        L=np.percentile(R[:,a,0,0,0],95);print(nm,len(IX[a]),'線',L.round(3))
        for c,p in enumerate(PP): print('  割合',p,' 見つける割合%',dict(zip(SS[1:],((R[:,a,1:,c,0]>L).mean(0)*100).round(0))),' まとめた年率シャープ',dict(zip(SS,R[:,a,:,c,1].mean(0).round(2))))
    print('世界',n,'秒',round(time.time()-t))
