"""T054の確認: ①入る日を11通りずらした同じ持ち方(損切りの距離はATR比で移す) ②10本固定の幅との合成ではなく、H4の抜け・4時間足の箱との合成 ③元の決済で30日を超えて持った取引の仮説。XAU_TF=60。"""
from rr_fix import *
M,H=load();nz=lambda D,ds=M.ds:why.norm_(pd.Series(D,ds)).loc['2023-07-01':];B=[(x,prep(M,x)) for _,x in H if x[0]=='B'];c_,a_=M.b.F['c'],M.b.F['a'];dy=pd.factorize(pd.DatetimeIndex(M.b.F['day']))[0];m_=M.b.F['m'];key={(d,q):i for i,(d,q) in enumerate(zip(dy,m_))}
def shf(a,k):
    sg,md,px,sd,g=a;s2=np.full(M.n,np.nan);p2=np.full(M.n,np.nan);o_=[]
    for b in sg:
        j=key.get((dy[b]+k,m_[b]))
        if j is None or not M.ok[j]: continue
        s2[j]=c_[j]+(sd[b]-c_[b])/a_[b]*a_[j]
        if md: p2[j]=c_[j]+(px[b]-c_[b])/a_[b]*a_[j]
        o_.append(j)
    return np.array(sorted(o_),np.int64),md,(p2 if md else px),s2,g
if __name__=='__main__':
    L=Life(M)
    for x,_ in B:
        T,_2=L.one(x,'B');h=(T[:,2]-T[:,1])/1440 if len(T) else np.array([0]);w=T[h>30] if len(T) else T
        if len(w): print('③30日超',x[2][:40],'|',len(w),'回 最長(取引分/1440)',round(h.max()),'日 その損益R',(w[:,3]/w[:,4]).round(1).tolist(),'| 決済式',x[8][:80])
    for rr in(2.,3.):
        r=sum(fix(M,a,rr)[1] for _,a in B);r1=sum(fix(M,a,rr,1)[1] for _,a in B);N=[sum(fix(M,shf(a,k),rr)[1] for _,a in B) for k in range(20,221,20)];sh_=[why.sh(nz(z)) for z in N]
        print(f'①{rr:.0f}R 実際 {r.sum():+.0f}R シャープ{why.sh(nz(r)):.2f} | ずらし11 計',[int(z.sum()) for z in N],'シャープ',[round(float(z),2) for z in sh_],'実際以上',sum(z>=why.sh(nz(r)) for z in sh_))
        np.save(S+f'rr60_{rr:.0f}.npy',np.array([r,r1]))
