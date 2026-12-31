"""T060 書き手(仮説を書いた推論)に力があるかの検査。手書きの仮説ごとに、合図を別の日の同じ時刻へずらした40通り(5営業日刻みで前後100日)と、1回あたりの損益(R、費用後)の順位を比べる。
推論に力がなければ順位は平均50%。決済は全仮説とも2Rにそろえ、入り口の理由だけを比べる。XAU_TF=60/15、引数 part N で分けて動かし、merge で集計。"""
import sys,os
from rr_fix import *
KS=[k for k in range(-100,101,5) if k]
def part(p,N):
    M,H=load();c_,a_=M.b.F['c'],M.b.F['a'];dy=pd.factorize(pd.DatetimeIndex(M.b.F['day']))[0];m_=M.b.F['m'].astype(int);nd=dy.max()+1;ix=np.full((nd,1441),-1);ix[dy,m_]=np.arange(M.n);yr=pd.DatetimeIndex(M.ds).year.values;out=[]
    def res(T):
        T=T[M.dm[T[:,1].astype(int)]>=0];r=T[:,3]/T[:,4] if len(T) else np.zeros(0);y=yr[M.dm[T[:,1].astype(int)]] if len(T) else np.zeros(0);return [(len(r[q]),r[q].sum()) for q in (y<2025,y==2025)],r
    for i,(b_,x) in list(enumerate(H))[p::N]:
        a=prep(M,x);sg,md,px,sd,g=a;R0,r0=res(fix(M,a,2.)[0])
        if len(r0)<20: continue
        S_=[]
        for k in KS:
            d=dy[sg]+k;ok=(d>=0)&(d<nd);b=sg[ok];j=ix[d[ok],m_[b]];ok=j>=0;b,j=b[ok],j[ok];ok=M.ok[j];b,j=b[ok],j[ok];s2=np.full(M.n,np.nan);p2=np.full(M.n,np.nan);s2[j]=c_[j]+(sd[b]-c_[b])/a_[b]*a_[j]
            if md: p2[j]=c_[j]+(px[b]-c_[b])/a_[b]*a_[j]
            S_.append(res(fix(M,(np.unique(j),md,p2 if md else px,s2,g),2.)[0]))
        out.append(dict(i=i,s=x[0],nm=x[2][:46],R=R0,r=r0,SR=[q[0] for q in S_],Sr=[q[1] for q in S_]))
    pickle.dump(out,open(S+f'skill{TF}_{p}.pkl','wb'));print(TF,p,len(out),flush=True)
mean=lambda R:sum(q[1] for q in R)/max(sum(q[0] for q in R),1)
pr=lambda v,o:((o<v).sum()+.5*(o==v).sum())/len(o)
def merge(N,nm=None):
    O=[z for p in range(N) for z in pickle.load(open(S+f'skill{TF}_{p}.pkl','rb'))];rg=np.random.default_rng(0)
    for sd,n_ in(('BS','全部'),('B','買い'),('S','売り')):
        Q=[z for z in O if z['s'] in sd];A=np.array([mean(z['R']) for z in Q]);B=np.array([[mean(r) for r in z['SR']] for z in Q]);p=np.array([pr(a,b) for a,b in zip(A,B)])
        nul=np.array([np.mean([pr(b[k],np.delete(b,k)) for b in B]) for k in range(B.shape[1])]);t9=np.array([np.mean([pr(b[k],np.delete(b,k))>=.9 for b in B]) for k in range(B.shape[1])])
        print(f'{TF}分足 {n_} {len(Q)}本 {sum(len(z["r"]) for z in Q)}回 1回平均R 実際 {A.mean():+.3f} ずらし {B.mean():+.3f} | 順位の平均 {p.mean()*100:.1f}% (力がない時の幅 {np.percentile(nul,2.5)*100:.1f}〜{np.percentile(nul,97.5)*100:.1f}%) | 上位1割に入る {np.mean(p>=.9)*100:.1f}% (力がない時 {t9.mean()*100:.1f}%、幅 {np.percentile(t9,2.5)*100:.1f}〜{np.percentile(t9,97.5)*100:.1f}%)')
        ph=[np.array([pr(z['R'][h][1]/max(z['R'][h][0],1),np.array([r[h][1]/max(r[h][0],1) for r in z['SR']])) for z in Q]) for h in(0,1)];ok=np.array([min(z['R'][0][0],z['R'][1][0])>=10 for z in Q]);a,b=ph[0][ok],ph[1][ok];hi=a>=.8
        print(f'   2023-24年に上位2割だった {hi.sum()}/{ok.sum()}本の、2025年の順位の平均 {b[hi].mean()*100:.1f}% / 残り {b[~hi].mean()*100:.1f}%')
        if sd=='BS':
            for f in(.05,.1,.2):   # 仕組みの点検: ずらした合図(力なし)から負けの f を抜き、力のある書き手を人工的に作る
                k=20;v=[];gain=[]
                for z,b in zip(Q,B):
                    r=z['Sr'][k];L_=np.flatnonzero(r<0);q=np.delete(r,rg.choice(L_,int(round(len(L_)*f)),replace=False)) if len(L_) else r
                    if len(q): v.append(pr(q.mean(),np.delete(b,k)));gain.append(q.mean()-r.mean())
                print(f'   点検: 負けの{f*100:.0f}%を避けられる書き手なら 順位の平均 {np.mean(v)*100:.1f}% (1回 {np.mean(gain):+.3f}R、同じずらしの元の順位 {nul[k]*100:.1f}%)')
if __name__=='__main__':
    if sys.argv[1]=='merge': merge(int(sys.argv[2]))
    else: part(int(sys.argv[1]),int(sys.argv[2]))
