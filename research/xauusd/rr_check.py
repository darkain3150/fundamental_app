"""T030 ユーザー想定の形: 損切り=仮説の位置、利確=損切り幅×RR(1と1.5)、利確幅2$以上の合図だけ。成行の仮説のみ、1仮説で同時に1本。
同じ1分に両方触れたら損切り扱い。値動きの幅(gross)から往復0.4$を引く。比較の測定だけで、箱には入れない(R22)。"""
from free import *
import numba as nb
from logics10 import L10
@nb.njit(cache=True)
def br(o,h,l,no,e,st,sd,rr,lim,n):
    R=[];last=-1
    for j in range(len(e)):
        k=e[j]
        if k<=last or k>=n or no[k]: continue
        p=o[k];d=sd*(p-st[j])
        if not d>0 or d*rr<lim: continue
        tp=p+sd*rr*d;g=np.nan
        for i in range(k,n):
            lo,hi=(l[i],h[i]) if sd>0 else (-h[i],-l[i])
            if lo<=sd*st[j]: g=min(sd*o[i],sd*st[j])-sd*p;break
            if hi>=sd*tp: g=rr*d;break
        if np.isnan(g): break
        last=i;R.append((k,i,g,d))
    return R
if __name__=='__main__':
    M=Free();o,h,l=M.raw[:3];out=[]
    own=[('専用',x) for x in L10] if TF==1 else []
    for nm,x in own+[('縮小',x) for _,x in pool()]:
        if x[5]: continue
        sd=1 if x[0]=='B' else -1;en=np.nan_to_num(M.f(x[4]))>0;sg=np.flatnonzero(en&~(np.nan_to_num(P(en))>0)&M.ok);sg=sg[sg+1<M.n];st=M.f(x[6])[sg]
        for rr in(1.,1.5):
            z=np.array(br(o,h,l,M.no,M.i0[sg+1],st,sd,rr,2.,len(o))).reshape(-1,4);out.append(pd.DataFrame(z.astype(np.float64),columns=list('入出gd')).assign(元=nm,売買=x[0],仮説=x[2],RR=rr))
    T=pd.concat(out,ignore_index=True).astype({'元':'category','売買':'category','仮説':'category'});T['年']=M.b.A.d.srv.dt.year.values[T.入.astype(int)];T['net']=T.g-.4;T.to_pickle(S+f'rr{TF}.pkl')
    for (nm,sd,rr),q in T.groupby(['元','売買','RR'],observed=True):
        need=100*((q.d+.4)/(q.d*(1+rr))).mean();w=q.g>0;b=q.groupby('仮説',observed=True).net.agg(['sum','size']);b=b[b['size']>=100]
        print(f"足{TF} {nm} {sd} RR{rr} 回数{len(q)} 損切り幅中央{q.d.median():.2f}$ 勝ち平均(差引後){q.net[w].mean():.2f} 負け平均{q.net[~w].mean():.2f} 勝率{w.mean()*100:.1f} コスト0の分岐{100/(1+rr):.1f} コスト込みの分岐{need:.1f} 1回あたり前{q.g.mean():+.3f}$ 後{q.net.mean():+.3f}$ 保有中央{(q.出-q.入).median():.0f}分 | 100回以上の仮説{len(b)} 差引後黒字{(b['sum']>0).sum()}")
