"""⑨負けの大きさをそろえる配分 ⑤口座で守る"""
import sys
from def_a import *
from crit import *
N=['C1','C2L','C3','C4','E5'];mo=lambda g:pd.DatetimeIndex(g.xt).to_period('M');de=q[q.y<2025];M=de.assign(m=mo(de)).pivot_table(index='m',columns='s',values='R',aggfunc='sum').reindex(columns=N).fillna(0)
dn=(M.clip(upper=0)**2).mean()**.5;c={s:de[de.s==s].sort_values('x').R.cumsum() for s in N};dd=pd.Series({s:(v.cummax().clip(lower=0)-v).max() for s,v in c.items()})
cur=pd.Series(dict(C1=1.,C2L=1.,C3=1.,C4=1.,E5=2.));A5=cur.copy();A5.C4=0;W={'A+E5(基準)':A5,'C4も同額':cur,'下振れの逆数':(1/dn)/(1/dn).mean(),'最大下落の逆数':(1/dd)/(1/dd).mean()}
K=dict(dlim=.03,tlim=.065);last=np.flatnonzero(np.r_[A.day[1:]!=A.day[:-1],True]);yr=pd.DatetimeIndex(A.day[last]).year[1:]
def rk(w): return [w.C1,w.C2L,w.C3,w.C4,w.E5]
def run(w,sc,**k): return go(A,e,[sc*v for v in rk(w)],**{**K,**k})
def eq(r): x=r['q'].copy();x[0]=1e7;return np.diff(x[last])/1e7
def ddn(x): c=np.cumsum(x);return (np.maximum.accumulate(np.r_[0,c])[1:]-c).max()*100
def show(n,r):
    x=eq(r);m=r['m'];o=f'{n}'
    for a,k,mm in(('設計',yr<2025,m[m.index<'2025']),('2025',yr==2025,m[m.index>='2025'])): v=x[k];o+=f' | {a} 月平均{mm.mean()*100:+.2f} 下落{ddn(v):.1f} 年利益/下落{v.sum()/ (k.sum()/252)*100/ddn(v):.1f} マイナス月{(mm<0).sum()} 最悪月{mm.min()*100:+.1f} シャープ{v.mean()/v.std()*252**.5:.2f}'
    print(o+f" | 全期間 {txt(m)} 最低{r['mintot']*100:.1f} 失格{r['ndis']}",flush=True)
if __name__=='__main__':
    if sys.argv[1]=='9':
        print('設計の下振れ(R/月)',dn.round(2).to_dict(),'最大下落R',dd.round(1).to_dict())
        for e5 in(True,False):
            T=None
            for n,w in W.items():
                w=w.copy()
                if not e5: w.E5=0
                if T is None: sc=.005;r=run(w,sc);T=ddn(eq(r)[yr<2025])
                else:
                    sc=.002
                    while sc<.02 and ddn(eq(run(w,sc+.0005))[yr<2025])<=T and run(w,sc+.0005)['mintot']>-.06: sc+=.0005
                    r=run(w,sc)
                print(n,'E5あり' if e5 else 'E5なし','1回のリスク%',{s:round(sc*v*100,2) for s,v in zip(N,rk(w))});show('  ',r)
                if e5:
                    for sw in(.25,.5): show(f'   スワップ-{sw}$',run(w,sc,swap=sw))
                    for z in(.8,1.2): show(f'   ロット{z}倍',run(w,sc*z))
    else:
        g=q.sort_values('ei').reset_index(drop=True);gm=mo(g).astype(str).values;em=pd.DatetimeIndex(g.t).to_period('M').astype(str).values
        def acct(w,sc,rule,par):
            ev=sorted([(x,0,i) for i,x in enumerate(g.x)]+[(ei,1,i) for i,ei in enumerate(g.ei)]);b=np.zeros(len(g));eqy=0.;pk=0.;mp={};P=[]
            for t,k,i in ev:
                if k==0: v=b[i]*g.R[i];eqy+=v;pk=max(pk,eqy);mp[gm[i]]=mp.get(gm[i],0)+v;P.append(v)
                else:
                    r=sc*w[g.s[i]];u=mp.get(em[i],0.)
                    if rule=='月停止' and u<=-par: r=0
                    if rule=='下落で半減': r*=.5**int((pk-eqy)/par)
                    if rule=='利益だけで賭ける': r=min(.01,r*.5+par*max(0,u)*w[g.s[i]]/2)
                    b[i]=r
            return b*g.R.values
        def rep(n,v):
            o=n
            for a,k in(('設計',(g.y<2025).values),('2025',(g.y==2025).values)):
                z=pd.Series(v[k]).groupby(gm[k]).sum();d=pd.Series(v[k][np.argsort(g.x[k].values)]).cumsum();D=(d.cummax().clip(lower=0)-d).max();o+=f' | {a} 月平均{z.mean()*100:+.2f} 下落{D*100:.1f} 利益/下落{z.sum()/D:.1f} マイナス月{(z<0).sum()} 最悪月{z.min()*100:+.1f}'
            z=pd.Series(v).groupby(gm).sum();print(o,'|',txt(z))
        for n,w,sc in(('A+E5(基準)',A5,.005),('下振れの逆数',W['下振れの逆数'],.005)):
            print('■',n);rep('  守りなし',acct(w,sc,'',0))
            for ru,ps in(('月停止',(.01,.02)),('下落で半減',(.02,)),('利益だけで賭ける',(.1,.2))):
                for pa in ps: rep(f'  {ru}{pa*100:.0f}%',acct(w,sc,ru,pa))
