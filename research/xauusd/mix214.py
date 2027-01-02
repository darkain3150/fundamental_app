"""214巡目: 候補2と案2の比重を通貨のまっすぐさで替える。決めごとは TICK_RESULTS.md。使い方: mix214.py(案2の日ごとの損益は a214.npz に残す)"""
import sys,os;sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/mine',H+'/loop',H,H+'/../fx']
import numpy as np,pandas as pd
W=os.environ['XAU_WORK'].rstrip('/')+'/'
def parts():
    from book209 import job;import recent as r;o={};sd={}
    for S in'AB':
        g=r.G(S+'.npz');v=job(('案2',S))[2];o[S]=(g.ud,g.wk,g.c,[x[0] for f,x in v])
    sd=lambda S,y:y[o[S][1]].std();O=dict(A='B',B='A');R={}
    for S in'AB': u,k,c,ys=o[S];R[S]=(u,k,c/sd(O[S],o[O[S]][2]),sum(y/sd(O[S],z) for y,z in zip(ys,o[O[S]][3]))/len(ys))
    return R
def state():
    import fx,regime187 as q
    D=pd.concat([q.daily(t*60000,((b+a)/2)[:,3]) for c in fx.PAIR for t,b,a in[fx.raw(c,range(2019,2026))]],axis=1,keys=fx.PAIR).dropna();e=q.eff(D).mean(axis=1);return q.rank(e),D
yr=lambda y:y.mean()/y.std()*252**.5
if __name__=='__main__':
    R=parts();st,D=state();print('状態の日数',int(st.notna().sum()),'流れの割合',round(float(st.mean()),2),str(st.dropna().index[0].date()));V=[]
    np.savez(W+'a214.npz',**{f'{S}_{n}':R[S][i] for S in R for i,n in enumerate(('ud','wk','c','y'))})
    for S in'AB':
        u,k,c,y=R[S];d=pd.to_datetime(u[k],unit='D');c,y=pd.Series(c[k],d),pd.Series(y[k],d);s=pd.Series([st[:x-pd.Timedelta('1D')].iloc[-1] for x in d],d);assert s.notna().all()
        f=c+.5*y;g=np.where(s==1,1.25*c+.25*y,.75*c+.75*y);g=pd.Series(g,d);X=g/g.std()-f/f.std();V.append(X)
        def mo(v): m=v.groupby(v.index.to_period('M')).sum()<0;r=m.groupby((~m).cumsum()).sum().max();return f'マイナス月 {int(m.sum())}/{len(m)} 最長 {int(r)}'
        rot=[]
        for h in range(4,len(d)//5-4):
            z=np.roll(s.values,h*5);w=pd.Series(np.where(z==1,1.25*c+.25*y,.75*c+.75*y),d);rot.append(yr(w))
        print(S,'流れの日',round(s.mean(),2),'入れ替わり',int((s.diff().abs()>0).sum()),'| 候補2 流れ',round(yr(c[s==1]),2),'もみ合い',round(yr(c[s==0]),2),'| 案2 流れ',round(yr(y[s==1]),2),'もみ合い',round(yr(y[s==0]),2),'| 固定',round(yr(f),2),mo(f),'切替',round(yr(g),2),mo(g),'÷誤差',round(X.mean()/X.std()*len(X)**.5,2),'位置',round(np.mean(np.array(rot)<yr(g))*100,1))
    X=pd.concat(V);print('両期間 ÷誤差',round(X.mean()/X.std()*len(X)**.5,2))
