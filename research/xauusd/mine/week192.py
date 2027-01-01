"""192巡目: 年の始値より下の金曜午後の売り。決めごとは ../TICK_RESULTS.md。使い方: week192.py look / week192.py / week192.py fx"""
import sys,os
ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H]
import numpy as np,pandas as pd,case188 as k8
m=k8.m;SL=[(d,h) for d in range(5) for h in(3,8,11,13,15)];C0=(4,15)
def prep(B):
    T,sv=B.tf(15);e=T.e.values;c=T.c.values.astype(float);yr=pd.to_datetime(sv[T.s.values],unit='m').year.values
    return dict(e=e,c=c,sv=sv[T.s.values],yo=pd.Series(c).groupby(yr).transform('first').values,N=B.N[e],w=B.nw[e],q=B.nm[e]+5,yr=yr)
def rec(B,p,slot,low,cut=False):
    g=(p['w']==slot[0])&(p['q']==slot[1]*60)&((p['c']<p['yo']) if low else (p['c']>p['yo']))
    return dict(e=p['e'],c=p['c'],sv=p['sv'],sg=np.where(g,-1,0).astype(np.int64),sd=p['N'],tm=1,mA=1.,A=p['N'],mb=92,force=(B.nw==4)&(B.nm>=16*60+45) if cut else np.zeros(len(B.ms),bool))
def job(a):
    S,j=a;B=k8.load(S,15,j);p=prep(B);o={}
    def go(R):
        y,t,bl=k8.go(B,R);t['f']=B.kc[t.E]+B.kc[t.X];t['h']=(B.ms[t.X]-B.ms[t.E])/3600000;t['yr']=pd.to_datetime(B.ms[t.E],unit='ms').year;return y,t,bl,int((R['sg']!=0).sum())
    o['ヘ']=go(rec(B,p,C0,True));o['上']=go(rec(B,p,C0,False));o['またがない']=go(rec(B,p,C0,True,True));sm=lambda r:(r[0],len(r[1]),(r[1].p+r[1].f).sum())
    o['枠']=[(sm(go(rec(B,p,s,True))),sm(go(rec(B,p,s,False)))) for s in SL if s!=C0];return a,o
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=lambda v,n=3:[round(float(a),n) for a in v]
    if 'look' in ARG:
        d=m.bars('A');g=m.engine.Side(m.engine.W+'A.npz');A,B=k8.Base('A',d,g),k8.Base('A',d.iloc[:400001].copy().reset_index(drop=True),g);p,q=prep(A),prep(B);z=len(q['e'])-2;lim=q['e'][z-1];a,b=rec(A,p,C0,True),rec(B,q,C0,True)
        u,v=k8.go(A,a)[1],k8.go(B,b)[1];u,v=u[u.X<lim],v[v.X<lim];k=['D','E','X','e','x'];print('合図',int((b['sg'][:z]!=0).sum()),'食い違い',int((a['sg'][:z]!=b['sg'][:z]).sum()),'取引',len(u),len(v),int((np.abs(u[k].values-v[k].values)>1e-9).any(1).sum()) if len(u)==len(v) else -1)
        R,t,bl=k8.go(A,a);o,h,l,c=A.a;t0=pd.to_datetime(A.ms[t.E],unit='ms',utc=True).tz_convert('America/New_York');print('建てた曜日・時刻',pd.Series(t0.strftime('%a %H:%M')).value_counts().head(4).to_dict(),'合図',int((a['sg']!=0).sum()),'取引',len(t),'停止で見送り',bl)
        E=set(p['e']);bad=0                                                             # 別の書き方: 1取引ずつ5分足を歩く
        for r in t.itertuples():
            i=r.E;S=p['c'][np.searchsorted(p['e'],i-1)]+A.N[i-1];lo=1e18;n=0;out=None;pc=False
            while out is None:
                if pc: out=(i,o[i]);break
                if h[i]>=S: out=(i,S if o[i]<S else o[i]);break
                lo=min(lo,l[i],o[r.E] if i==r.E else 1e18)
                if i in E:
                    n+=1;S=min(S,lo+A.N[i])
                    if n>=92: pc=True
                i+=1
                if i>=len(o): out=(len(o)-1,c[-1])
            bad+=out[0]!=r.X or abs(out[1]-r.x)>1e-6
        print('別計算との食い違い',bad,'/',len(t),'終わり方(1損切り 2時間)',t.w.value_counts().to_dict(),'保有h 中央',round(float(np.median((A.ms[t.X]-A.ms[t.E])/3600000)),1));sys.exit()
    J=range(7) if 'fx' in ARG else [-1];G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB']
    with ProcessPoolExecutor(3) as Q: R=dict(Q.map(job,[(s,j) for s in'AB' for j in J]))
    import pickle;pickle.dump(R,open(m.M+('week192fx.pkl' if 'fx' in ARG else 'week192.pkl'),'wb'))
    te=lambda ys:round(float((lambda v:v.mean()/(v.std()+1e-12)*len(v)**.5)(np.concatenate([y[g.wk] for y,g in zip(ys,G)]))),2);pre={}
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];o.append(round(G[k].gain(ys[k],(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12)),3))
        return o
    for k in('ヘ','上','またがない'):
        t=[pd.concat([R[s,j][k][1] for j in J]) for s in'AB'];y=[sum(R[s,j][k][0] for j in J)/len(J) for s in'AB'];pre[k]=np.array([(a.p+a.f).mean() for a in t])
        print(k,'回数',[len(a) for a in t],'1回N後',f([a.p.mean() for a in t],4),'前',f(pre[k],4),'勝率',f([(a.p>0).mean() for a in t],2),'年率',f([g.whole(a) for a,g in zip(y,G)],2),'÷誤差',te(y),'候補2への差',gain(y),'相関',f([np.corrcoef(a[g.wk],g.c[g.wk])[0,1] for a,g in zip(y,G)],2),'保有h',f([a.h.median() for a in t],0))
        if k=='ヘ':
            sy=np.array([[g.whole(sum(R[s,j]['枠'][q][0][0] for j in J)/len(J)) for q in range(24)] for s,g in zip('AB',G)]);w=[g.whole(a) for a,g in zip(y,G)];print('  年率の位置',[round(float((sy[i]<w[i]).mean()*100)) for i in(0,1)],'24枠の中央・最大',f(np.median(sy,1),2),f(sy.max(1),2));print('  年ごと(回数, 合計N)',{int(a):(len(b),round(float(b.p.sum()),1)) for a,b in pd.concat(t).groupby('yr')})
    av=lambda s,q,w:sum(R[s,j]['枠'][q][w][2] for j in J)/max(1,sum(R[s,j]['枠'][q][w][1] for j in J));b=np.array([[av(s,q,0)-av(s,q,1) for q in range(24)] for s in'AB']);d=pre['ヘ']-pre['上'];print('差(下-上、費用前)',f(d,4),'位置',[round(float((b[i]<d[i]).mean()*100)) for i in(0,1)],'24枠の中央',f(np.median(b,1),4))
