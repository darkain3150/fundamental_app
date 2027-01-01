"""140巡目: 128・129巡目の形を、2006〜2014年を足して測り直す。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_path,cells,prop128,path129
from score import Box
Z=np.load(rb_path.M+'past_05.npz');ms,C,O,N,j,dO,fin,di,ud=[Z[k] for k in('ms','C','O','N','j','dO','fin','di','ud')];C=C.astype(float);n=np.nan_to_num(N[j]);x=C[j-1];nm=ms[j];nd=len(ud);dt=pd.to_datetime(ud,unit='D');wk=((ud+3)%7<5)&(dt>='2006-02-01')
B=Box(rb_path.M+'lex3_tmp.npz');F=path129.five();WB,_=path129.pos(F,B);WB=WB/np.where(B.N>0,B.N,1)*(B.N>0)
WA=[prop128.pos(x,n,np.zeros(len(x),int)),path129.sigs(ms,C,nm,n)/np.where(n>0,n,1)*(n>0)];c=len(x)//2;print('先読みの食い違い',int((~np.isclose(prop128.pos(x[:c],n[:c],np.zeros(c,int)),WA[0][:,:c],atol=1e-12)).sum()),int((~np.isclose((lambda q:path129.sigs(ms[:q],C[:q],nm[:c],n[:c]))(np.searchsorted(ms,nm[c-1])+1)/np.where(n[:c]>0,n[:c],1)*(n[:c]>0),WA[1][:,:c],atol=1e-12)).sum()))
WBs=[prop128.pos(B.x,B.N,B.b),WB];one=np.zeros(len(x),np.int64)
def gk(w,a):
    if a: g=np.zeros(nd);k=np.zeros(nd);cells.parts(w,dO,fin,n,np.zeros(len(x),bool),one,np.zeros(1),di,.0086,g,k);return g,k
    g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k);return g,k
def dem(W,a):
    d_,N_,m=(di,n,nd) if a else (B.di,B.N,B.nd);P=[wk] if a else [B.wk&(B.db==i) for i in range(3)];l=gk(np.where(N_>0,1/np.where(N_>0,N_,1),0.),a)[0];ct=np.bincount(d_,minlength=m);G=np.array([gk(w,a)[0] for w in W]);X=G.copy()
    for i,w in enumerate(W):
        e=np.bincount(d_,w*N_,minlength=m)/ct
        for p in P: X[i,p]-=e[p]*l[p].mean()
    return X[:,wk if a else B.wk]
s=lambda y:y.mean(-1)/y.std(-1)*252**.5;rng=np.random.default_rng(140)
for nm_,wa,wb in zip(('128巡目の24形','129巡目の16形'),WA,WBs):
    a,b=dem(wa,1),dem(wb,0);za,zb=s(a),s(b);v=(za*zb).mean();U=np.array([((((rng.choice([-1.,1.],a.shape[1])*a).mean(1)/a.std(1))*((rng.choice([-1.,1.],b.shape[1])*b).mean(1)/b.std(1))).mean()*252) for _ in range(2000)])
    print(nm_,'残り方',round(v,3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1));print('  A',za.round(2),'\n  B',zb.round(2));f=np.sign(za);g,k=gk((wb*f[:,None]).mean(0),0);P=[B.wk&(B.db==i) for i in range(3)];print('  Aの向きで持つ: 費用前',[round(float(s(g[p])),2) for p in P],'費用後',[round(float(s((g-k)[p])),2) for p in P])
