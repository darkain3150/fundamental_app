"""141巡目: 時刻の部分の量と売買しない幅を、2006〜2014年だけで選ぶ。決めごとは TICK_RESULTS.md"""
import numpy as np,pandas as pd,rb_path,cells,calm,net
from score import Box
Z=np.load(rb_path.M+'past_05.npz');j=Z['j'];n=np.nan_to_num(Z['N'][j]);nd=len(Z['ud']);wk=((Z['ud']+3)%7<5)&(pd.to_datetime(Z['ud'],unit='D')>='2006-02-01');st=Z['st'][j];UA,WA=Z['T'][j],Z['W'][j];one=np.zeros(len(j),np.int64);sr=lambda y:y.mean(-1)/y.std(-1)*252**.5
def ya(w): g=np.zeros(nd);k=np.zeros(nd);cells.parts(w,Z['dO'],Z['fin'],n,np.zeros(len(j),bool),one,np.zeros(1),Z['di'],.0086,g,k);return g-k
def form(u,r,q,h,N,st,b):
    w=q*u+r;o=np.zeros(len(w))
    for i in np.unique(b): m=b==i;o[m]=net.band(w[m],N[m],st[m],b[m],h*np.abs(w[m]*N[m]).mean()) if h else w[m]
    return o
T={(q,h):sr(ya(form(UA,WA-UA,q,h,n,st,one))[wk]) for q in(1.,.5,0.) for h in(0.,.25,.5,1.)};print('2006-14 の費用後',{k:round(float(v),3) for k,v in T.items()});k=max(T,key=T.get);print('選んだ形(量,幅)',k)
B=Box(rb_path.M+'lex3_tmp.npz');u,r=calm.split(B)
def yb(w): g=np.zeros(B.nd);c=np.zeros(B.nd);cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,c);return g-c
a,c=yb(u+r),yb(form(u,r,*k,B.N,B.st,B.b));rng=np.random.default_rng(141)
for nm,p in zip(('s1','s2','s3'),[B.wk&(B.db==i) for i in range(3)]):
    A,C=a[p],c[p];m=len(A)//5;X,Y=A[:m*5].reshape(m,5),C[:m*5].reshape(m,5);I=rng.integers(m,size=(2000,m));d=sr(Y[I].reshape(2000,-1))-sr(X[I].reshape(2000,-1));print(nm,'元',sr(A).round(3),'選んだ形',sr(C).round(3),'差',(sr(C)-sr(A)).round(3),'0以下の割合%',round((d<=0).mean()*100,1),'誤差',d.std().round(3))
