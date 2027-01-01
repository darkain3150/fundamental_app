"""143巡目: ほかの市場の向きを候補2に混ぜる。決めごとは TICK_RESULTS.md"""
import glob,os,numpy as np,pandas as pd,rb_path,cells,fast125 as F
from score import Box
R=F.g.R;NM=dict(xagusd='銀',eurusd='ユーロ',audusd='豪ドル',usdjpy='ドル円',gbpusd='ポンド',usdchf='フラン',usdcad='加ドル',nzdusd='NZドル')
def hour(c,d_):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{R}{d_}/{c}_*.csv')) if os.path.getsize(p)>50]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];return pd.Series(d.close.values,index=d.timestamp.values+3600000)
Z=np.load(rb_path.M+'past_05.npz');ms,Cc,dO,fin,di,ud,j=[Z[k] for k in('ms','C','dO','fin','di','ud','j')];n=np.nan_to_num(Z['N'][j]);x=Cc[j-1].astype(float);nm=ms[j];nd=len(ud);dt=pd.to_datetime(ud,unit='D');wk=((ud+3)%7<5)&(dt>='2006-02-01')&(dt<'2014-07-01');B=F.Box(rb_path.M+'lex3_tmp.npz')
def W(msn,x,N,b,d_,lag=0):
    h=np.flatnonzero(msn%3600000==0);gx=pd.Series(x[h].astype(float),index=msn[h]);i24=F.asof(F.sz(gx,24),msn);on=msn%3600000==0;o=[];w=np.zeros(len(x))
    for c in NM:
        s=hour(c,d_);S=[F.asof(F.sz(s,k),msn,lag) for k in(4,24,120)];S.append(S[1]-i24)
        for v in S: z=pd.Series(np.where(on,v,np.nan)).ffill(limit=1).values;F.band(np.clip(z,-1,1),b,w);o.append(np.where(N>0,w/np.where(N>0,N,1),0.))
    return np.array(o)
one=np.zeros(len(x),np.int64);WA,WB=W(nm,x,n,one,'mk05'),W(B.ms,B.x,B.N,B.b,'mk')
def gk(w,a):
    m=nd if a else B.nd;g=np.zeros(m);k=np.zeros(m)
    if a: cells.parts(w,dO,fin,n,np.zeros(len(x),bool),one,np.zeros(1),di,.0086,g,k)
    else: cells.parts(w,B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,.0086,g,k)
    return g,k
def dem(Ws,a):
    d_,N_,m=(di,n,nd) if a else (B.di,B.N,B.nd);P=[wk] if a else [B.wk&(B.db==i) for i in range(3)];l=gk(np.where(N_>0,1/np.where(N_>0,N_,1),0.),a)[0];ct=np.bincount(d_,minlength=m);X=np.array([gk(w,a)[0] for w in Ws])
    for i,w in enumerate(Ws):
        e=np.bincount(d_,w*N_,minlength=m)/ct
        for p in P: X[i,p]-=e[p]*l[p].mean()
    return X[:,wk if a else B.wk]
import judge,net
s=lambda y:y.mean(-1)/y.std(-1)*252**.5;I=np.array([i for i in range(32) if i%4 in(1,3)]);sg=np.sign(s(dem(WA,1)))[I];mix=lambda Ws:(Ws[I]*sg[:,None]).mean(0);ma,mb=mix(WA),mix(WB);ca,cb=Z['W'][j],judge.cand2(B);sa,sb=Z['st'][j],B.st;D3=B.wk;P=[B.wk&(B.db==i) for i in range(3)]
r=gk(ca,1)[0][wk].std()/gk(ma,1)[0][wk].std()
def form(c,m,q,h,N,st,b):
    w=c+q*r*m;o=np.zeros(len(w))
    for i in np.unique(b): k=b==i;o[k]=net.band(w[k],N[k],st[k],b[k],h*np.abs(w[k]*N[k]).mean()) if h else w[k]
    return o
def y(w,a): g,k=gk(w,a);return g-k
T={(q,h):float(s(y(form(ca,ma,q,h,n,sa,one),1)[wk])) for q in(0.,.25,.5,1.) for h in(0.,.25,.5,1.)};print('重さの換算',round(float(r),3),'2006-14 の費用後',{k:round(v,3) for k,v in T.items()});q,h=max(T,key=T.get);print('選んだ形(重さ,幅)',(q,h),'相関 前半',round(float(np.corrcoef(gk(ca,1)[0][wk],gk(ma,1)[0][wk])[0,1]),2),'後半',round(float(np.corrcoef(gk(cb,0)[0][D3],gk(mb,0)[0][D3])[0,1]),2))
mb1=mix(W(B.ms,B.x,B.N,B.b,'mk',1));ma1=mix(W(nm,x,n,one,'mk05',1));print('1時間遅れ 前半',round(float(s(y(form(ca,ma1,q,h,n,sa,one),1)[wk])),3))
base0=y(cb,0);b0=y(form(cb,mb,0,h,B.N,B.st,B.b),0);b1=y(form(cb,mb,q,h,B.N,B.st,B.b),0);b1d=y(form(cb,mb1,q,h,B.N,B.st,B.b),0);rng=np.random.default_rng(143)
def cmp(t,u,v,p):
    A,C=u[p],v[p];m=len(A)//5;X,Y=A[:m*5].reshape(m,5),C[:m*5].reshape(m,5);i=rng.integers(m,size=(2000,m));d=s(Y[i].reshape(2000,-1))-s(X[i].reshape(2000,-1));print(t,round(float(s(A)),3),'→',round(float(s(C)),3),'差',round(float(s(C)-s(A)),3),'0以下%',round((d<=0).mean()*100,1),'誤差',d.std().round(3))
for t,p in zip(('s1','s2','s3','全部'),P+[D3]): cmp(t+' 足す側の価値(同じ幅)',b0,b1,p);cmp(t+' 元の候補2から',base0,b1,p);cmp(t+' 1時間遅れ(同じ幅)',b0,b1d,p)
