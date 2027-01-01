"""142巡目: 125巡目の形を、2006〜2014年を足して測り直す。決めごとは TICK_RESULTS.md"""
import glob,os,numpy as np,pandas as pd,rb_path,cells,fast125 as F
from score import Box
R=F.g.R;NM=dict(xagusd='銀',eurusd='ユーロ',audusd='豪ドル',usdjpy='ドル円',gbpusd='ポンド',usdchf='フラン',usdcad='加ドル',nzdusd='NZドル')
def hour(c,d_):
    d=pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f'{R}{d_}/{c}_*.csv')) if os.path.getsize(p)>50]);d.columns=[x.lower() for x in d.columns];d=d.drop_duplicates('timestamp').sort_values('timestamp');d=d[(d.high>d.low)|(d.close!=d.close.shift())];return pd.Series(d.close.values,index=d.timestamp.values+3600000)
Z=np.load(rb_path.M+'past_05.npz');ms,Cc,dO,fin,di,ud,j=[Z[k] for k in('ms','C','dO','fin','di','ud','j')];n=np.nan_to_num(Z['N'][j]);x=Cc[j-1].astype(float);nm=ms[j];nd=len(ud);dt=pd.to_datetime(ud,unit='D');wk=((ud+3)%7<5)&(dt>='2006-02-01')&(dt<'2014-07-01');B=F.Box(rb_path.M+'lex3_tmp.npz')
def W(msn,x,N,b,d_):
    h=np.flatnonzero(msn%3600000==0);gx=pd.Series(x[h].astype(float),index=msn[h]);i24=F.asof(F.sz(gx,24),msn);on=msn%3600000==0;o=[];w=np.zeros(len(x))
    for c in NM:
        s=hour(c,d_);S=[F.asof(F.sz(s,k),msn) for k in(4,24,120)];S.append(S[1]-i24)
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
s=lambda y:y.mean(-1)/y.std(-1)*252**.5;rng=np.random.default_rng(142);a,b=dem(WA,1),dem(WB,0);za,zb=s(a),s(b)
print('日',a.shape[1],b.shape[1],'持っている割合の最小',(WA!=0).mean(1).min().round(2),(WB!=0).mean(1).min().round(2),'値の範囲',za.min().round(2),za.max().round(2),zb.min().round(2),zb.max().round(2));fa=rng.choice([-1.,1.],(2000,a.shape[1]));fb=rng.choice([-1.,1.],(2000,b.shape[1]));ua,ub=fa@a.T/a.shape[1]/a.std(1)*252**.5,fb@b.T/b.shape[1]/b.std(1)*252**.5
def rep(t,i): v=(za[i]*zb[i]).mean();U=(ua[:,i]*ub[:,i]).mean(1);print(t,'形',len(i),'残り方',v.round(3),'95%点',np.percentile(U,95).round(3),'位置%',round((U<v).mean()*100,1))
I=np.arange(32);rep('全部',I);[rep(t,I[I%4==q]) for q,t in enumerate(('4時間','24時間','120時間','金との差'))]
print(pd.DataFrame({f'{t}{p}':z[I%4==q].round(2) for q,t in enumerate(('4h','24h','120h','差')) for p,z in(('前',za),('後',zb))},index=list(NM.values())).to_string())
g,k=gk((WB*np.sign(za)[:,None]).mean(0),0);P=[B.wk&(B.db==i) for i in range(3)];print('Aの向きで持つ: 費用前',[round(float(s(g[p])),2) for p in P],'費用後',[round(float(s((g-k)[p])),2) for p in P])
