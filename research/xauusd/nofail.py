"""失格しないことだけの判定(R43)。使い方: nofail.py [組の番号] / 決めごとは TICK_RESULTS.md"""
import os,sys,numpy as np,pandas as pd,acct2
from concurrent.futures import ProcessPoolExecutor
D=os.environ['XAU_WORK']+'/duka/';DAY=86400000;END=pd.Timestamp('2026-12-01').value//10**6;ST=[x.value//10**6 for x in pd.date_range('2023-01-01','2026-11-01',freq='MS')]
G=[('r1c23','r1c24','r1c25','r1b','r1c26'),('r2conf','r2b','r2c'),('r3conf','r3','r3c'),('r4conf','r4','r4c'),('r56all',),('r7',),('r8',)]
def load(FS,k=None,u=None):
    o=[]
    for f in FS:
        z=pd.read_parquet(D+f+'.pq',filters=[('rep','==',-1)]+([('k','==',k),('u','==',u)] if k else []));o.append(z[['ti','to','q','mae','d','S','k','u']])
    Z=pd.concat(o);Z[['ti','to']]=Z[['ti','to']].astype(np.int64);return Z[(Z.ti<END)].sort_values('ti').reset_index(drop=True)
def px(Z):
    x=np.unique(np.concatenate([Z.ti.values,np.arange(ST[0],END+30*DAY,DAY)]));v=pd.Series(acct2.mids(x)).ffill().bfill().values;return dict(zip(x.tolist(),v.tolist()))
def acc(T,risk,P,start,stop=True,rec=False):
    """T: (ti,to,q,mae,d,S)のリスト(時刻順)。戻り: 失格か, 許容リスク超えか, 最悪日%, 初期資金からの最低%, 最高値からの最大下落%, 同時リスク%, 損益合計(円), 取引"""
    T=[t for t in T if t[0]>=start];
    if not T: return None
    ev=[(t[1],0,i) for i,t in enumerate(T)]+[(t[0],2,i) for i,t in enumerate(T)];e0=(start//DAY)*DAY;ev+=[(x,1,-1) for x in range(e0,max(t[1] for t in T)+DAY,DAY)];ev.sort()
    B=1e7;base=1e7;op={};wd=0.;mn=0.;dd=0.;pk=1e7;mr=0.;tot=0.;R=[];mon=None;ME=[]
    for x,c,i in ev:
        if c==1:
            e=B+sum((T[j][4]*(P[x]-P[T[j][0]])-400)*o[0] for j,o in op.items());m=pd.Timestamp(x,unit='ms').month
            if m!=mon:
                if rec: ME.append((x,e))
                if e>=1.1e7 and not op: B=e=1e7;pk=1e7
                mon=m
                if rec: ME.append((x,e))
            base=e
            for o in op.values(): o[1]=max(o[1],e)
        elif c==2:
            y=min(30,np.floor(1e7*risk/100/(T[i][5]/1000*15000)*100+1e-9)/100)*15
            if y>0: op[i]=[y,base];mr=max(mr,sum(T[j][5]*o[0] for j,o in op.items())/1e5)
        elif i in op:
            low=B+sum(T[j][3]*o[0] for j,o in op.items());y,b=op.pop(i);wd=min(wd,(low/b-1)*100);mn=min(mn,(low/1e7-1)*100);dd=min(dd,(low/pk-1)*100);g=T[i][2]*y;B+=g;tot+=g;pk=max(pk,B)
            if rec: R.append((T[i][0],T[i][1],T[i][2],g,T[i][4],y/15))
            if stop and (wd<-5 or mn<-10): return True,True,wd,mn,dd,mr,tot,R,ME
    if rec: ME.append((END,B))
    return wd<-5 or mn<-10,wd<-3.5 or mn<-7,wd,mn,dd,mr,tot,R,ME
def work(a):
    n,k,u,T,P,risks=a;ti=np.array([t[0] for t in T]);to=np.array([t[1] for t in T]);t=np.sort(np.concatenate([[ST[0]],ti,to,[END]]));gap=np.diff(t).max()/DAY;L=1/np.array([x[5] for x in T]);sh=L[to-ti<10000].sum()/L.sum()*100;o=[]
    for r in risks:
        a=[acc(T,r,P,s) for s in (ST if len(T)<8000 else ST[::6])];a=[x for x in a if x];f=a[0]
        o.append(dict(形=k+u,件数=len(T),リスク=r,失格した開始月=sum(x[0] for x in a),許容超え=sum(x[1] for x in a),開始数=len(a),最悪日=min(x[2] for x in a),最低=min(x[3] for x in a),最大下落=min(x[4] for x in a),同時=max(x[5] for x in a),間隔日=gap,秒未満=sh,損益万円=f[6]/1e4 if not f[0] else np.nan))
    return o
if __name__=='__main__':
    J=[]
    for n in map(int,sys.argv[1:] or range(1,7)):
        Z=load(G[n]);P=px(Z)
        for (k,u),z in Z.groupby(['k','u'],sort=False):
            if len(z)>=5: Q={x:P[x] for x in z.ti.tolist()};Q.update({x:v for x,v in P.items() if x%DAY==0});J.append((n,k,u,list(z[['ti','to','q','mae','d','S']].itertuples(index=False,name=None)),Q,(.1,.25,.5,1.)))
    with ProcessPoolExecutor(4) as p: R=pd.DataFrame([x for o in p.map(work,J) for x in o])
    R['通過']=(R.失格した開始月==0)&(R.許容超え==0)&(R.同時<=3)&(R.間隔日<=30)&(R.秒未満<=10);R.to_csv(D+f"nofail_{'_'.join(sys.argv[1:]) or 'all'}.csv",index=False)
    print('形',len(J),'行',len(R),'通過',R.通過.sum(),'通過した形',R[R.通過].形.nunique());print(R[R.通過].round(2).to_string())
