"""172巡目: 損をしてでも売買せざるを得ない人がいる時刻。決めごとは ../xauusd/TICK_RESULTS.md。使い方: force172.py A|B"""
import sys,os,numpy as np,pandas as pd,fx
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/../xauusd/loop');import engine
S=sys.argv[1];B=fx.Box(S);g=engine.Side(engine.W+S+'.npz');NY='America/New_York';NM=['金']+fx.CUR
class M:
    """1つの対象。x: 中値の対数、u: 1日の揺れ、c: 片道の費用(対数)、sg: 通貨を買う向き"""
def gold():
    m=M();m.ms=g.ms;m.b=g.b;m.x=np.log(g.O.astype(float));m.u=np.where(g.N>0,g.N/g.O,np.nan);m.c=.0086*np.nan_to_num(m.u);m.ok=g.live;m.f=np.nan_to_num(g.fin/g.O);m.di=g.di;m.nd=g.nd;m.wk=g.wk;m.P=g.P;m.b=g.b;m.X=np.log(g.x.astype(float));return m
def cur(j):
    m=M();m.ms=B.ms;m.b=B.b;m.x=B.O[:,j];m.u=B.vol[:,j];m.c=B.cost[:,j];m.ok=B.live[:,j]&~B.st;m.f=-np.minimum(B.fin[:,j],0);m.fs=np.maximum(B.fin[:,j],0);m.di=B.di;m.nd=B.nd;m.wk=B.wk;m.P=B.P;m.X=B.X[:,j];return m
T=[gold()]+[cur(j) for j in range(7)]
def run(m,a,z,s):
    """a,z: 建てる・閉じる節目、s: 向きと大きさ。戻り: 年率シャープ(期間ごと・全部)、回数、1回の平均(揺れの%、費用前・費用後)"""
    a,z,s=map(np.asarray,(a,z,s));k=(z>a)&(z<len(m.ms))&(s!=0) if len(a) else np.zeros(0,bool);a,z,s=a[k].astype(int),z[k].astype(int),s[k].astype(float);k=(m.b[a]==m.b[z])&m.ok[a]&np.isfinite(m.u[a])&(m.u[a]>0)&(m.ms[z]-m.ms[a]<4*86400000);a,z,s=a[k],z[k],s[k]
    if len(a)<20: return dict(n=len(a))
    F=np.cumsum(np.r_[0,m.f]);Fs=np.cumsum(np.r_[0,getattr(m,'fs',np.zeros(len(m.ms)))]);gr=s*(m.x[z]-m.x[a])/m.u[a];co=(np.abs(s)*(m.c[a]+m.c[z])+np.where(s>0,s*(F[z]-F[a]),-s*(Fs[z]-Fs[a])))/m.u[a];y=np.zeros((2,m.nd));np.add.at(y[0],m.di[a],gr);np.add.at(y[1],m.di[a],gr-co);f=lambda y:[round(float(y[p].mean()/(y[p].std()+1e-12)*252**.5),2) for p in m.P+[m.wk]]
    return dict(n=len(a),前=f(y[0]),後=f(y[1]),一回前=round(gr.mean()*100,2),一回後=round((gr-co).mean()*100,2),誤差=round(gr.std()/len(gr)**.5*100,2))
def clock(m,tz):
    L=pd.to_datetime(m.ms,unit='ms',utc=True).tz_convert(tz);return (L.hour*60+L.minute).values,L.tz_localize(None).normalize()
def at(m,tz,hm): h,d=clock(m,tz);i=np.flatnonzero(h==hm);return pd.Series(i,index=d[i])
def pair(A,Z,da=0):
    """同じ日付の節目を組にする。da: 建てる日が何暦日前か"""
    d=pd.DataFrame(dict(a=A.set_axis(A.index+pd.Timedelta(days=da)) if da else A,z=Z)).dropna().astype(int);return d
def merge(L): return [np.concatenate([np.asarray(x[i]) for x in L]) for i in range(3)]
def p(*a): print(*a,flush=True)
J='Asia/Tokyo';Lo='Europe/London'
# 1 仲値
m=T[2];bd=pd.DatetimeIndex(sorted(set(at(m,J,600).index)));bd=bd[bd.dayofweek<5];allc=pd.date_range(bd[0],bd[-1]);key=set()
for d in allc:
    if d.day%5==0 and d.day<=30 or d.is_month_end: key.add(bd[bd.searchsorted(d,'right')-1])
def f1(sel):
    Z=at(m,J,600);o,r=[],[]
    for h,da in((1260,1),(180,0),(480,0)): d=pair(at(m,J,h),Z,da);d=d[[x in sel for x in d.index]];o.append((d.a,d.z,-np.ones(len(d))))      # 列は円の対ドルなので、ドル円の買い=-1
    for h in(720,900,1080): d=pair(Z,at(m,J,h));d=d[[x in sel for x in d.index]];r.append((d.a,d.z,np.ones(len(d))))
    return run(m,*merge(o)),run(m,*merge(r)),[run(m,*x) for x in o+r]
p('1 仲値 5・10日',*f1(key));p('1 仲値 ほかの日',*f1(set(bd)-key)[:2])
# 2 月末の為替予約
nq=pd.read_csv(fx.W+'fxd/NASDAQCOM.csv',index_col=0,parse_dates=True,na_values='.').iloc[:,0].dropna();r=np.log(nq)
def f2(m,last):
    D=at(m,Lo,960);D=D[D.index.dayofweek<5];ix=D.index;g_=pd.Series(ix,index=ix).groupby(ix.to_period('M'));days=[L.iloc[-1] for _,L in g_ if len(L)>15] if last else [d for _,L in g_ if len(L)>15 for d in L.iloc[5:-3]];v={}
    for d in days:
        q=r[:d-pd.offsets.BDay(2)];s0=r[:d-pd.offsets.MonthBegin(1)] if d.day>1 else r[:d-pd.offsets.BDay(21)];
        if len(q)>80 and len(s0): n=max((q.index>s0.index[-1]).sum(),1);v[d]=float(np.clip((q.iloc[-1]-s0.iloc[-1])/(q.diff().tail(60).std()*n**.5),-1,1))
    v=pd.Series(v);prev=dict(zip(ix[1:],ix[:-1]));o,w=[],[]
    k=[d for d in v.index if d in prev];o.append((D[[prev[d] for d in k]].values,D[k].values,v[k].values))
    for h in(480,780): d=pair(at(m,Lo,h),D);d=d[d.index.isin(v.index)];o.append((d.a,d.z,v[d.index]))
    for n in(4,8,12): i=D[v.index].values;w.append((i,i+n,-v.values))
    return run(m,*merge(o)),run(m,*merge(w))
for j in(0,2,1,4,3,5,6,7): p('2 月末',NM[j],*f2(T[j],True),' 相手(月の途中)',*f2(T[j],False))
# 3 水曜の3日分
m=T[0]
def f3(wd):
    Z=at(m,NY,990);o,w=[],[]
    for h in(840,900,960): d=pair(at(m,NY,h),Z);d=d[d.index.dayofweek.isin(wd)];o.append((d.a,d.z,-np.ones(len(d))))
    i=at(m,NY,1110);i=i[i.index.dayofweek.isin(wd)].values
    for n in(4,8,16): w.append((i,i+n,np.ones(len(i))))
    return run(m,*merge(o)),run(m,*merge(w))
p('3 水曜',*f3([2]));[p('3 相手',n,*f3([k])) for n,k in(('月',0),('火',1),('木',3))]
# 4 強制の決済
def f4(m,crowd):
    n=len(m.ms);x=pd.Series(m.X);m4=(x-x.shift(8)).values;u=(x.diff(8).rolling(920,min_periods=400).std()).shift(8).values;t=(x.shift(8)-x.shift(928)).values;ok=np.r_[np.zeros(928,bool),m.b[928:]==m.b[:-928]];d1=(x-x.shift(1)).values;o={1:[],-1:[]}
    for K in(3,4,5):
        last=-99;i=0;ev=np.flatnonzero(ok&(np.abs(m4)>K*u)&(np.sign(t)==(-crowd)*np.sign(m4)))
        for e in ev:
            if e-last<46: continue
            s=-np.sign(m4[e]);z=e
            while z<min(e+16,n-1) and d1[z]*s<=0: z+=1
            if d1[z]*s>0: o[int(s)]+=[(z,z+h,s) for h in(8,24,46)];last=e
    return {k:run(m,*np.array(v).T) if v else dict(n=0) for k,v in o.items()}
for j in(0,2,1,4,3,5,6,7): a,c=f4(T[j],1),f4(T[j],-1);p('4 投げの後',NM[j],'買い',a[1],'売り',a[-1],' 相手 買い',c[1],'売り',c[-1])
