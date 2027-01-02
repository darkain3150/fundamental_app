"""205巡目: 固定ロットの単ポジ。決めごとは TICK_RESULTS.md。使い方: lot205.py look(損益を出さない) / lot205.py run"""
import os,sys,glob,numpy as np,pandas as pd,chk203 as c
from numba import njit
W=c.W;P90={'2023':377.,'2024':447.,'2025':777.,'2026':890.};B0=pd.Timestamp('2023-01-31').value//10**6;B1=pd.Timestamp('2026-12-01').value//10**6;LOT=(.7,.85,1.)
def trades():
    k,P,T,_=c.run();T=T[(T.ms>=B0)&(T.ms<B1)].reset_index(drop=True);z=np.load(W+'a203_0.npz');s=pd.Series(np.sign(z['w']),index=z['ms']).reindex(T.ms).values;q=pd.to_datetime(T.ms,unit='ms',utc=True).dt.tz_convert('America/New_York');m=q.dt.hour*60+q.dt.minute
    f=q.dt.normalize()+pd.Timedelta(minutes=1015);f=f.where(m<1015,(q.dt.normalize()+pd.DateOffset(days=1))+pd.Timedelta(minutes=1015));T['fx']=f.dt.tz_convert('UTC').dt.tz_localize(None).values.astype('datetime64[ms]').astype('int64');T['r1']=True;T['r2']=s==T.D;T['r3']=T.r2&(m>=210)&(m<720);return T
@njit
def go(t,a,b,ms,D,sl,tp,fx,use,lot,cut,X,out,no,eq=0.):
    # X: 0残高 1向き 2建値 3次の取引 4建てた時刻 5持っている取引 6日 7日の基準 8休む日 9最低 10最悪日 11失格 12到達 13見送り3% 14見送り日次 15 持っていて見送り
    KU=15e-5;K=X[16]*KU                                                   # 価格は0.001$単位、資金は1,000万円=100
    for i in range(len(t)):
        T=t[i];d=T//86400000;px=b[i]-50 if X[1]>0 else a[i]+50;E=X[0]+(X[1]*(px-X[2])*K if X[1]!=0 else 0.)
        if d!=X[6]: X[6]=d;X[7]=E
        X[9]=min(X[9],E);X[10]=min(X[10],E/X[7]-1);res=0
        if E<.95*X[7] or E<90: res=-1
        elif E>=108: res=1
        if X[1]!=0:
            j=int(X[5]);w=0
            if T-X[4]>=6000:
                if res!=0: w=4
                elif X[1]*(px-sl[j])<=0: w=1
                elif X[1]*(px-tp[j])>=0: w=3
                elif T>=fx[j]: w=2
            if w or res==-1:
                out[no]=np.array([j,X[4],T,X[1],X[1]*(px-X[2])/100,X[1]*(px-X[2])*K*1e5,w,X[16]]);no+=1;X[0]=E;X[1]=0
        if X[1]==0 and res!=0:
            X[11 if res<0 else 12]+=1;X[0]=100;X[8]=d;X[6]=-1;continue
        while int(X[3])<len(ms) and T>=ms[int(X[3])]+300:
            j=int(X[3]);X[3]+=1
            if not use[j] or T>ms[j]+300000 or d==X[8]: continue
            if X[1]!=0: X[15]+=1;continue
            f=min(1.,max(0.,(X[0]-93)/7)) if cut else 1.
            if cut and X[0]>106: f=min(f,.5)
            L=np.floor(lot*f*100+1e-9)/100
            if eq>0:
                p=a[i]+50 if D[j]>0 else b[i]-50;L=min(L,np.floor(eq/max((D[j]*(p-sl[j])+50)*KU,1e-9)*100+1e-9)/100)
            if L<.01 or D[j]*((a[i] if D[j]>0 else b[i])-sl[j])<=0 or D[j]*(tp[j]-(a[i] if D[j]>0 else b[i]))<=0: X[17]+=1;continue
            K=L*KU
            p=a[i]+50 if D[j]>0 else b[i]-50;risk=(D[j]*(p-sl[j])+(a[i]-b[i])*0+50)*K
            if risk>3: X[13]+=1;continue
            if X[0]-risk<X[7]*.965: X[14]+=1;continue
            X[1]=D[j];X[2]=p;X[4]=T;X[5]=j;X[16]=L
    return no
if __name__=='__main__':
    T=trades();y=pd.to_datetime(T.ms,unit='ms').dt.year;k,_,_,_=None,0,0,0
    bars=pd.read_pickle(c.BF);cl=bars.o.reindex(T.ms//300000).values;r=np.abs(cl-T.sl.values)
    if sys.argv[1]=='look':
        for v in(2023,2024,2025,2026): i=(y==v).values;print(v,'回数 ①②③',[int((T[q]&i).sum()) for q in('r1','r2','r3')],'損切り幅$ 中央・90%',np.percentile(r[i],[50,90]).round(1),'1ロットの損失万円 中央',round(float(np.median(r[i]))*1.5,1),'30万円を超える割合 0.7・0.85・1.0',[round(float((r[i]*1.5*L>30).mean()),2) for L in LOT])
        sys.exit()
    F=sorted(f for f in glob.glob(W+'duka/npz/2*.npz') if '.tmp' not in f);A={}
    S={(q,L):(np.zeros(18),np.zeros((3000,8)),[0]) for q in('r1','r2','r3') for L in LOT}
    for v in S.values(): v[0][0]=100;v[0][6]=-1;v[0][8]=-1;v[0][9]=100
    col=[T[x].values for x in('ms','D')]+[T.sl.values*1000,T.tp.values*1000,T.fx.values]
    for f in F:
        z=np.load(f);t=z['t'].astype(np.int64);i=(t>=B0)&(t<B1)
        if not i.any(): continue
        a,b=z['a'].astype(float)[i],z['b'].astype(float)[i];m=(a+b)/2;h=np.maximum(a-b,P90[f.split('/')[-1][:4]])/2
        for (q,L),v in S.items(): v[2][0]=go(t[i],m+h,m-h,*col,T[q].values,L,sys.argv[1]=='cut',v[0],v[1],v[2][0])
    yr=(B1-B0)/864e5/365.25
    for (q,L),(X,o,n) in S.items():
        d=pd.DataFrame(o[:n[0]],columns=['j','a','b','side','pip','y','why','lot']);G,Z=d[d.y>0],d[d.y<=0];dt=pd.to_datetime(d.b,unit='ms');M=(d.groupby(dt.dt.to_period('M')).y.sum()/1e5).reindex(pd.period_range('2023-02','2026-11',freq='M')).fillna(0);neg=(M<0).astype(int);run=int(neg.groupby((neg==0).cumsum()).sum().max())
        print(dict(r1='①全部',r2='②流れと同じ向き',r3='③②+NY3:30〜12:00')[q],L,'取引',len(d),'月',round(len(d)/46,1),'勝率',round((d.y>0).mean()*100,1),'pips',round(G.pip.mean(),1),round(Z.pip.mean(),1),'円',round(G.y.mean()),round(Z.y.mean()),'PF',round(G.y.sum()/-Z.y.sum(),2),'合計万',round(d.y.sum()/1e4),'年ごと万',(d.groupby(dt.dt.year).y.sum()/1e4).round().astype(int).to_dict(),'| 到達',int(X[12]),'年',round(X[12]/yr,2),'失格',int(X[11]),'最低',round(X[9]-100,2),'最悪日',round(X[10]*100,2),'月平均',round(M.mean(),2),'2%以上',int((M>=2).sum()),'マイナス月',int((M<0).sum()),'続き',run,'見送り 3%・日次・保有中',X[13:16].astype(int).tolist(),'平均ロット',round(d.lot.mean(),2),'小さすぎて見送り',int(X[17]),'空き日 最長',round(float(np.diff(np.r_[B0,d.b.values,B1]).max()/864e5),1),'最後の取引',str(dt.iloc[-1].date()),'最大円',round(d.y.max()),round(d.y.min()),'保有h中央',round(float(((d.b-d.a)/36e5).median()),1),'最短秒',round(float((d.b-d.a).min()/1000),1),flush=True)
