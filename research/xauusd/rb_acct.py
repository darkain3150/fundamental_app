"""58巡目: 口座をティック1件ごとに動かす。決めごとは TICK_RESULTS.md"""
import os,sys,glob,numpy as np,pandas as pd
from numba import njit
from concurrent.futures import ThreadPoolExecutor
R=os.environ['XAU_WORK'].rstrip('/')+'/';K=15./1e5
FILES=sorted(f for f in glob.glob(R+'duka/npz/2*.npz') if '.tmp' not in f)
def load(f): z=np.load(f);return z['t'].astype(np.int64),z['a'].astype(np.float64),z['b'].astype(np.float64)
@njit(nogil=True)
def go(t,a,b,ms,w,st,nt,rt,cfg,S,Z,T,cT,mins,DE,d0,mon):
    """cfg[c]: 揺れ, 実際の気配か, 上乗せ, 休みなし, 型(0=+8%で戻す 1=月初に+10%以上なら戻す), 始める日。S[c]: 状態。Z[c]: 集計。T: 取引の記録。DE: 日の始まり(UTC 00:00 の最初の気配)の有効証拠金+戻した分の累計"""
    nc=len(cfg);j=np.searchsorted(ms,t[0]//300000*300000)
    for c in range(nc):
        s=S[c];sc,real,add,flr,mode,beg=cfg[c];jb=j-1;sk=False
        for i in range(len(t)):
            if t[i]//86400000<beg: sk=True;continue
            m=(a[i]+b[i])/2
            k5=t[i]//300000*300000
            if sk: jb=np.searchsorted(ms,k5)-1;sk=False        # 始める日が週の途中の時
            if jb<j or ms[jb]!=k5:
                jb=jb+1
                if ms[jb]!=k5: Z[c,15]+=1;return False
                if nt[jb]>0 and s[1]>0: q=s[1]*s[12]*K*nt[jb]*(rt[jb]+add)/36500;s[0]-=q;s[16]-=q;Z[c,14]+=q
                s[2]=(t[i] if t[i]-k5>5000 else k5)+300;s[3]=jb
            lot=s[1]
            # 有効証拠金: s[0]=残高, 含み = lot*(出口の値-平均の建値)
            ex=(b[i]-50 if lot>0 else a[i]+50) if real>0 else (m-200 if lot>0 else m+200)
            E=s[0]+(lot*(ex-s[4])*K if lot!=0 else 0.);s[12]=m
            d=t[i]//86400000
            if d!=s[5]:
                b0=s[24] if s[5]>=0 else E                                          # UTC 0時の有効証拠金=前の最後の気配での値(休み明けの窓を日次に入れる。226巡目)
                if 0<=d-d0<DE.shape[1] and DE[c,d-d0]!=DE[c,d-d0]: DE[c,d-d0]=E+s[22]
                if mode==1. and mon[d-d0]!=s[23]:                                  # 月の最初の気配(UTC)
                    if s[23]>0 and E>=110.: s[22]+=E-100.;s[0]-=E-100.;E=100.;b0=100.;s[14]=100.;Z[c,0]+=1
                    s[23]=mon[d-d0]
                s[5]=d;s[6]=b0;s[8]=0;s[7]=min(1.,max(flr,(E-93.)/7.))
                if E>106. and mode==0.: s[7]=min(s[7],.5)
            s[24]=E
            if s[9]>=0:
                if d==s[9]: continue
                s[9]=-1
            if E<Z[c,4]: Z[c,4]=E
            if E<s[15]: s[15]=E
            if E/s[6]-1<Z[c,3]: Z[c,3]=E/s[6]-1
            fl=lot*(ex-s[4])*K if lot!=0 else 0.
            if fl<Z[c,5]: Z[c,5]=fl
            if lot!=0 and s[16]+fl<Z[c,17]: Z[c,17]=s[16]+fl                   # 群(持ち高0から次の0まで)の確定した損益+含み損益の最悪(221巡目)
            if E>s[14]: s[14]=E
            if E/s[14]-1<Z[c,16]: Z[c,16]=E/s[14]-1
            bad=E<s[6]*.95 or E<90.
            if bad and s[11]>=0: Z[c,1]+=1;s[11]=-3;s[10]=t[i]                 # 失格: その場で記録し、次の日から新しい口座
            tgt=lot;act=False
            if s[11]==0 and lot!=0 and t[i]-s[13]>=6000:                       # 守り・到達の判定
                if E>=108. and mode==0.: s[11]=1;s[10]=t[i]+300
                elif E<=s[6]*.965: s[11]=2;s[10]=t[i]+300
                elif fl<=-2.1: s[11]=3;s[10]=t[i]+300
            if s[11]!=0 and t[i]>=s[10]: tgt=0.;act=True
            elif s[11]==0 and s[2]>0 and t[i]>=s[2]:
                g=w[int(s[3])];sg=np.sign(g)
                if s[17]!=9. and sg!=s[17]: s[17]=9.
                if s[8]>0 or s[17]!=9.: g=0.
                tgt=np.sign(g)*min(30.,np.floor(abs(g)*sc*s[7]/K*100+1e-9)/100)
                if st[int(s[3])]: tgt=np.sign(lot)*min(abs(lot),abs(tgt)) if tgt*lot>0 else 0.
                s[2]=0;act=tgt!=lot
            if not act: continue
            # 閉じる分と建てる分に分ける
            cl=0. if lot==0 else (abs(lot) if tgt*lot<=0 else max(0.,abs(lot)-abs(tgt)))
            if cl>0:
                pr=(b[i]-50 if lot>0 else a[i]+50) if real>0 else (m-200 if lot>0 else m+200)
                g=np.sign(lot)*cl*(pr-s[4])*K;s[0]+=g;s[16]+=g;Z[c,6]+=1;Z[c,8]+=cl
                if t[i]-s[13]<10000: Z[c,9]+=cl
                if t[i]-s[13]<6000: Z[c,10]+=1
                lot-=np.sign(lot)*cl
                if abs(lot)<1e-9:
                    lot=0.
                    if cT[c]<T.shape[1]: T[c,cT[c]]=np.array([s[18],t[i],s[19],s[16],s[20],s[11],s[21]])   # 始まり,終わり,向き,損益%,建てたロットの合計,理由,最大ロット
                    cT[c]+=1
            op=abs(tgt)-abs(lot)
            if op>1e-9 and s[11]==0:
                sg=np.sign(tgt);pr=(a[i]+50 if sg>0 else b[i]-50) if real>0 else (m+200 if sg>0 else m-200)
                if lot==0: s[18]=t[i];s[19]=sg;s[16]=0.;s[20]=0.;s[21]=0.;s[4]=pr
                else: s[4]=(s[4]*abs(lot)+pr*op)/abs(tgt)
                lot=tgt;s[13]=t[i];s[20]+=op;Z[c,6]+=1;Z[c,7]+=op
            s[21]=max(s[21],abs(lot));s[1]=lot
            if Z[c,11]>0 and t[i]-Z[c,11]>Z[c,12]: Z[c,12]=t[i]-Z[c,11];Z[c,13]=t[i]
            Z[c,11]=t[i]
            if s[11]!=0:
                r=s[11];s[11]=0
                if r==2: s[8]=1;s[17]=9.
                elif r==3: s[17]=s[19]
                else:
                    if r==1: Z[c,0]+=1
                    if s[15]<=93.: Z[c,2]+=1
                    k=int(Z[c,0]+Z[c,1])-1
                    if k<mins.shape[1]: mins[c,k]=np.array([t[i],s[0],r])
                    s[22]+=s[0]-100.;s[0]=100.;s[17]=9.;s[8]=0;s[15]=100.;s[14]=100.;s[9]=d;s[5]=-1
        # 週の終わり
    return True
def run(cfg,sig,keep=30000):
    z=np.load(sig);ms=z['ms'];n=(pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h')).normalize();dd=n.values.astype('datetime64[D]').astype(int)
    nt=np.where(np.r_[False,dd[1:]!=dd[:-1]],np.where(np.r_[0,n.dayofweek[:-1]]==2,3,1),0).astype(float);x=pd.read_csv(R+'ext/DFF.csv',index_col=0,parse_dates=True).iloc[:,0];rt=np.r_[0,x.reindex(n).values[:-1]].astype(float);assert np.isfinite(rt).all()
    cfg=np.array(cfg,float);nc=len(cfg);cfg=np.c_[cfg,np.zeros((nc,6-cfg.shape[1]))];D0=int(ms[0]//86400000);DE=np.full((nc,int(ms[-1]//86400000)-D0+2),np.nan);u=pd.to_datetime((D0+np.arange(DE.shape[1]))*86400000,unit='ms');mon=(u.year.values*12+u.month.values).astype(np.int64);S=np.zeros((nc,25));S[:,0]=100;S[:,5]=-1;S[:,9]=-1;S[:,14]=100;S[:,15]=100;S[:,17]=9;S[:,7]=1;Z=np.zeros((nc,20));Z[:,4]=100;T=np.zeros((nc,keep,7));cT=np.zeros(nc,np.int64);mins=np.zeros((nc,60,3))
    parts=[range(k,min(k+3,nc)) for k in range(0,nc,3)]
    with ThreadPoolExecutor(3) as L,ThreadPoolExecutor(4) as X:
        q=[];it=iter(FILES)
        for f in [next(it) for _ in range(3)]: q.append(L.submit(load,f))
        while q:
            t,a,b=q.pop(0).result();f=next(it,None)
            if f: q.append(L.submit(load,f))
            def one(p): s=slice(p[0],p[-1]+1);return go(t,a,b,ms,z['w'],z['st'],nt,rt,cfg[s],S[s],Z[s],T[s],cT[s],mins[s],DE[s],D0,mon)
            if not all(X.map(one,parts)): raise SystemExit('足の並びが合わない '+f)
    run.DE=DE;run.days=u;run.mon=mon   # 月次の集計用
    return Z,T,cT,mins,S
if __name__=='__main__':
    cfg=[(v,real,add,0.) for real,add in((0,0.),(0,2.),(1,0.),(1,2.)) for v in(14,16,18)]
    Z,T,cT,mins,S=run(cfg,R+'rb_sig.npz');np.savez(R+'rb_acct.npz',Z=Z,T=T[:,:cT.max()],cT=cT,mins=mins,cfg=np.array(cfg),S=S)
    for c,z in zip(cfg,Z): print('揺れ',c[0],'実際の気配' if c[1] else '指定の費用','上乗せ',c[2],'| 到達',int(z[0]),'年',round(z[0]/3.92,2),'失格',int(z[1]),'-7%に触れた',int(z[2]),'最悪日',round(z[3]*100,2),'最低',round(z[4]-100,2),'最大下落',round(z[16]*100,2),'含み損',round(z[5],2),'注文/月',round(z[6]/47),'10秒未満の割合%',round(z[9]/max(z[7]+z[8],1)*100,3),'6秒未満',int(z[10]),'最長の空き日',round(z[12]/864e5,1),pd.to_datetime(z[13],unit='ms').date(),'金利%',round(z[14],1))
    print('終了')
