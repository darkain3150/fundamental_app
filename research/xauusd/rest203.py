"""203巡目の残りの確かめ。rep=報告項目 / acct=別に書いた口座での照合(rb_acct.py を使わない) / shuf=月の並べ替え / lit=出典との違い / old=2021-10〜2022-12"""
import os,sys,glob,numpy as np,pandas as pd,chk203 as c
W=c.W;P90={'2023':377.,'2024':447.,'2025':777.,'2026':890.}
def nights(ms):
    n=(pd.to_datetime(ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None)+pd.Timedelta('7h')).normalize();d=n.values.astype('datetime64[D]').astype(int);x=pd.concat([pd.read_csv(W+p,index_col=0,parse_dates=True).iloc[:,0] for p in('new/dff21.csv','ext/DFF.csv') if os.path.exists(W+p)]);x=x[~x.index.duplicated(keep='last')].sort_index()
    return np.where(np.r_[False,d[1:]!=d[:-1]],np.where(np.r_[0,n.dayofweek[:-1]]==2,3,1),0),np.nan_to_num(np.r_[0,x.reindex(n).values[:-1]].astype(float))
def rep():
    for fn in('neg','real','spec'):
        z=np.load(W+f'a203_{fn}_2.npz');k=int(np.flatnonzero((z['cfg'][:,0]==18)&(z['cfg'][:,4]==0))[0]);t=pd.DataFrame(z['T'][k,:z['cT'][k]],columns=['a','b','side','p','lot','why','mx']);Z=z['Z'][k];mins=z['mins'][k];S=z['S'][k];t['y']=t.p*1e5;t['pip']=t.y/t.lot/1500;t['h']=(t.b-t.a)/36e5
        done=sum(mins[i,1]-100 for i in range(int(Z[0]+Z[1])));op=S[16] if S[1]!=0 else 0;print(fn,'照合 一覧+未決済',round(t.p.sum()+op,4),'口座',round(done+S[0]-100,4));G,L=t[t.y>0],t[t.y<=0]
        def rl(v):
            b=m=0
            for x in v: b=b+1 if x else 0;m=max(m,b)
            return m
        d=t.groupby(pd.to_datetime(t.b,unit='ms').dt.normalize()).y.sum().reindex(pd.bdate_range('2023-01-31','2026-11-30')).fillna(0);o=pd.to_datetime(t.a,unit='ms').dt.date!=pd.to_datetime(t.b,unit='ms').dt.date
        print(' 取引',len(t),'月',round(len(t)/46,1),'勝率買売',[round((x.y>0).mean()*100,1) for x in(t[t.side>0],t[t.side<0])],'損益買売',[round(t.y[t.side==s].sum()/1e4) for s in(1,-1)],'pips平均',round(G.pip.mean(),1),round(L.pip.mean(),1),'最大',round(t.pip.max(),1),round(t.pip.min(),1),'円平均',round(G.y.mean()),round(L.y.mean()),'最大',round(t.y.max()),round(t.y.min()))
        print(' 保有h',t.h.mean().round(1),t.h.median().round(1),t.h.max().round(1),'MaxDD',round(Z[16]*100,2),'最低',round(Z[4]-100,2),'最悪日',round(Z[3]*100,2),'含み損',round(Z[5],2),'連勝敗',rl(t.y>0),rl(t.y<=0),'PF',round(G.y.sum()/-L.y.sum(),2),'シャープ',round(d.mean()/d.std()*252**.5,2),'日またぎ%',round(o.mean()*100,1),[round(t.y[q].sum()/1e4) for q in(o,~o)],'上位10の割合',round(t.y.nlargest(10).sum()/t.y.sum(),2),'10秒未満',Z[9],'6秒未満',Z[10],'空き日',round(Z[12]/864e5,1),'注文/月',round(Z[6]/46),'最大ロット',t.mx.max())
        print(' 到達日',[str(pd.to_datetime(mins[i,0],unit='ms').date()) for i in range(int(Z[0]+Z[1]))],'年ごと損益万',(t.groupby(pd.to_datetime(t.b,unit='ms').dt.year).y.sum()/1e4).round().to_dict(),flush=True)
def acct():
    """持ち高(足の始め+0.3秒で目標へ)を、別の書き方の口座で動かす。R47の費用、揺れ18、+8%で戻す"""
    from numba import njit
    z=np.load(W+'a203_2.npz');ms,w,st=z['ms'],z['w'],z['st'];nt,rt=nights(ms);z0,z1=np.load(W+'a203_0.npz')['w'],np.load(W+'a203_1.npz')['w'];q=np.abs(z1)>0;r=(w[q]*1.233-z0[q])/z1[q];print('組=(候補2+案2の半分)/k の比',r.min().round(4),r.max().round(4),'案2がない足の比',np.nanmin((w/np.where(z0==0,np.nan,z0))[~q]).round(5),np.nanmax((w/np.where(z0==0,np.nan,z0))[~q]).round(5))
    @njit
    def day(t,m,h,ms,w,st,nt,rt,X,out,no):
        # X: 0残高 1ロット 2平均建値 3直前中値 4基準 5日 6倍率 7当日停止 8封じた向き(9=なし) 9待ち理由 10実行時刻 11最後に建てた時刻 12足番号 13目標時刻 14休む日 15失格 16最低 17最悪日
        for i in range(len(t)):
            T=t[i];k5=T//300000*300000;D=T//86400000;j=int(X[12])
            if j<0: j=np.searchsorted(ms,k5)-1
            if ms[j]!=k5:
                j+=1
                if ms[j]!=k5: return -1
                if nt[j]>0 and X[1]>0: X[0]-=X[1]*X[3]*15e-5*nt[j]*rt[j]/36500
                X[12]=j;X[13]=(T if T-k5>5000 else k5)+300
            X[12]=j;L=X[1];side=1. if L>0 else -1.;px=m[i]-side*(h[i]+50);fl=L*(px-X[2])*15e-5 if L!=0 else 0.;E=X[0]+fl;X[3]=m[i]
            if D!=X[5]: X[5]=D;X[4]=E;X[7]=0;X[6]=min(1.,max(0.,(E-93)/7));X[6]=min(X[6],.5) if E>106 else X[6]
            if X[14]==D: continue
            X[16]=min(X[16],E);X[17]=min(X[17],E/X[4]-1)
            if (E<.95*X[4] or E<90) and X[9]>=0: X[15]+=1;X[9]=-3;X[10]=T
            if X[9]==0 and L!=0 and T-X[11]>=6000:
                why=1 if E>=108 else(2 if E<=X[4]*.965 else(3 if fl<=-2.1 else 0))
                if why: X[9]=why;X[10]=T+300
            tg=L
            if X[9]!=0:
                if T<X[10]: continue
                tg=0.
            elif X[13]>0 and T>=X[13]:
                X[13]=0;g=w[j];s=0. if g==0 else(1. if g>0 else -1.)
                if s!=X[8]: X[8]=9
                if X[7]==0 and X[8]==9: tg=s*min(30.,np.floor(abs(g)*18*X[6]/15e-5*100+1e-9)/100)
                else: tg=0.
                if st[j]: tg=0. if tg*L<=0 else side*min(abs(tg),abs(L))
            else: continue
            if tg==L and X[9]==0: continue
            keep=side*min(abs(tg),abs(L)) if tg*L>0 else 0.;ps=side if L!=0 else 0.
            if L!=0: X[0]+=(L-keep)*(px-X[2])*15e-5
            add=tg-keep
            if abs(add)>1e-9 and X[9]==0:
                s=1. if add>0 else -1.;p=m[i]+s*(h[i]+50);X[2]=(X[2]*abs(keep)+p*abs(add))/abs(tg);X[11]=T
            X[1]=tg if abs(tg)>1e-9 else 0.
            r=X[9];X[9]=0
            if r==2: X[7]=1;X[8]=9
            elif r==3: X[8]=ps
            elif r!=0: out[no]=np.array([T,X[0],r]);no+=1;X[0]=100;X[8]=9;X[7]=0;X[14]=D;X[5]=-1
        return no
    X=np.zeros(18);X[0]=100;X[5]=-1;X[8]=9;X[12]=-1;X[14]=-1;X[16]=100;out=np.zeros((60,3));no=0
    for f in sorted(f for f in glob.glob(W+'duka/npz/2*.npz') if '.tmp' not in f):
        z=np.load(f);t=z['t'].astype(np.int64);i=t>=pd.Timestamp('2023-01-31').value//10**6
        if not i.any(): continue
        a,b=z['a'].astype(float)[i],z['b'].astype(float)[i];no=day(t[i],(a+b)/2,np.maximum(a-b,P90[f.split('/')[-1][:4]])/2,ms,w,st,nt,rt,X,out,no);assert no>=0,f
    z=np.load(W+'a203_neg_2.npz');k=int(np.flatnonzero((z['cfg'][:,0]==18)&(z['cfg'][:,4]==0))[0]);m=z['mins'][k];n=int(z['Z'][k][:2].sum());print('終わった口座 照合側・元',no,n,'失格',X[15],z['Z'][k,1],'時刻が一致',int((m[:n,0]==out[:n,0]).sum()),'残高の差の最大',np.abs(m[:n,1]-out[:n,1]).max() if no==n else '-','最後の残高',X[0],z['S'][k,0],'最低',X[16]-100,z['Z'][k,4]-100,'最悪日',X[17],z['Z'][k,3],flush=True)
def line(k,P,o,N,fin,nm,lo,hi):
    """同じ大きさ(1/N)のまま持った時の日ごとの損益と年率。費用は値幅の片道0.86%"""
    w=P/N;v=np.r_[np.diff(o),0]*w-np.abs(np.diff(w,prepend=0))*.0086*N-np.where(w>0,w*fin,0);y=pd.Series(v,index=pd.to_datetime(k*300000,unit='ms').normalize()).groupby(level=0).sum();y=y[(y.index>=lo)&(y.index<hi)];y=y[y.index.dayofweek<5];f=lambda x:round(float(x.mean()/x.std()*252**.5),2);print(nm,'年率',f(y),'年ごと',y.groupby(y.index.year).apply(f).to_dict(),flush=True);return y
def base():
    h=pd.read_pickle(W+'mine/HIDDEN203.pkl');h['k']=h.ms//300000;return h.set_index('k')
def lit():
    h=base()
    for o in((),('band',),('gap',),('mid',),('doji',),('two',),('band','gap','mid','doji'),('band','gap','mid','doji','two')):
        k,P,T,_=c.run(o);i=k<h.index[-1];g=h.reindex(k[i]);line(k[i],P[i].astype(float),g.o.values,g.N.values,g.fin.values,f'{"+".join(o) or "元の形"} 取引{len(T)}','2023-01-31','2026-12-01')
def old():
    h=base();x=h[(h.ms>=pd.Timestamp('2021-07-01').value//10**6)&(h.ms<pd.Timestamp('2023-01-10').value//10**6)];k,P,T,_=c.run((),x[list('ohlc')],dict(zip(x.index.tolist(),x.st.tolist())));assert (k==x.index.values).all();w=P/np.where(x.N>0,x.N,np.inf);line(k,P.astype(float),x.o.values,np.where(x.N>0,x.N,np.nan_to_num(x.N)+1e9),x.fin.values,'案2だけ','2021-10-01','2023-01-01')
    # 組: 2023年以降で決めた尺度のまま
    a=[np.load(W+f'a203_{i}.npz') for i in range(3)];m=pd.Series(a[0]['w'],index=a[0]['ms']//300000);q=h.c2.reindex(m.index);ok=q.notna()&(m.abs()>0);s0=float((m[ok]/q[ok]).median());m=pd.Series(a[1]['w'],index=a[1]['ms']//300000);mk,mP,_,_=c.run();pn=pd.Series(mP,index=mk).reindex(m.index)/h.N.reindex(m.index);ok=(m!=0)&pn.notna()&(pn!=0);s1=float((m[ok]/pn[ok]).median());W2=(x.c2.values*s0+.5*w*s1)/1.233
    np.savez(W+'a203_old.npz',k=k,w0=x.c2.values*s0,w1=w*s1,w2=W2);import r59,r60
    from r61 import load
    F,ms,_,st=load('22');dff=pd.concat([pd.read_csv(r59.N_+'dff21.csv',index_col=0,parse_dates=True).iloc[:,0],pd.read_csv(r59.R+'ext/DFF.csv',index_col=0,parse_dates=True).iloc[:,0]]);dff=dff[~dff.index.duplicated()].sort_index()
    for nm,v in(('候補2',x.c2.values*s0),('案2',w*s1),('組',W2)):
        u=pd.Series(v,index=k).reindex(ms//300000);i=(ms>=pd.Timestamp('2021-10-01').value//10**6)&(ms<pd.Timestamp('2023-01-01').value//10**6);assert u[i].notna().all();z,y=r59.play(F,ms,u.fillna(0).values,st,dff,'2021-10-01','2023-01-01',0.,18.);print(nm,'指定の費用 到達',int(z[0]),'失格',int(z[1]),'最悪日',round(z[3],2),'最低',round(z[4],2),'損益%',round(float(y.sum()),2),'月ごと',y.groupby(y.index.to_period('M')).sum().round(1).tolist(),flush=True)
def shuf():
    """持ち高(揺れ18、大きさの調整前)の日ごとの損益%を月の塊で並べ替え、日ごとの大きさの決まり(余裕に比例・+6%から半分・1日-3.5%で打ち切り)を当て直す。日の中の順番は見ないので近似"""
    from numba import njit
    h=base();z=np.load(W+'a203_2.npz');k=z['ms']//300000;g=h.reindex(k);i=(k>=pd.Timestamp('2023-01-31').value//300000000000)&g.o.notna().values;k=k[i];g=g[i];w=z['w'][i]*18;o=g.o.values*1000;yr=pd.to_datetime(k*300000,unit='ms').year
    q=np.array([P90[str(y)]/2+50 for y in yr]);p=(np.r_[np.diff(o),0]*w-np.abs(np.diff(w,prepend=0))*q-np.where(w>0,w*g.fin.values*1000,0));y=pd.Series(p,index=pd.to_datetime(k*300000,unit='ms')).groupby(lambda x:x.normalize()).sum();M=[x.values for _,x in y.groupby(y.index.to_period('M')) if len(x)>5];n=max(map(len,M));A=np.full((len(M),n),np.nan)
    for j,x in enumerate(M): A[j,:len(x)]=x
    @njit
    def count(A,o):
        e=c=b=0.;lo=0.
        for j in o:
            for x in A[j]:
                if x!=x: continue
                f=min(1.,max(0.,(e+7)/7));f=min(f,.5) if e>6 else f
                e+=max(-3.5*(1+e/100),x*f);lo=min(lo,e)
                if e>=8: c+=1;e=0.
                elif e<=-10: b+=1;e=0.
        return c,b,lo
    r=np.random.default_rng(203);Y=(y.index[-1]-y.index[0]).days/365.25;L=len(M);print('元の並び',count(A,np.arange(L)),'年数',round(Y,2),'(ティックの口座は13回)')
    for nm,d in(('並べ替え',lambda:r.permutation(L)),('重複ありの引き直し',lambda:r.integers(0,L,L))):
        v=np.array([count(A,d()) for _ in range(5000)]);print(nm,'年の到達 平均',round(v[:,0].mean()/Y,2),'10・50・90%点',(np.percentile(v[:,0],[10,50,90])/Y).round(2),'年3回以上',round(float((v[:,0]/Y>=3).mean()),2),'失格の出た割合',(v[:,1]>0).mean(),'最低の5%点',np.percentile(v[:,2],5).round(2))
def dec():
    """2026-12: 候補2は r102new.py の作り方のまま、案2は照合用のコード"""
    src=open('r102new.py').read();i0=src.index("show(F,ms,z['22']");i1=src.index('\n',i0);G_={'__name__':'x'};exec(src[:i0]+src[i1:],G_);F,ms,w,st,d,j=(G_[x] for x in('F','ms','w','st','d','j'));cc=F[['mc','mh','ml']].values.astype(float)/1000;O=d['O']/1000;x=pd.DataFrame(dict(o=O,h=np.fmax(np.fmax(cc[:,1],O),cc[:,0]),l=np.fmin(np.fmin(cc[:,2],O),cc[:,0]),c=cc[:,0]),index=ms//300000);k,P,T,_=c.run((),x,dict(zip((ms//300000).tolist(),[bool(v) for v in st])))
    N=np.nan_to_num(d['N'])/1000;a=[np.load(W+f'a203_{i}.npz') for i in range(3)];n=len(a[1]['ms']);assert (a[1]['ms']==ms[:n]).all();u=np.where(N>0,P/np.where(N>0,N,1),0);m=(a[1]['w']!=0)&(u[:n]!=0);s1=float(np.median(a[1]['w'][m]/u[:n][m]));m=(a[0]['w']!=0);s0=float(np.median(a[0]['w'][m]/w[:n][m]));print('尺度',s0,'案2の一致',int(((a[1]['w']!=0)==(u[:n]!=0)).sum()),n);W2=(w*s0+.5*u*s1)/1.233
    for nm,v in(('候補2',w*s0),('案2',u*s1),('組',W2)): G_['show'](G_['G'],ms[j],v[j],st[j],'2026-12-02','2026-12-29 22:00',nm+' 2026-12')
if __name__=='__main__': globals()[sys.argv[1]]()
