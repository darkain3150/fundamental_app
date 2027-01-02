"""206巡目: 本3冊の未検証の入り口3つ。決めごとは TICK_RESULTS.md。使い方: book206.py look / bar / acct"""
import os,sys;ARG=sys.argv[1:];sys.argv=sys.argv[:1];H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/mine',H+'/loop',H]
import numpy as np,pandas as pd,glob
W=os.environ['XAU_WORK'].rstrip('/')+'/';T=lambda s:int(np.datetime64(s,'ms').astype('int64'))
def bars(d,n):
    """UTC区切りの n 分足。k=最後の5分足の番号(その終わりで確定)。欠けた足は次の足で確定"""
    b=d.ms.values//(n*60000);s=np.flatnonzero(np.r_[True,b[1:]!=b[:-1]]);e=np.r_[s[1:],len(d)]-1;o,h,l,c=(d[x].values for x in'ohlc');full=(d.ms.values[e]//300000+1)%(n//5)==0
    return dict(s=s,e=e,k=np.where(full,e,e+1),o=o[s],h=np.maximum.reduceat(h,s),l=np.minimum.reduceat(l,s),c=c[e],b=b[s])
def sigs(d,D):
    """D=1 買い。-1 は値段の符号を変えて同じ式。戻り: {形: [(合図の足, 損切り, 利確)]}。次の足の始値で入る"""
    if D<0: d=d.assign(o=-d.o,h=-d.l,l=-d.h,c=-d.c)
    N=d.N.values;c=d.c.values;o=d.o.values;ms=d.ms.values;n=len(d);out={1:[],2:[],3:[]}
    H4=bars(d,240);DY=bars(d,1440);dayo=o[DY['s']][np.searchsorted(DY['s'],np.arange(n),'right')-1]
    for j in range(31,len(H4['s'])):
        i=H4['s'][j];k=j-1
        if ms[i]%14400000 or H4['k'][k]>=i or N[i]<=0: continue                       # 更新の最初の5分足がある時だけ
        q=int(np.searchsorted(DY['s'],i,'right'))-1
        dayup=(DY['c'][q-1]>DY['o'][q-1]) if DY['s'][q]==i else c[i-1]>dayo[i]
        if dayup and H4['c'][k]>H4['o'][k] and H4['c'][k]>H4['c'][j-31] and c[i]>o[i]: s=o[i]-.02*N[i];out[1].append((i,s,c[i]+5*(c[i]-s)))
    M=bars(d,15);O,Hh,L,C=(M[x] for x in'ohlc');bear=C<O
    for j in range(20,len(C)):
        k=M['k'][j]
        if k>=n or N[k]<=0 or not(C[j]>O[j] and C[j]-O[j]>=.5*(Hh[j]-L[j]) and bear[j-3:j].all()): continue
        lo=L[j-3:j+1].min();drop=Hh[j-16:j+1].max()-lo
        if drop<.5*N[k]: continue
        s=min(L[j],L[j-1])-.02*N[k];t=lo+.35*drop
        if t-c[k]>=c[k]-s: out[2].append((k,s,t))
    A=bars(d,60);a=0;mb=None;ai=0
    for j in range(20,len(C)):
        k=M['k'][j]
        if k>=n or N[k]<=0: continue
        while ai<len(A['k']) and A['k'][ai]<=k:                                        # 1時間足の確定ごとに、収まりの列を更新
            if mb is not None and A['h'][ai]<=A['h'][mb] and A['l'][ai]>=A['l'][mb]: a+=1
            else: mb=ai;a=0
            ai+=1
        if mb is None or a<2: continue
        if A['c'][mb]>=A['o'][mb] or A['o'][mb]-A['c'][mb]<.1*N[k]: continue            # 下げの大きな足の中で底を固める形(買い)
        x=np.minimum(A['o'][mb+1:mb+1+a],A['c'][mb+1:mb+1+a]);hi,lo=A['h'][mb],A['l'][mb]
        if x.max()-x.min()>.05*N[k] or C[j]<=O[j] or abs(L[j]-x.min())>.05*N[k] or not lo<L[j] or C[j]>(hi+lo)/2: continue
        s=lo-.02*N[k]
        if hi-c[k]>=c[k]-s: out[3].append((k,s,hi))
    return {q:[(i,D*s,D*t) for i,s,t in v] for q,v in out.items()}
def ny(ms): u=pd.DatetimeIndex(pd.to_datetime(ms,unit='ms',utc=True)).tz_convert('America/New_York');return u.hour.values*60+u.minute.values
def play(d,sg,nm,shift=0,cost=.0086):
    """1ポジ。戻り: 取引(向き,建てた足,閉じた足,建値,出口,損切り,利確,1回のN,理由)"""
    o,h,l,c,N=(d[x].values for x in('o','h','l','c','N'));st=d.st.values.astype(bool);ms=d.ms.values;R=[];busy=-1;n=len(d)
    for i,D,s,t in sg:
        if shift:
            j=int(np.searchsorted(ms,ms[i]+shift*604800000))
            if j>=n-2 or ms[j]!=ms[i]+shift*604800000 or N[j]<=0: continue
            r=N[j]/N[i];s,t=c[j]+(s-c[i])*r,c[j]+(t-c[i])*r;i=j
        e=i+1
        if e<=busy or e>=n-1 or st[e] or N[e]<=0 or 1000<=nm[e]<1085 or ms[e]-ms[i]>900000: continue
        x=o[e]
        if (x-s)*D<=0 or (t-x)*D<=0: continue
        for p in range(e,n):
            if p>e and (nm[p]==1015 or ms[p]-ms[p-1]>1800000): q,w=o[p],2;break
            if (l[p]<=s if D>0 else h[p]>=s): q,w=(s if (o[p]-s)*D>0 else o[p]),1;break
            if (h[p]>=t if D>0 else l[p]<=t): q,w=(t if (t-o[p])*D>0 else o[p]),3;break
        else: q,w=c[n-1],4;p=n-1
        busy=p if w!=2 else p-1;R.append((D,e,p,x,q,s,t,(q-x)*D/N[e]-2*cost,w))
    return pd.DataFrame(R,columns=['D','e','p','x','q','s','t','r','w'])
def data():
    import recent as r
    d=r.all_();return d[(d.ms>=T('2021-06-01'))&(d.ms<T('2026-01-01'))].reset_index(drop=True)
def allsig(d): B,S=sigs(d,1),sigs(d,-1);return {q:sorted([(i,1,s,t) for i,s,t in B[q]]+[(i,-1,s,t) for i,s,t in S[q]]) for q in B}
NM={1:'①足の更新で順張り',2:'②急落・急騰の後の強い足',3:'③実体のそろいとインサイド'}
if __name__=='__main__':
    d=data();nm=ny(d.ms.values);X=allsig(d);ok=lambda i,a,b:T(a)<=d.ms.values[i]<T(b)
    if ARG[0]=='look':
        for q,v in X.items():
            f=[x for x in v if ok(x[0],'2021-10-01','2026-01-01')];N=d.N.values;print(NM[q],'合図 買・売',[sum(x[1]==s for x in f) for s in(1,-1)],'年ごと',pd.Series(pd.to_datetime(d.ms.values[[x[0] for x in f]],unit='ms').year).value_counts().sort_index().to_dict(),'損切り幅N 中央',round(float(np.median([abs(d.c.values[x[0]]-x[2])/N[x[0]] for x in f])),3),'例',[(str(pd.to_datetime(d.ms.values[x[0]],unit='ms')),x[1],round(x[2],1),round(x[3],1)) for x in f[-2:]])
        m=T('2024-05-15');c=d[d.ms<m].reset_index(drop=True);Y=allsig(c);print('先読みの点検 食い違い',{q:len(set(x for x in Y[q] if x[0]<len(c)-15)^set(x for x in X[q] if x[0]<len(c)-15)) for q in X});sys.exit()
    if ARG[0]=='bar':
        import recent as r;m=r.patch();G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB'];P=[('2021-10-01','2024-01-01'),('2024-01-01','2026-01-01')]
        def day(t,g): y=np.zeros(g.nd);i=np.searchsorted(g.ud,d.ms.values[t.p.values]//86400000);i=np.minimum(i,g.nd-1);np.add.at(y,i,t.r.values);return y
        for q,v in X.items():
            def two(sh=0,c=.0086,only=None): return [play(d,[x for x in v if ok(x[0],*p) and only in(None,x[1])],nm,sh,c) for p in P]
            t=two();ys=[day(a,g) for a,g in zip(t,G)];w=[g.whole(y) for y,g in zip(ys,G)];ro=np.array([[g.whole(day(a,g)) for a,g in zip(two(k),G)] for k in range(1,25)]);z=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);o=[]
            for i in(0,1): gg=G[1-i];o.append(round(float(G[i].gain(ys[i],(gg.c[gg.wk].std(),ys[1-i][gg.wk].std()+1e-12))),3))
            f0=two(c=0.);print(NM[q],'回数',[len(a) for a in t],'1回N 費用後',[round(a.r.mean(),4) for a in t],'費用前',[round(a.r.mean(),4) for a in f0],'勝率',[round((a.r>0).mean(),2) for a in t],'年率',np.round(w,2).tolist(),'÷誤差',round(float(z.mean()/z.std()*len(z)**.5),2),'位置',[int((ro[:,i]<w[i]).mean()*100) for i in(0,1)],'候補2への差',o,'買い・売りの1回N',[[round(a.r[a.D==s].mean(),4) for a in t] for s in(1,-1)],'保有h中央',[round(float(((a.p-a.e)/12).median()),1) for a in t],flush=True)
        sys.exit()
    # 口座: ティック。1回の損失7万円、上限1.0ロット
    import lot205 as L5;from numba import njit
    F=sorted(f for f in glob.glob(W+'duka/npz/2*.npz') if '.tmp' not in f and f.split('/')[-1][:4]<'2026');B0,B1=T('2023-01-31'),T('2026-01-01')
    for q,v in X.items():
        g=[x for x in v if ok(x[0],'2023-01-31','2025-12-31')];e=np.array([x[0]+1 for x in g]);ms=d.ms.values[e];g=[x for x,k in zip(g,e)];st=d.st.values[e].astype(bool);m=nm[e];use=~st&~((m>=1000)&(m<1085))&(ms-d.ms.values[e-1]<=900000);D=np.array([x[1] for x in g]);sl=np.array([x[2] for x in g])*1000;tp=np.array([x[3] for x in g])*1000
        t=pd.to_datetime(pd.Series(ms),unit='ms',utc=True).dt.tz_convert('America/New_York');f=t.dt.normalize()+pd.Timedelta(minutes=1015);f=f.where(m<1015,t.dt.normalize()+pd.DateOffset(days=1)+pd.Timedelta(minutes=1015));fx=f.dt.tz_convert('UTC').dt.tz_localize(None).values.astype('datetime64[ms]').astype('int64')
        S=(np.zeros(18),np.zeros((6000,8)),[0]);S[0][0]=100;S[0][6]=S[0][8]=-1;S[0][9]=100
        for f in F:
            z=np.load(f);t=z['t'].astype(np.int64);i=(t>=B0)&(t<B1)
            if not i.any(): continue
            a,b=z['a'].astype(float)[i],z['b'].astype(float)[i];M=(a+b)/2;h=np.maximum(a-b,L5.P90[f.split('/')[-1][:4]])/2;S[2][0]=L5.go(t[i],M+h,M-h,ms,D,sl,tp,fx,use,1.,False,S[0],S[1],S[2][0],.7)
        R=pd.DataFrame(S[1][:S[2][0]],columns=['j','a','b','side','pip','y','why','lot']);G_,Z=R[R.y>0],R[R.y<=0];dt=pd.to_datetime(R.b,unit='ms');MN=(R.groupby(dt.dt.to_period('M')).y.sum()/1e5).reindex(pd.period_range('2023-02','2025-12',freq='M')).fillna(0);yr=(B1-B0)/864e5/365.25
        print(NM[q],'口座 取引',len(R),'月',round(len(R)/35,1),'勝率',round((R.y>0).mean()*100,1),'pips',round(G_.pip.mean(),1),round(Z.pip.mean(),1),'円',round(G_.y.mean()),round(Z.y.mean()),'PF',round(G_.y.sum()/-Z.y.sum(),2),'年ごと万',(R.groupby(dt.dt.year).y.sum()/1e4).round().astype(int).to_dict(),'ロット平均・中央',round(R.lot.mean(),2),R.lot.median(),'到達',int(S[0][12]),'年',round(S[0][12]/yr,2),'失格',int(S[0][11]),'最低',round(S[0][9]-100,2),'最悪日',round(S[0][10]*100,2),'月平均',round(MN.mean(),2),'空き日',round(float(np.diff(np.r_[B0,R.b.values,B1]).max()/864e5),1),flush=True)
