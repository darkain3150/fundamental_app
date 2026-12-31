"""T020 価格帯ごとの売買量(ティック数)、値決め、起点を決めた平均コスト、1時間の中の動き方。確定した足・確定した前日だけ(XAU_TF=60)。"""
from feat4 import *
def prof(h,l,v,w,nb=None):
    """1日分の1分足から、最多の価格・7割の上下端・山の数。w=価格の刻み。"""
    lo=l.min();k=np.floor(((h+l)/2-lo)/w).astype(int);H=np.bincount(k,weights=v);p=int(H.argmax());a=b=p;s=H[p];T=.7*H.sum()
    while s<T:
        u=H[b+1] if b+1<len(H) else -1.;d=H[a-1] if a>0 else -1.
        if u>=d: b+=1;s+=u
        else: a-=1;s+=d
    f=lambda i:lo+(i+.5)*w
    g=H.copy();g[max(0,p-3):p+4]=0;q=int(g.argmax()) if g.max()>0 else p   # 最多から離れた2番目の山
    z=H[min(p,q):max(p,q)+1];thin=lo+(min(p,q)+int(z.argmin())+.5)*w if len(z)>2 else np.nan
    return f(p),lo+a*w,lo+(b+1)*w,f(q),g.max()/H[p],thin,(z.min()/H[p] if len(z)>2 else np.nan)
def feats6(A,F,X4,fake=0):
    """fake=k: 前日の量の分布の形だけをk営業日ずらした別の日のものに差し替える(比較用)。値段の高安は実際のまま。"""
    t=F['t'];n=len(t);o,h,l,c,v,a,da=[F[k] for k in('o','h','l','c','v','a','da')];day=pd.DatetimeIndex(F['day']);D=A.D;X={};d=A.d;dv=A.day;mv=d.v.values.astype(float);nb=F['nb']
    s=lambda x,i=1:np.asarray(pd.Series(x).reindex(D.index).shift(i).reindex(day).values,float)
    cut=np.r_[0,np.flatnonzero(dv[1:]!=dv[:-1])+1,len(dv)];R=[];at_=D.atr
    for i,j in zip(cut[:-1],cut[1:]):
        q=at_.get(pd.Timestamp(dv[i]),np.nan);R.append(prof(A.h[i:j],A.l[i:j],mv[i:j],.04*q) if q==q and j-i>60 else (np.nan,)*7)
    Z=pd.DataFrame(R,index=pd.DatetimeIndex(dv[cut[:-1]]),columns=['poc','val','vah','p2','r2','thin','tr']).reindex(D.index)
    if fake:
        r=D.h-D.l;k=D.index>='2022-12-01'
        for q in('poc','val','vah','p2','thin'): y=(Z[q]-D.l)/r;y.loc[k]=np.roll(y[k].values,fake);Z[q]=D.l+y*r
        for q in('r2','tr'): Z.loc[k,q]=np.roll(Z.loc[k,q].values,fake)
    for k in Z: X['v'+k]=s(Z[k])
    X['vpoc2'],X['vah2'],X['val2']=s(Z.poc,2),s(Z.vah,2),s(Z.val,2);X['vsh']=s((Z.poc-D.l)/(D.h-D.l));X['vw_']=s((Z.vah-Z.val)/D.atr);X['vmg']=s(Z.poc.diff()/D.atr)
    up_=(Z.poc>Z.poc.shift());dn_=(Z.poc<Z.poc.shift());run=lambda q:q.astype(int).groupby((~q).cumsum()).cumsum();X['pup'],X['pdn']=s(run(up_)),s(run(dn_))
    ov=(np.minimum(Z.vah,Z.vah.shift())-np.maximum(Z.val,Z.val.shift()))/(Z.vah-Z.val);X['ovl']=s(ov)
    # 5日をまとめた最多の価格
    P5=[np.nan]*len(cut[:-1])
    for q in range(4,len(cut)-1):
        i,j=cut[q-4],cut[q+1];w=at_.get(pd.Timestamp(dv[cut[q]]),np.nan)
        if w==w: P5[q]=prof(A.h[i:j],A.l[i:j],mv[i:j],.08*w)[:3]
    P5=pd.DataFrame([x if isinstance(x,tuple) else (np.nan,)*3 for x in P5],index=Z.index if len(P5)==len(Z) else pd.DatetimeIndex(dv[cut[:-1]]),columns=['p','l','h']);X['w5p'],X['w5l'],X['w5h']=s(P5.p),s(P5.l),s(P5.h)
    # まだ戻っていない最多の価格(過去15日。前日までの高安で判定)のうち、上と下で一番近いもの
    nu=np.full(len(D),np.nan);nd=nu.copy();H_,L_,po=D.h.values,D.l.values,Z.poc.values;op=[]
    for i in range(len(D)):
        op=[(j,p) for j,p in op if not(L_[i]<=p<=H_[i]) and i-j<15]
        if po[i]==po[i]: op.append((i,po[i]))
        u=[p for j,p in op if j<i and p>H_[i]];b=[p for j,p in op if j<i and p<L_[i]];nu[i]=min(u) if u else np.nan;nd[i]=max(b) if b else np.nan
    X['nku'],X['nkd']=s(pd.Series(nu,D.index)),s(pd.Series(nd,D.index))
    # 当日ここまでの最多の価格と、前日の7割の外にいた量
    k_=F['bar'];dp=np.full(n,np.nan);dvh=dp.copy();dvl=dp.copy();i1=F['i1'];i0d={x:i for x,i in zip(dv[cut[:-1]],cut[:-1])}
    for b in range(n):
        i=i0d[F['day'][b]];j=i1[b]+1
        if da[b]==da[b] and j-i>=120: r=prof(A.h[i:j],A.l[i:j],mv[i:j],.04*da[b]);dp[b],dvl[b],dvh[b]=r[0],r[1],r[2]
    X['dpc'],X['dvl'],X['dvh']=dp,dvl,dvh;mid=(A.h+A.l)/2;ab=pd.Series(mv*(mid>X['vvah'][k_]));be=pd.Series(mv*(mid<X['vval'][k_]));G1=lambda x:pd.Series(x).groupby(dv).cumsum().values[i1];tot=G1(mv);X['fab'],X['fbe']=G1(ab.values)/tot,G1(be.values)/tot
    X['oz']=np.where(F['do']>X['vvah'],1.,np.where(F['do']<X['vval'],-1.,0.));X['gap']=(F['do']-F['pc'])/da
    # 起点を決めた平均コスト: 週の高値から/週の安値から/直近の発表から/20日高値の足から
    tp=(h+l+c)/3;cp,cv=np.cumsum(tp*v),np.cumsum(v)
    def av(ix): ix=np.asarray(ix,float);z=ix==ix;j=np.where(z,ix,0).astype(int);p0,v0=np.r_[0,cp][j],np.r_[0,cv][j];return np.where(z,(cp-p0)/(cv-v0),np.nan)
    wk=(day-pd.to_timedelta(day.dayofweek,unit='D')).values;ii=np.arange(n,dtype=float);W=lambda x:pd.Series(x).groupby(wk).ffill().values
    X['ixh'],X['ixl']=W(np.where(h>=X4['wH'],ii,np.nan)),W(np.where(l<=X4['wL'],ii,np.nan));X['avh'],X['avl']=av(X['ixh']),av(X['ixl']);X['agh_'],X['agl_']=ii-X.pop('ixh'),ii-X.pop('ixl')
    ev_=F['evh'];ie=pd.Series(np.where(ev_<P(ev_),ii,np.nan)).ffill().values;X['ave']=av(ie)
    mx=rm(h,460,'max',200);mn=rm(l,460,'min',200);X['avt']=av(pd.Series(np.where(l<=mn,ii,np.nan)).ffill().values);X['avp']=av(pd.Series(np.where(h>=mx,ii,np.nan)).ffill().values)
    # 値決め: ロンドン10:30と15:00の直後の1分足の始値(確定後だけ)
    lo_=d.utc.dt.tz_localize('UTC').dt.tz_convert('Europe/London');lm=(lo_.dt.hour*60+lo_.dt.minute).values
    for nm,q in(('fa',630),('fp',900)):
        x=pd.Series(np.where(lm==q,A.o,np.nan)).groupby(dv).ffill().values[i1];X[nm]=x;y=pd.Series(np.where(lm==q,A.o,np.nan)).groupby(dv).max();y.index=pd.DatetimeIndex(y.index);X[nm+'1']=s(y);X[nm+'2']=s(y,2)
    # 上海の現物の時間帯(9:00-15:30)の平均の値段
    sh=d.utc.dt.tz_localize('UTC').dt.tz_convert('Asia/Shanghai');sm=(sh.dt.hour*60+sh.dt.minute).values;q=(sm>=540)&(sm<930);z=pd.Series(mid*mv*q).groupby(dv).cumsum().values/np.maximum(pd.Series(mv*q).groupby(dv).cumsum().values,1e-9);X['sha']=np.where((sm[i1]>=929)&(sm[i1]<1380),z[i1],np.nan)
    # 1時間の中の動き方
    g=pd.Series(k_);dc=np.r_[0,np.diff(A.c)];gb=lambda x:pd.Series(np.asarray(x,float)).groupby(k_);X['umf']=gb(dc>0).sum().values/np.maximum(gb(dc!=0).sum().values,1);pm=np.arange(len(k_))-F['i0'][k_]
    X['tmh']=gb(np.where(A.h>=h[k_],pm,np.nan)).min().values;X['tml']=gb(np.where(A.l<=l[k_],pm,np.nan)).min().values;X['mxm']=gb(np.abs(A.c-A.o)).max().values/a;X['pth']=gb(np.abs(dc)).sum().values/np.maximum(np.abs(c-o),.05*a)
    X['lv']=gb(mv*(pm>=45)).sum().values/v;x=A.c[np.minimum(F['i0']+44,i1)];X['lq']=(c-x)/a;X['fq']=(A.c[np.minimum(F['i0']+14,i1)]-o)/a;X['mdv']=gb(mid*mv).sum().values/v   # 最後の15分/最初の15分の動きと、足の中の平均の値段
    X['cvd']=rm(gb(np.sign(dc)*mv).sum().values,12,'sum')/rm(v,12,'sum')   # 1分足の向き×ティック数の偏り(12時間)
    X['cvd1']=gb(np.sign(dc)*mv).sum().values/v;X['cdd']=pd.Series(X['cvd1']*v).groupby(day.values).cumsum().values/pd.Series(v).groupby(day.values).cumsum().values
    return X
if __name__=='__main__':
    import warnings;warnings.filterwarnings('ignore')
    def g(e): A=Data(e);F=feats(A);return F,feats6(A,F,feats4(A,F))
    Fa,Xa=g('2025-12-31 23:59');bad={}
    for e in('2024-03-13 15:59','2025-06-19 11:59'):
        Fb,Xb=g(e);n=len(Fb['c'])
        for k in Xb:
            x,y=np.asarray(Xa[k],float)[:n],np.asarray(Xb[k],float);w=~(np.isclose(x,y,atol=1e-6,rtol=1e-9)|(np.isnan(x)&np.isnan(y)))
            if w.any(): bad[k,e]=(int(w.sum()),str(Fa['t'][np.flatnonzero(w)[0]]))
    print('状態量',len(Xa),'不一致',bad);k=pd.DatetimeIndex(Fa['t'])>='2023-02-01';q=Fa['a']
    for nm,x in Xa.items(): y=np.asarray(x,float)[k];print(nm,f'欠{np.isnan(y).mean()*100:.0f}%',np.nanpercentile(y,[10,50,90]).round(2),end=' | ')
