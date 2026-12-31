"""T035 logics14.py(公開された手法27本)を動かす。XAU_TF=15。 --count は損益を見ない。 --cut は先読み検査(2024-06-28で切ったデータと比べる)。"""
from life import *
from logics14 import L14,T14
import why,box,box12
NEW='nUB nLB tsl lbr fhh fhl rdt wmh wmh1 fi2 cl7'.split();DAY.extend(NEW)
def wild(x,n): return pd.Series(x).ewm(alpha=1/n,adjust=False,min_periods=n).mean().values
def va(A):
    """1日ごとの量の7割の範囲。feat6.prof と同じ作り(feat6 は60分足専用で読み込めない)。"""
    dv=A.day;mv=A.d.v.values.astype(float);cut=np.r_[0,np.flatnonzero(dv[1:]!=dv[:-1])+1,len(dv)];at=A.D.atr;R=[]
    for i,j in zip(cut[:-1],cut[1:]):
        w=.04*at.get(pd.Timestamp(dv[i]),np.nan)
        if not w==w or j-i<=60: R.append((np.nan,np.nan));continue
        lo=A.l[i:j].min();H=np.bincount(np.floor(((A.h[i:j]+A.l[i:j])/2-lo)/w).astype(int),weights=mv[i:j]);a=q=int(H.argmax());s=H[a];T=.7*H.sum()
        while s<T:
            u=H[q+1] if q+1<len(H) else -1.;d=H[a-1] if a>0 else -1.
            if u>=d: q+=1;s+=u
            else: a-=1;s+=d
        R.append((lo+a*w,lo+(q+1)*w))
    return pd.DataFrame(R,index=pd.DatetimeIndex(dv[cut[:-1]]),columns=['val','vah']).reindex(A.D.index)
def prep14(M):
    """日足の値は前日まで、時間足の値は終わった足だけ。"""
    G=M.G;b=M.b;D=b.A.D;F=b.F;n=M.n;day=pd.DatetimeIndex(F['day']);s=lambda x:np.asarray(pd.Series(np.asarray(x,float),D.index).shift().reindex(day).values,float)
    o,h,l,c,a=[np.asarray(G[k],float) for k in('o','h','l','c','a')];m=np.asarray(G['m']);G['nb']=np.asarray(F['nb'],float);VA=va(b.A);G['vvah'],G['vval']=s(VA.vah),s(VA.val);G['oz']=np.where(G['do']>G['vvah'],1.,np.where(G['do']<G['vval'],-1.,0.))
    q=pd.Series(np.abs(c/G['do']-1));sg=q.groupby(m).transform(lambda x:x.shift().rolling(14,min_periods=14).mean()).values
    G['nUB'],G['nLB']=np.maximum(G['do'],G['pc'])*(1+sg),np.minimum(G['do'],G['pc'])*(1-sg)
    dc=D.c.diff();u=lambda x,k:wild(x,k);z=dc.diff() if 0 else dc;v=z.values
    # LBR/RSI: 1日変化そのものの3期間RSI(変化の変化を上げ下げに分ける)
    w=dc.diff().values;up_,dn_=wild(np.r_[np.nan,np.nan,np.clip(w[2:],0,None)],3),wild(np.r_[np.nan,np.nan,np.clip(-w[2:],0,None)],3);G['lbr']=s(100*up_/(up_+dn_))
    L20=D.l.rolling(20).min().shift();ago=D.l.rolling(20).apply(lambda y:20-np.argmin(y),raw=True).shift();G['tsl']=s(np.where((D.c<=L20)&(ago>=3),L20,np.nan))
    HH,LL,HC,LC=D.h.rolling(4).max(),D.l.rolling(4).min(),D.c.rolling(4).max(),D.c.rolling(4).min();G['rdt']=s(np.maximum(HH-LC,HC-LL))
    vol=b.A.d.groupby(b.A.d.srv.dt.normalize()).v.sum().reindex(D.index).astype(float);G['fi2']=s((dc*vol).ewm(span=2,adjust=False).mean());G['xfi']=G['fi2'].copy()
    G['cl7']=s(D.c.rolling(7).min());G['xc7']=s((D.c>=D.c.rolling(7).max()).astype(float))
    W=D.c.groupby(D.index-pd.to_timedelta(D.index.dayofweek,unit='D')).last();mc=W.ewm(span=12,adjust=False,min_periods=12).mean()-W.ewm(span=26,adjust=False,min_periods=26).mean();hs=mc-mc.ewm(span=9,adjust=False,min_periods=9).mean();wk=day-pd.to_timedelta(day.dayofweek,unit='D')
    G['wmh'],G['wmh1']=[hs.shift(k).reindex(wk).values.astype(float) for k in(1,2)]
    ny=np.asarray(G['ny']);k=(ny>570)&(ny<=630);g=lambda x,f:pd.Series(np.where(k,x,np.nan)).groupby(day.values).transform(f).values;z=(ny>=630)&(ny<1020);G['fhh'],G['fhl']=np.where(z,g(h,'max'),np.nan),np.where(z,g(l,'min'),np.nan)
    pm,mm=np.r_[np.nan,np.diff(h)],np.r_[np.nan,-np.diff(l)];dp,dm=np.where((pm>mm)&(pm>0),pm,0.),np.where((mm>pm)&(mm>0),mm,0.);tr=wild(np.nan_to_num(G['tr']),14);p_,m_=wild(dp,14)/tr,wild(dm,14)/tr;G['adx']=wild(np.nan_to_num(100*np.abs(p_-m_)/np.maximum(p_+m_,1e-9)),14);G['adx1']=P(rm(G['adx'],8,'max'))
    lo,hi=rm(l,7,'min'),rm(h,7,'max');G['stK']=rm(100*(c-lo)/np.maximum(hi-lo,.01),4);G['stD']=rm(G['stK'],10)
    # H2: 20本高値の更新で数え直し、押し(前の足の高値以下)の後に前の足の高値を超えるたびに1つ数える。2回目が合図
    e=G['e20'];hx=P(rm(h,20,'max'));H=np.zeros(n);HL=np.full(n,np.nan);HX=HL.copy();on=False;cnt=0;pb=False;x=lw=np.nan
    for i in range(1,n):
        if h[i]>hx[i] and c[i]>e[i]: on=True;cnt=0;pb=False;x=h[i];lw=l[i]
        elif on:
            lw=min(lw,l[i])
            if h[i]>h[i-1] and pb:
                cnt+=1;pb=False
                if cnt==2: H[i]=1
            elif h[i]<=h[i-1]: pb=True
        HL[i],HX[i]=lw,x
    G['h2'],G['h2l'],G['h2x']=H,HL,HX
    def tf(z_):
        t=pd.DatetimeIndex(F['t']);b_=pd.Series(t.floor(z_));q=pd.DataFrame(dict(h=h,l=l,c=c,b=b_.values)).groupby('b').agg(h=('h','max'),l=('l','min'),c=('c','last'));end=(t+pd.Timedelta(f'{TF}min')).values
        j=np.searchsorted((q.index+pd.Timedelta(z_)).values,end,side='right')-1;return q,lambda x:np.where(j>=0,np.asarray(x,float)[np.maximum(j,0)],np.nan)
    q,f=tf('1h');C,Lw=q.c.values,q.l.values;sb=np.zeros(len(C));ss=sb.copy();ex=sb.copy()
    for i in range(4,len(C)):
        sb[i]=sb[i-1]+1 if C[i]<C[i-4] else 0;ss[i]=ss[i-1]+1 if C[i]>C[i-4] else 0
        if sb[i]>=8: r=int(i-(sb[i]-8));a8=min(Lw[r-2],Lw[r-1]);ex[i]=float(min(Lw[r],Lw[i])<a8 or (sb[i]>8 and ex[i-1]>0))
    G['tdb'],G['tds'],G['tdx']=f(sb),f(ss),f(ex)
    q,f=tf('3h');pc_=q.c.shift();t3=np.maximum(q.h,pc_)-np.minimum(q.l,pc_);at=pd.Series(wild(t3.fillna(q.h-q.l).values,14),q.index);d3=q.c.diff();G['vsd'],G['vsu'],G['vsA']=f((-d3>2*at.shift()).astype(float)),f((d3>2*at.shift()).astype(float)),f(at)
    return M
def runs(M,delay=0,names=None):
    L=Life(M);R=[]
    for x in L14: r,d=L.one(x,'B',delay);R.append((x,r[:,[0,1,2,3,4]],d))
    for x in T14: r,d,_=box12.play(M,M.G,x,delay);R.append((x,r,d))
    return R
def nsig(M,x): en=np.nan_to_num(M.f(x[4]))>0;return int((en&~(np.nan_to_num(P(en))>0)&M.ok).sum())
def free_miss(M,x,r):
    """合図のうち、持ち高がない時なのに約定しなかった数。"""
    e=np.nan_to_num(M.f(x[4]))>0;g=np.flatnonzero(e&~(np.nan_to_num(P(e))>0)&M.ok);g=g[g+1<M.n];i=M.i0[g+1];f=set(r[:,0].astype(int));return sum(1 for q,j in zip(g,i) if q not in f and not ((r[:,1]<j)&(r[:,2]>=j)).any())
if __name__=='__main__':
    from logics4 import L4;from logics5 import L5;from logics6 import L6;from logics7 import L7;from logics8 import L8;from logics9 import L9;from logics10 import L10;from logics11 import L11
    base=len(L2);L2.extend(L3+L4+L5+L6+L7+L8+L9+L10+L11+[x[:10] for x in L14]);skel()
    M=prep14(Free());R=runs(M)
    if '--count' in sys.argv:
        for x,r,_ in R:
            h=r[:,2]-r[:,1] if len(r) else np.zeros(1);e=np.nan_to_num(M.f(x[4]))>0;y=pd.DatetimeIndex(M.b.F['day'])[np.flatnonzero(e&~(np.nan_to_num(P(e))>0)&M.ok)].year.value_counts().sort_index().to_dict()
            print(x[0],x[2][:30],'合図',nsig(M,x),y,'約定',len(r),'1本で終わる%',round((h<=15).mean()*100),'保有中央h',round(np.median(h)/60,1),'持っていない時の未約定',free_miss(M,x,r))
        sys.exit()
    if '--cut' in sys.argv:
        i_=box.Box.__init__
        def cut(s,end=None): i_(s,'2024-06-28 23:59')
        box.Box.__init__=cut;Box.__init__=cut;N=prep14(Free());n=len(N.b.A.o);bad=k=0
        for (x,r,_),(_,q,_) in zip(R,runs(N)):
            u=r[r[:,2]<n-3000];v=q[q[:,2]<n-3000];k+=len(u);f=len(u)!=len(v) or not np.allclose(u,v,atol=1e-6);bad+=f
            if f: print('食い違い',x[2],len(u),len(v))
        print('先読み検査 取引',k,'食い違う仮説',bad);sys.exit()
    W=[];U={'B':0,'S':0};E1=runs(M,1)
    for (x,r,D),(_,_,d1) in zip(R,E1):
        y=pd.Series(D,M.ds).groupby(M.ds.year).sum();U[x[0]]=U[x[0]]+D;w=r[:,3]>0;h=r[:,2]-r[:,1];W.append((x[0],x[2],len(r),y[2023],y[2024],y[2025],D.sum(),d1.sum(),D.sum()+(.4/r[:,4]).sum(),w.mean()*100,r[w,3].mean()*10,r[~w,3].mean()*10,np.median(h)/60,(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]).mean()*100))
    T=pd.DataFrame(W,columns='売買 仮説 回数 y23 y24 y25 計 遅れ計 費用0 勝率 勝pips 負pips 保有h 日またぎ'.split());T.round(3).to_csv('box14_list.csv',index=False);pickle.dump((M.ds,{(x[0],x[2]):d for x,_,d in R}),open(S+'box14.pkl','wb'))
    pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);T['仮説']=T.仮説.str[-24:];print(T.sort_values('計').round(1).to_string(index=False));print(T.groupby('売買')[['回数','y23','y24','y25','計','遅れ計','費用0']].sum().round(1).to_string())
    O={f'公開された手法 {a}':why.norm_(pd.Series(U[a],M.ds)).loc['2023-07-01':] for a in 'BS'}
    for k,s in O.items(): print(k,why.brief(s),why.gate(s))
    why.write('box14',[why.report(k,s) for k,s in O.items()],' logics14.py(公開された手法)を均等に持った口座。')
