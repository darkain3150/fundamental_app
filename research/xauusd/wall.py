"""T032 発注時にTPとSLを決め、上位足の壁までの余地で見送る。XAU_TF=15(1〜3巡目)/60(4〜9巡目)。成行の仮説だけ。
壁(確定した足だけ): 4時間足の山谷(左右2本で確定、直近30個、重み1)、日足の山谷(直近12個、重み2)、前日の高安(1)、前週の高安(2)、50$刻み(1)。
 ±0.25a の中の重みの合計が2以上の水準を壁とする(重なりの多い所)。山も谷も、上にあれば抵抗・下にあれば支持として扱う。数値は結果を見る前に固定。
形(SLは仮説の位置):
 0 見ない: TP=SL幅×RR   通 0のうちTPまでに壁がない合図   当 0のうちTPまでに壁がある合図(見送られる側)
 前 TPを壁の0.1a手前に置き、費用を引いた比が RR 以上の合図だけ
 構 SLも下(上)の壁の0.25a外に置き、TPは壁の手前、比が RR 以上の合図だけ
同じ1分に両方触れたら損切り。値洗いは日ごと。placebo=壁を全部同じ幅だけずらした偽の壁。"""
from life import *
@njit(cache=True)
def near(c,a,ev_b,ev_p,ev_t,ph,pl,wh,wl,sh):
    n=len(c);U=np.full(n,np.nan);L=np.full(n,np.nan);H=np.full(30,np.nan);D=np.full(12,np.nan);hi=di=e=0;B=np.empty(50);W=np.empty(50)
    for i in range(n):
        while e<len(ev_b) and ev_b[e]<=i:
            if ev_t[e]==1: H[hi%30]=ev_p[e];hi+=1
            else: D[di%12]=ev_p[e];di+=1
            e+=1
        if not a[i]>0: continue
        m=0
        for x in H:
            if x==x: B[m]=x;W[m]=1;m+=1
        for x in D:
            if x==x: B[m]=x;W[m]=2;m+=1
        r=np.floor((c[i]-sh*a[i])/50)*50
        for x,w in((ph[i],1),(pl[i],1),(wh[i],2),(wl[i],2),(r,1),(r+50,1)):
            if x==x: B[m]=x;W[m]=w;m+=1
        for j in range(m):
            q=0.
            for k in range(m):
                if abs(B[k]-B[j])<=.25*a[i]: q+=W[k]
            if q<2: continue
            z=B[j]+sh*a[i]
            if z>=c[i] and not (U[i]<=z): U[i]=z
            if z<=c[i] and not (L[i]>=z): L[i]=z
    return U,L
@njit(cache=True)
def brk(o,h,l,c,no,i0,sig,sl,tp,sd,dm,nd):
    """返り値=取引(足,入,出,費用前の値幅$,損切り幅)、日ごとのR(費用0.4$込み、SL幅+0.4$を1とする)"""
    T=[];D=np.zeros(nd);last=-1;n=len(o)
    for q in range(len(sig)):
        b=sig[q]
        if b+1>=len(i0): break
        k0=i0[b+1]
        if k0<=last or k0>=n or no[k0]: continue
        p=o[k0];s=sl[b];t=tp[b];d=sd*(p-s)
        if not d>0 or not sd*(t-p)>0: continue
        R=d+.4;mk=p+sd*.4;k=k0
        while True:
            lo=l[k] if sd>0 else -h[k];hi=h[k] if sd>0 else -l[k];x=np.nan
            if lo<=sd*s: x=sd*min(sd*o[k],sd*s) if k>k0 else s
            elif hi>=sd*t: x=t
            elif k+1>=n: x=c[k]
            if x==x: break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=sd*(c[k]-mk)/R
                mk=c[k]
            k+=1
        if dm[k]>=0: D[dm[k]]+=sd*(x-mk)/R
        last=k;T.append((b,k0,k,sd*(x-p),d))
    return T,D
def piv(M):
    A=M.b.A;srv=A.d.srv;t=pd.DatetimeIndex(M.b.F['t'] if 't' in M.b.F else srv.values[M.b.F['i0'].astype(int)]).floor(f'{TF}min');end=(t+pd.Timedelta(f'{TF}min')).values;E=[]
    q=A.d.groupby(srv.dt.floor('4h')).agg(h=('h','max'),l=('l','min'));q['e']=q.index+pd.Timedelta('4h');g=A.d.groupby(srv.dt.normalize()).agg(h=('h','max'),l=('l','min'));g['e']=g.index+pd.Timedelta('1D')
    for z,ty in((q,1),(g,2)):
        H,L_,e=z.h.values,z.l.values,z.e.values
        for i in range(2,len(z)-2):
            if H[i]==H[i-2:i+3].max(): E.append((e[i+2],H[i],ty))
            if L_[i]==L_[i-2:i+3].min(): E.append((e[i+2],L_[i],ty))
    E.sort(key=lambda x:x[0]);b=np.searchsorted(end,np.array([x[0] for x in E]))   # この足の終わりの時点で確定済み
    return b.astype(np.int64),np.array([x[1] for x in E],float),np.array([x[2] for x in E],np.int64)
if __name__=='__main__':
    import why
    t0=time.time();M,H=load();G=M.G;ev3=piv(M);lv=[np.asarray(G[k],float) for k in('ph','pl','pwh','pwl')];c,a=np.asarray(G['c'],float),np.asarray(G['a'],float);RRS=(1.,1.5,2.,3.)
    SH=(0,) if '--one' in sys.argv else (0,-2.1,-1.4,-.8,.8,1.4,2.1);WL={s:near(c,a,*ev3,*lv,float(s)) for s in SH}
    U,L=WL[0];print('上の壁までの距離(a) 中央',np.nanmedian((U-c)/a).round(2),'下',np.nanmedian((c-L)/a).round(2),'欠損',np.isnan(U).mean().round(3),np.isnan(L).mean().round(3))
    X=[]
    for i,x in H:
        if x[5]: continue
        en=np.nan_to_num(M.f(x[4]))>0;X.append((1 if x[0]=='B' else -1,x[2],np.flatnonzero(en&~(np.nan_to_num(P(en))>0)&M.ok),M.f(x[6])))
    def go(sf,form,RR,sh=0):
        U,L=WL[sh];T=[];D=0;y=[]
        for sd,nm,sg,st in X:
            if sd!=sf: continue
            w,v=(U,L) if sd>0 else (L,U);s=v-sd*.25*a if form=='構' else st;d=sd*(c-s);base=c+sd*RR*d
            if form in '0通当':
                tp=base;blk=~(sd*(w-tp)>.1*a);ok=np.ones(len(c),bool) if form=='0' else (~blk if form=='通' else blk)
            else: tp=w-sd*.1*a;ok=(sd*(tp-c)-.4)/(d+.4)>=RR
            r,q=brk(*M.raw[:4],M.no,M.i0,sg[(ok&(d>0))[sg]],s,tp,sd,M.dm,len(M.ds));D=D+q
            if len(r): z=np.array(r);T.append(z);y.append(((z[:,3]-.4)/(z[:,4]+.4)).sum())
        z=np.concatenate(T) if T else np.zeros((0,5));R=(z[:,3]-.4)/(z[:,4]+.4);g=z[:,3]/(z[:,4]);yr=M.b.A.d.srv.dt.year.values[z[:,1].astype(int)]
        return dict(売買='買' if sf>0 else '売',形=form,RR=RR,ずらし=sh,回数=len(z),勝率=(z[:,3]>0).mean()*100,勝pips=(z[z[:,3]>0,3].mean()-.4)*10,負pips=(z[z[:,3]<=0,3].mean()-.4)*10,前R=g.mean(),後R=R.mean(),y23=R[yr==2023].mean(),y24=R[yr==2024].mean(),y25=R[yr==2025].mean(),黒字本=int((np.array(y)>0).sum()),本=len(y),保有中央h=np.median(z[:,2]-z[:,1])/60,日またぎ=(M.dm[z[:,1].astype(int)]!=M.dm[z[:,2].astype(int)]).mean()*100),D
    W=[];S_={}
    for sf in(1,-1):
        for RR in RRS:
            for f in '0通当前構':
                w,D=go(sf,f,RR);s=why.norm_(pd.Series(D,M.ds)).loc['2023-07-01':];b=why.brief(s);w.update(シャープ=b['シャープ'],マイナス月=b['マイナス月'],隣=b['隣り合う'],候補=why.gate(s)['候補']);W.append(w);S_[w['売買'],f,RR]=s
    T=pd.DataFrame(W);T.round(3).to_csv(f'wall{TF}.csv',index=False);pd.set_option('display.width',260);pd.set_option('display.unicode.east_asian_width',True);print(T.drop(columns='ずらし').round(2).to_string(index=False))
    if len(SH)>1:
        print('偽の壁(ずらし)との比較: 1回あたりの後R。 実際 | ずらした6通り')
        for sf in(1,-1):
            for f in '通前構':
                for RR in(1.5,2.): print('買' if sf>0 else '売',f,RR,round(go(sf,f,RR)[0]['後R'],3),'|',[round(go(sf,f,RR,s)[0]['後R'],3) for s in SH[1:]])
    k=sorted(S_,key=lambda k:-why.sh(S_[k]))[:3];why.write(f'wall{TF}',[why.report(' '.join(map(str,q)),S_[q]) for q in k],' wall.py のうちシャープの高い3つ。');pickle.dump(S_,open(S+f'wall{TF}.pkl','wb'));print(round(time.time()-t0),'秒')
