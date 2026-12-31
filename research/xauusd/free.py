"""T028 共通の決まりを指標前後の新規停止(R14)だけにした計算(R35)。XAU_TF=5/15/60 で判断の足を変える。
外したもの: 引け前の強制決済、1日1回、時間帯(サーバー2:00〜21:30、UTC22:00〜0:15)、損切り幅の下限(0.35ATR・1.5$)と上限(4/10ATR)。
残したもの: R14、口座の厳守事項 N16(UTC 0:00〜0:03 は建てず、0:04以降の最初の1分で建てる)、往復0.4$、確定した足だけで判断(先読みの防止)。
持ち高の終わりは、仮説ごとの損切り・追従・決済の理由だけ。日をまたぐ分は、サーバー日の終わりの値段で日ごとの損益に分ける。スワップは指定がなく未計算。"""
import sys,io,contextlib,time,pickle
with contextlib.redirect_stdout(io.StringIO()):
    from box3 import *
@njit(cache=True)
def simf(o,h,l,c,bar,i0,sig,mode,opx,sd,trl,ex,sgn,dm,nd,no):
    """返り値=取引(足,入,出,損益$,損切り幅,種別 1損切り2決済の理由4追従5データの終わり)と、日ごとのR"""
    T=[];free=0;n=len(o);D=np.zeros(nd)
    for q in range(len(sig)):
        b=sig[q]
        if b+1>=len(i0): break
        i=i0[b+1]
        if i<free or i>=n: continue
        st=sd[b]
        if mode==0: j=i;px=o[i]
        else:
            lim=opx[b];j=-1;px=0.
            for k in range(i,min(n-1,i+59)+1):
                if no[k]: continue   # 指標前後(R14)とUTC0:00〜0:03は、待ち注文も約定させない
                if mode==1 and ((sgn>0 and l[k]+.3<=lim) or (sgn<0 and h[k]>=lim)): j=k;px=min(o[k]+.3,lim)-.3 if sgn>0 else max(o[k],lim);break
                if mode==2 and ((sgn>0 and h[k]+.3>=lim) or (sgn<0 and l[k]<=lim)): j=k;px=max(o[k]+.3,lim)-.3 if sgn>0 else min(o[k],lim);break
            if j<0: continue
        e=px+(.35 if sgn>0 else -.05);R=sgn*(e-st)
        if not (st==st) or (sgn>0 and st>=px) or (sgn<0 and st<=px+.3): continue   # 損切りが入り値の反対側にある合図だけは、建てた瞬間に切られるので売買にならない
        s0=st;why=0;k=j;x=0.;mk=e
        while True:
            if k>=n: k=n-1;x=c[k]+(-.05 if sgn>0 else .35);why=5;break
            if k>j and bar[k]!=bar[k-1]:
                g=bar[k]-1
                if g>b and ex[g]: x=o[k]+(-.05 if sgn>0 else .35);why=2;break
                t=trl[g]
                if g>b and t==t:
                    if sgn>0 and t>st: st=t
                    if sgn<0 and t+.3<st: st=t+.3
            if sgn>0 and l[k]<=st: x=(min(o[k],st) if k>j else st)-.05;why=1 if st==s0 else 4;break
            if sgn<0 and h[k]+.3>=st: x=(max(o[k]+.3,st) if k>j else st)+.05;why=1 if st==s0 else 4;break
            if k+1<n and dm[k+1]!=dm[k]:
                m=c[k] if sgn>0 else c[k]+.3
                if dm[k]>=0: D[dm[k]]+=sgn*(m-mk)/R
                mk=m
            k+=1
        if dm[k]>=0: D[dm[k]]+=sgn*(x-mk)/R
        T.append((b,j,k,sgn*(x-e),R,why));free=k+1
    return T,D
class Free:
    def __init__(s,full=None):
        """full=(b,G) を渡すとその状態量を使う"""
        with contextlib.redirect_stdout(io.StringIO()):
            b=full[0] if full else Box();s.G=full[1] if full else allF(b)
        s.b=b;F=b.F;A=b.A;s.n=len(F['c']);s.ok=~F['blk']&~np.isnan(F['a'])&~np.isnan(F['da'])
        s.ds=A.D.index[(A.D.index>='2023-01-20')&(A.D.index<'2026-01-01')];ix=pd.Series(np.arange(len(s.ds)),s.ds);s.dm=np.asarray(ix.reindex(pd.DatetimeIndex(A.day)).fillna(-1).values,np.int64);s.dn=np.asarray(ix.reindex(pd.DatetimeIndex(F['day'])).fillna(-1).values,np.int64);s.ok&=s.dn>=0
        u=(A.d.utc.dt.hour*60+A.d.utc.dt.minute).values;z=u<4;nx=np.arange(len(u));nx=pd.Series(np.where(z,np.nan,nx)).bfill().fillna(len(u)).values.astype(np.int64);s.i0=nx[F['i0'].astype(np.int64)]
        s.no=z|blocked(A.d.srv.values);s.raw=(A.o,A.h,A.l,A.c,F['bar'])
    def f(s,e): return np.asarray(np.broadcast_to(ev(e,s.G),s.n),float).copy()
    def play(s,sg,mode,opx,st,tr,ex,side,delay=0): T,D=simf(*s.raw,s.i0+delay,sg,mode,opx,st,tr,ex,side,s.dm,len(s.ds),s.no);return np.array(T,float).reshape(-1,6),D
    def one(s,x,delay=0):
        en=np.nan_to_num(s.f(x[4]))>0;en=en&~(np.nan_to_num(P(en))>0)&s.ok;sg=np.flatnonzero(en);md,px=(0,s.b.nan) if not x[5] else (1 if x[5][0]=='L' else 2,s.f(x[5][2:]))
        return s.play(sg,md,px,s.f(x[6]),s.f(x[7]) if x[7] else s.b.nan,np.nan_to_num(s.f(x[8]))>0,1 if x[0]=='B' else -1,delay)+(len(sg),)
def pool():
    """この足で動かす仮説。5分・15分は1〜3巡目、1時間は全部の巡目(1〜9)。形は (売買,考え方,仮説,なぜ,入口,注文,損切り,追従,決済,理由)"""
    from logics2 import L2 as l2; from logics import L as l1
    return [(1,(x[0],)+x[2:]) for x in l1]+[(2,x) for x in l2]+[(3,x) for x in L3]
if __name__=='__main__':
    t0=time.time();rows=[];Ds={}
    if TF==60:
        with contextlib.redirect_stdout(io.StringIO()):
            import hunt;p=hunt.Parts();from logics4 import L4;from logics5 import L5;from logics6 import L6;from logics7 import L7;from logics8 import L8;from logics9 import L9
        M=Free((p.b,p.G));H=[(i,x) for i,l in zip(range(4,10),(L4,L5,L6,L7,L8,L9)) for x in l]
    else: M=Free();H=pool()
    for i,x in H:
        r,d,ns=M.one(x);_,d1,_=M.one(x,1);m=pd.Series(d,M.ds);y=m.groupby(m.index.year).sum();mo=m.groupby(m.index.to_period('M')).sum()<0;Ds[i,x[0],x[2]]=d
        n=len(r);w=r[:,3]>0;h=(r[:,2]-r[:,1]) if n else np.array([np.nan]);dd=(M.dm[r[:,1].astype(int)]!=M.dm[r[:,2].astype(int)]) if n else np.array([np.nan])
        rows.append(dict(巡=i,売買=x[0],仮説=x[2],合図=ns,回数=n,y23=y[2023],y24=y[2024],y25=y[2025],計=m.sum(),遅れ計=d1.sum(),マイナス月=int(mo.sum()),勝率=w.mean()*100 if n else np.nan,勝pips=r[w,3].mean()*10 if w.any() else np.nan,負pips=r[~w,3].mean()*10 if (~w).any() else np.nan,保有中央分=np.median(h),日またぎ=dd.mean()*100,費用R=(.4/r[:,4]).mean() if n else np.nan))
    T=pd.DataFrame(rows);T.round(3).to_csv(f'free{TF}_list.csv',index=False);pickle.dump((M.ds,Ds),open(S+f'free{TF}.pkl','wb'))
    print('足',TF,'分 仮説',len(T),'取引',T.回数.sum(),round(time.time()-t0),'秒');print(T.groupby(['巡','売買']).agg(本=('計','size'),黒字=('計',lambda x:(x>0).sum()),回数=('回数','sum'),y23=('y23','sum'),y24=('y24','sum'),y25=('y25','sum'),計=('計','sum'),遅れ=('遅れ計','sum'),保有分=('保有中央分','median'),日またぎ=('日またぎ','mean'),費用R=('費用R','median')).round(2).to_string())
    print('約定÷合図8割未満',((T.回数<.8*T.合図)).sum(),'取引0',(T.回数==0).sum(),'3年とも黒字かつ遅れても黒字',((T.y23>0)&(T.y24>0)&(T.y25>0)&(T.遅れ計>0)).sum())
