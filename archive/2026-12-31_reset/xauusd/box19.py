"""T055 logics19.py を box18.py の計算で動かす。--count は損益を見ない。材料だけを営業日で20〜220日ずらした場合と比べる。"""
import sys
import box18 as Z
from box18 import *
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import fund
from logics19 import L19
SV=pd.read_parquet(fund.S+'XAGUSD_u.pq').set_index('srv');UJ=pd.read_parquet(fund.S+'USDJPY_u.pq').set_index('srv').c
def daily():
    fr,BD=fund.fr,fund.BDay;R={}
    def al(x,lag,lim): x=x.dropna().copy();x.index=x.index+(BD(lag) if lag<5 else pd.Timedelta(days=lag));return x[~x.index.duplicated(keep='last')].sort_index(),pd.Timedelta(days=lim)
    r=fr('DFII10');R['r1m']=al(r.diff(20),2,7);R['r5']=al(r.diff(5),2,7);R['t5']=al(fr('DGS2').diff(5),2,7);x=np.log(fund.dxy());R['dx']=al(x-x.ewm(span=50,min_periods=50).mean(),1,7);R['dx5']=al(x.diff(5),1,7)
    g=np.log(fund.gld());R['gd5']=al(g.diff(5),2,7);R['gd20']=al(g.diff(20),2,7);ex=lambda f:pd.to_numeric(pd.read_csv(f,index_col=0,parse_dates=True).iloc[:,0],errors='coerce').dropna();v=ex(fund.S+'ext/VIXCLS.csv');R['vx5']=al(v/v.shift(5)-1,2,5)
    q=pd.DataFrame(dict(h=h,l=l,c=c),index=t).resample('1D').agg(dict(h='max',l='min',c='last')).dropna();gv=ex(fund.S+'gvz_t.csv');gv,_=al(gv,2,4);gv=gv.reindex(q.index,method='ffill',tolerance=pd.Timedelta('4D'))/252**.5/((q.h-q.l)/q.c.shift()*100).rolling(20).mean().shift();R['iv']=(gv,pd.Timedelta('0D'));R['ivm']=(gv.expanding(60).median().shift(),pd.Timedelta('0D'))
    k=pd.DataFrame(fund.json.load(open(fund.X2C)));k.index=pd.to_datetime(k.report_date_as_yyyy_mm_dd);k=k.sort_index();k=k[~k.index.duplicated()];m=(k.m_money_positions_long_all.astype(float)-k.m_money_positions_short_all.astype(float))/k.open_interest_all.astype(float);p=m.rolling(156,min_periods=100).rank(pct=True);p=p[~((p.index>='2025-10-01')&(p.index<'2026-01-01'))];R['ct']=al(p,6,9)
    return q,R
Q_,R_=daily();days=Q_.index
def add(F,off,sh=0):
    """sh=他の市場・材料だけを過去sh営業日の値に差し替える(金の値はそのまま)"""
    z=(t-pd.Timedelta(hours=off)).floor('4h');cut=np.r_[0,np.flatnonzero(z[1:]!=z[:-1])+1];e=np.r_[cut[1:],n];st,en=t[cut],t[e-1];dy=en.normalize();F=dict(F)
    di=days.get_indexer(dy);D2=days[np.maximum(di-sh,0)]
    for k,(x,tol) in R_.items(): F[k]=x.reindex(days,method='ffill',tolerance=tol).reindex(D2).values if tol>pd.Timedelta(0) else x.reindex(D2).values
    b=pd.Series(np.arange(len(cut)),z[cut]);g=lambda s,how:getattr(s.groupby((s.index-pd.Timedelta(hours=off)).floor('4h')),how)().reindex(z[cut]).values
    X=dict(sv=g(SV.c,'last'),svh=g(SV.h,'max'),svl=g(SV.l,'min'),uj=g(UJ,'last'))
    if sh:
        w=sh*6
        for k in X: X[k]=np.roll(X[k],w);X[k][:w]=np.nan
    F.update(X);cs=np.roll(F['c'],sh*6) if sh else F['c'];F['jg']=cs*F['uj'];F['gs']=cs/F['sv']
    mo=Q_.groupby(Q_.index.to_period('M')).agg(dict(h='max',l='min')).shift();pm=dy.to_period('M');F['pmh'],F['pml']=mo.h.reindex(pm).values,mo.l.reindex(pm).values;return F
BASE={k:Z.FT[k] for k in range(4)}
def setf(off,sh=0): F,en,bx=BASE[off];Z.FT[off]=(add(F,off,sh),en,bx)
if __name__=='__main__':
    for k in range(4): setf(k)
    if '--count' in sys.argv:
        F=Z.FT[0][0];print('欠け(2023-02以降の割合)',{k:round(float(np.isnan(F[k][180:]).mean()),3) for k in('sv','uj','r1m','r5','t5','dx','dx5','gd5','gd20','vx5','iv','ivm','ct','pmh')})
        for x in L19: T,_,cn=one(x);d=(T.k-T.i)/60;print(x[0],x[1][:36],cn.astype(int).tolist(),'約定',len(T),'1本以内%',round((d<=4).mean()*100) if len(T) else '','最長h',round(d.max()) if len(T) else '','理由',T.理由.value_counts().sort_index().to_dict())
        sys.exit()
    Y=lambda D:[round(float(D[DS.year==y].sum()),1) for y in(2023,2024,2025)];A={};Q=[];N={j:[] for j in range(len(L19))}
    for off in range(4):
        for j,x in enumerate(L19):
            T,D,_=one(x,off);A[off,j]=D
            if off==0: Q.append(T)
    A1={j:one(x,0,1)[1] for j,x in enumerate(L19)};f0=[one(x,0,0,0.,0.)[1].sum() for x in L19]
    for sh in range(20,221,20):
        setf(0,sh)
        for j,x in enumerate(L19): N[j].append(one(x)[1])
    setf(0)
    for j,x in enumerate(L19):
        T=Q[j];w=T.損益>0;d=(T.k-T.i)/60;nt=np.asarray(t[T.i].normalize()!=t[T.k].normalize());a=A[0,j].sum()
        print(x[0],x[1],f'| {len(T)}回 勝率{w.mean()*100:.0f}% pips {T.損益[w].mean()*10:+.0f}/{T.損益[~w].mean()*10:+.0f} 保有{d.mean():.0f}h 日またぎ{nt.mean()*100:.0f}%',Y(A[0,j]),f'計{a:+.1f} 費用0 {f0[j]:+.1f} 区切り1-3h',[round(float(A[k,j].sum()),1) for k in(1,2,3)],'材料ずらし11中実際以上',int(sum(q.sum()>=a for q in N[j])))
    nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':];g=lambda sd,off=0:sum(A[off,j] for j,x in enumerate(L19) if x[0] in sd);g1=lambda sd:sum(A1[j] for j,x in enumerate(L19) if x[0] in sd)
    mon=lambda D:pd.Series(D,DS).loc['2023-03-01':].groupby(lambda q:q.to_period('M')).sum();H=[user_h4.run(off=k)[1] for k in range(4)];H1=user_h4.run(delay=1)[1];r=mon(H[0])
    for sd,nm in(('B','買い'),('S','売り'),('BS','全部')):
        m=mon(g(sd));ns=[float(why.sh(nz(sum(N[j][i] for j,x in enumerate(L19) if x[0] in sd)))) for i in range(11)];s=nz(g(sd));q=[why.brief(nz(g(sd,k))) for k in range(4)]
        print(nm,'区切り0-3h',[(round(float(b['シャープ']),2),b['マイナス月'],b['隣り合う']) for b in q],'材料ずらしのシャープ',np.round(ns,2).tolist(),'gate',why.gate(s,nz(g1(sd)))['候補'],'| H4の抜けの負け月',int((r<0).sum()),'この箱',int((m<0).sum()),'両方',int(((m<0)&(r<0)).sum()))
        q=[why.brief(nz(g(sd,k))+nz(H[k])) for k in range(4)];print('   H4の抜けと合わせる',[(round(float(b['シャープ']),2),b['マイナス月'],b['隣り合う']) for b in q],'gate',why.gate(s+nz(H[0]),nz(g1(sd))+nz(H1))['候補'])
    q=pd.concat([Q[j].assign(向き='買' if x[0]=='B' else '売',考え方=x[1][:16]) for j,x in enumerate(L19)]);q['d']=t[q.i].normalize();q['時']=t[q.i].hour;q['pips']=q.損益*10;q['費用']=.4/q.R;q['決済']=q.理由.map({1.:1,2.:2,3.:2,4.:2,5.:3}).astype(int);q['R']=q.損益/q.R
    X=pd.DataFrame({f'{x[0]}{j}':A[0,j] for j,x in enumerate(L19)},DS);z=lambda c_:X[[k for k in X if k[0] in c_]]
    why.write('box19',[why.report(n_,why.norm_(z(c_).sum(axis=1)),z(c_),q[q.向き.isin(m_)]) for n_,c_,m_ in(('他市場・材料の買い12本','B',['買']),('売り10本','S',['売']),('全部','BS',['買','売']))],' logics19.py、box19.py。4時間足、往復0.4$。')
