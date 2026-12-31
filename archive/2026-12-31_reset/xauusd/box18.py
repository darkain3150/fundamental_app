"""T053 logics18.py を4時間足で動かす。区切り0〜3時間。--count は損益を見ない。"""
import sys
from user_h4_chk import *
import user_h4
from logics18 import L18
P=lambda x,k:pd.Series(x).shift(k).values
MX=lambda x,k:pd.Series(x).rolling(k).max().values
MN=lambda x,k:pd.Series(x).rolling(k).min().values
def feat(off):
    q=pd.DataFrame(dict(o=o,h=h,l=l,c=c),index=t);z=(t-pd.Timedelta(hours=off)).floor('4h');cut=np.r_[0,np.flatnonzero(z[1:]!=z[:-1])+1];e=np.r_[cut[1:],n]
    F=dict(o=o[cut],h=np.maximum.reduceat(h,cut),l=np.minimum.reduceat(l,cut),c=c[e-1],np=np,P=P,MX=MX,MN=MN,abs=np.abs);en=np.where(e<n,user_ch.ENT[np.minimum(e,n-1)],n+9)
    H,L,C=F['h'],F['l'],F['c'];pc=P(C,1);F['r']=H-L;F['a']=pd.Series(np.maximum(H,pc)-np.minimum(L,pc)).rolling(20).mean().values
    for k in(20,50,120,200): x=pd.Series(C).ewm(span=k,adjust=False).mean().values.copy();x[:k-1]=np.nan;F[f'e{k}']=x
    lt=t[e-1];F['m']=np.asarray(lt.hour*60+lt.minute)+1;F['wd']=np.asarray(lt.dayofweek);F['dom']=np.asarray(lt.day);day=lt.normalize()
    D=q.resample('1D').agg(dict(o='first',h='max',l='min',c='last')).dropna();g=lambda x:x.reindex(day).values
    F['dh'],F['dl'],F['dc']=g(D.h.shift()),g(D.l.shift()),g(D.c.shift());F['do']=g(D.o);F['dhh']=pd.Series(H).groupby(day).cummax().values   # 当日の足だけの高値
    dn=(D.h<D.h.shift()).astype(int);F['dhd']=g(dn.groupby((dn==0).cumsum()).cumsum().shift());bd=pd.bdate_range('2022-12-01','2026-02-28');F['eom']=pd.Series(bd,bd).groupby(bd.to_period('M')).transform(lambda x:np.arange(len(x))[::-1]+1).reindex(day).values   # 平日だけで数えた月末までの日数
    wk=q.resample('W-FRI').agg(dict(o='first',h='max',l='min'));w=wk.shift().reindex(day,method='bfill');F['wh'],F['wl']=w.h.values,w.l.values;F['wo']=wk.o.reindex(day,method='bfill').values
    mo=D[D.index.dayofweek==0].reindex(D.index,method='ffill',limit=4);F['moh'],F['mol']=[np.where(F['wd']==0,np.nan,g(x)) for x in(mo.h,mo.l)]
    ph=np.r_[False,False,(H[2:-2]>np.maximum(H[1:-3],H[:-4]))&(H[2:-2]>=np.maximum(H[3:-1],H[4:])),False,False];pl=np.r_[False,False,(L[2:-2]<np.minimum(L[1:-3],L[:-4]))&(L[2:-2]<=np.minimum(L[3:-1],L[4:])),False,False]
    for nm,p_,v in(('sh',ph,H),('sl',pl,L)):
        y=pd.Series(v[p_],np.flatnonzero(p_)+2)   # 両側2本。2本後に確定
        for k in(1,2,3): F[f'{nm}{k}']=y.shift(k-1).reindex(range(len(C)),method='ffill').values
    return F,en.astype(np.int64),np.cumsum(np.r_[0,(z[1:]!=z[:-1]).astype(int)])
@njit(cache=True)
def play(o,h,l,c,bx,C,en,sg,g,ST,TP,LV,FL,mx,dm,nd,no,dl,sp,sl_):
    T=[];D=np.zeros(nd);free=0;n=len(o);cn=np.zeros(4)
    for j in range(len(sg)):
        if not sg[j]: continue
        cn[0]+=1;i=en[j]+dl
        if i>=n: continue
        if i<free: cn[1]+=1;continue
        if no[i]: cn[2]+=1;continue
        e=o[i]+sp+sl_ if g>0 else o[i]-sl_;st=ST[j] if g>0 else ST[j]+sp;tp=TP[j] if g>0 else TP[j]+sp;R=g*(e-st)
        if not(R>.5) or (tp==tp and g*(tp-e)<=.4): cn[3]+=1;continue   # 損切りが逆側か0.5$以内、または利確が費用以下
        k=i;mk=e;f=0. if g>0 else sp
        while True:
            if k>i and bx[k]!=bx[k-1]:
                b=bx[k]-1
                if b>j and ((LV[j]==LV[j] and g*(C[b]-LV[j])<0) or FL[b] or (mx>0 and b-j>=mx)): x=o[k]+f-g*sl_;w=2. if (LV[j]==LV[j] and g*(C[b]-LV[j])<0) else 3.;break
            if (l[k]<=st if g>0 else h[k]+sp>=st): x=((min(o[k],st) if g>0 else max(o[k]+sp,st)) if k>i else st)-g*sl_;w=1.;break
            if tp==tp and (h[k]>=tp if g>0 else l[k]+sp<=tp): x=tp;w=4.;break
            if k==n-1: x=c[k]+f;w=5.;break
            if dm[k+1]!=dm[k]:
                if dm[k]>=0: D[dm[k]]+=g*(c[k]+f-mk)/R
                mk=c[k]+f
            k+=1
        if dm[k]>=0: D[dm[k]]+=g*(x-mk)/R
        T.append((float(g),i,k,e,x,R,w));free=k+1
    return T,D,cn
FT={k:feat(k) for k in range(4)}
def one(x,off=0,delay=0,sp=.3,sl_=.05,sh=0):
    F,en,bx=FT[off];N_=len(F['c']);v=lambda s:np.full(N_,np.nan) if s=='' else np.asarray(np.broadcast_to(eval(s,dict(F)),N_),float)
    sg=np.nan_to_num(v(x[3]))>0;fl=np.nan_to_num(v(x[7]))>0;W=[v(x[k]) for k in(4,5,6)];sg=sg&np.isfinite(F['a'])
    if sh:   # 合図をsh本ずらす。水準は終値からの距離をATR比で移す
        C_,a_=F['c'],F['a'];sg=np.roll(sg,sh)&np.isfinite(a_);W=[C_+np.roll((w-C_)/a_,sh)*a_ for w in W]
    T,D,cn=play(o,h,l,c,bx,F['c'],en,sg,1 if x[0]=='B' else -1,*W,fl,x[8],dm,ND,no,delay,sp,sl_)
    T=pd.DataFrame(T,columns='側 i k 入 出 R 理由'.split()).astype({'i':int,'k':int});T['損益']=T.側*(T.出-T.入);return T[dm[T.i]>=0].reset_index(drop=True),D,cn
if __name__=='__main__':
    if '--count' in sys.argv:
        for x in L18: T,_,cn=one(x);d=(T.k-T.i)/60;print(x[0],x[1][:34],'合図/保有中/停止/不成立',cn.astype(int).tolist(),'約定',len(T),'1本以内%',round((d<=4).mean()*100),'最長h',round(d.max()) if len(T) else '','5日超',int((d>120).sum()),'理由',T.理由.value_counts().sort_index().to_dict())
        sys.exit()
    Y=lambda D:[round(float(D[DS.year==y].sum()),1) for y in(2023,2024,2025)]
    A={};Q=[]
    for off in range(4):
        for j,x in enumerate(L18):
            T,D,_=one(x,off);A[off,j]=D
            if off==0: Q.append(T.assign(j=j))
    f0=[one(x,0,0,0.,0.)[1].sum() for x in L18];sd=range(66,66*12,66)
    for j,x in enumerate(L18):
        T=Q[j];w=T.損益>0;d=(T.k-T.i)/60;nt=np.asarray(t[T.i].normalize()!=t[T.k].normalize());sx=[one(x,sh=z)[1].sum() for z in sd]
        print(x[0],x[1],f'| {len(T)}回 勝率{w.mean()*100:.0f}% pips {T.損益[w].mean()*10:+.0f}/{T.損益[~w].mean()*10:+.0f} 保有{d.mean():.0f}h 日またぎ{nt.mean()*100:.0f}%',Y(A[0,j]),f'計{A[0,j].sum():+.1f} 費用0 {f0[j]:+.1f} 区切り1-3h',[round(A[k,j].sum(),1) for k in(1,2,3)],'ずらし11中実際以上',sum(q>=A[0,j].sum() for q in sx))
    g=lambda sd_,off=0,dl=0:sum((A[off,j] if not dl else one(x,off,dl)[1]) for j,x in enumerate(L18) if x[0] in sd_)
    s=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':];H={(k,dl):user_h4.run(off=k,delay=dl)[1] for k,dl in((0,0),(1,0),(2,0),(3,0),(0,1))}
    mon=lambda D:pd.Series(D,DS).loc['2023-03-01':].groupby(lambda q:q.to_period('M')).sum()
    a,b,r=mon(g('B')),mon(g('S')),mon(H[0,0]);print('負ける月の重なり(34か月) H4の抜け',int((r<0).sum()),'買い',int((a<0).sum()),'両方',int(((r<0)&(a<0)).sum()),'売り',int((b<0).sum()),'両方',int(((r<0)&(b<0)).sum()))
    nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
    P={'買い13本':lambda o_,d_:nz(g('B',o_,d_)),'売り11本':lambda o_,d_:nz(g('S',o_,d_)),'全部':lambda o_,d_:nz(g('BS',o_,d_)),'H4の抜け':lambda o_,d_:nz(H[o_,d_]),'H4の抜け+買い':lambda o_,d_:nz(H[o_,d_])+nz(g('B',o_,d_)),'H4の抜け+全部':lambda o_,d_:nz(H[o_,d_])+nz(g('BS',o_,d_))}
    for k,f in P.items(): print(k,'区切り0-3h',[(round(float(why.sh(f(z,0))),2),why.brief(f(z,0))['マイナス月'],why.brief(f(z,0))['隣り合う']) for z in range(4)],'gate',why.gate(f(0,0),f(0,1)))
    q=pd.concat([Q[j].assign(向き='買' if x[0]=='B' else '売',考え方=x[1][:16]) for j,x in enumerate(L18)]);q['d']=t[q.i].normalize();q['時']=t[q.i].hour;q['pips']=q.損益*10;q['費用']=.4/q.R;q['決済']=q.理由.map({1.:1,2.:2,3.:2,4.:2,5.:3}).astype(int);q['R']=q.損益/q.R
    X=pd.DataFrame({f'{x[0]}{j}':A[0,j] for j,x in enumerate(L18)},DS);z=lambda c:X[[k for k in X if k[0] in c]]
    why.write('box18',[why.report(n_,why.norm_(z(c_).sum(axis=1)),z(c_),q[q.向き.isin(m_)]) for n_,c_,m_ in(('4時間足の買い13本','B',['買']),('4時間足の売り11本','S',['売']),('全部','BS',['買','売']))],' logics18.py、box18.py。4時間足で判断、往復0.4$。')
