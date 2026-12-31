"""T053の点検: ①先読み(1分足を途中で切っても、切る前の合図と水準が同じか) ②同じ入り口・損切りで、決済だけ2Rに固定した場合(勝ちの大きさをそろえる。W072・W073)。"""
import box18 as B
from box18 import *
def sig(F,x):
    N_=len(F['c']);v=lambda s:np.full(N_,np.nan) if s=='' else np.asarray(np.broadcast_to(eval(s,dict(F)),N_),float);return [np.nan_to_num(v(x[3]))>0]+[v(x[k]) for k in(4,5,6)]+[np.nan_to_num(v(x[7]))>0]
full=[sig(FT[0][0],x) for x in L18];raw=(B.o,B.h,B.l,B.c,B.t,B.n);bad=0;cnt=0
for cut in np.linspace(n*.35,n*.97,12).astype(int):
    B.o,B.h,B.l,B.c,B.t,B.n=o[:cut],h[:cut],l[:cut],c[:cut],t[:cut],cut;F=B.feat(0)[0];m_=len(F['c'])-1   # 最後の足は未確定なので比べない
    for j,x in enumerate(L18):
        for a,b in zip(sig(F,x),full[j]): bad+=int((~np.isclose(a[:m_].astype(float),b[:m_].astype(float),equal_nan=True)).sum());cnt+=m_
B.o,B.h,B.l,B.c,B.t,B.n=raw;print('①先読みの食い違い',bad,'/',cnt)
def two(x,off=0,dl=0,rr=2.):
    F,en,bx=FT[off];N_=len(F['c']);S_=sig(F,x);g=1 if x[0]=='B' else -1;e=F['c'];nan=np.full(N_,np.nan)
    return play(o,h,l,c,bx,e,en,S_[0]&np.isfinite(F['a']),g,S_[1],e+rr*(e-S_[1]),nan,np.zeros(N_,bool),0,dm,ND,no,dl,.3,.05)[1]
nz=lambda D:why.norm_(pd.Series(D,DS)).loc['2023-07-01':]
for sd in 'BS':
    f=lambda off=0,dl=0,rr=2.:sum(two(x,off,dl,rr) for x in L18 if x[0]==sd);P=[f(k) for k in range(4)]
    print('②決済を2Rに固定',sd,'計R 区切り0-3h',[round(float(p.sum()),1) for p in P],[(round(float(why.sh(nz(p))),2),why.brief(nz(p))['マイナス月'],why.brief(nz(p))['隣り合う']) for p in P],'gate',why.gate(nz(P[0]),nz(f(0,1)))['候補'])
    H=user_h4.run()[1];z=nz(P[0])+nz(H);print('   H4の抜けと合わせる',round(float(why.sh(z)),2),why.brief(z),why.gate(z)['候補'])
