"""T011 指値で入るとコストを下げられるか。C1・C3・C4と「当日の流れに乗る」を、成行と指値で比べる。約定しない取引は取り逃しとして0で数える。"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from fund import *
    from base3 import load
A,e=load();e=e[e.s.isin(['C1','C3','C4'])].copy();last=pd.Series(np.arange(len(A.t))).groupby(A.day).max();e['xi']=np.minimum(e.xi,last.reindex(pd.DatetimeIndex(A.day[e.ei])).values-5);e=e[e.xi-e.ei>=90].reset_index(drop=True)
at=A.D.atr.reindex(pd.DatetimeIndex(A.day[e.ei])).values;y=pd.DatetimeIndex(A.t[e.ei]).year.values
def lim(k,W):
    R=np.zeros(len(e));f=np.zeros(len(e),bool)
    for q,(i,d,sl,x) in enumerate(zip(e.ei,e.d,e.sl,e.xi)):
        o=A.o[i];p=o-d*k*at[q]+(.3 if d>0 else 0.)   # 買いはAsk、売りはBid基準の指値
        w=slice(i,i+W);hit=np.flatnonzero(A.l[w]+.3<=p-.05) if d>0 else np.flatnonzero(A.h[w]>=p+.05)   # 0.05$抜けて初めて約定
        if not len(hit): continue
        j=i+hit[0];f[q]=True;st=p-d*sl;z=slice(j,x);b=np.flatnonzero(A.l[z]<=st) if d>0 else np.flatnonzero(A.h[z]+.3>=st);X=(st if len(b) else A.o[x]+(0 if d>0 else .3))-d*.05
        if len(b): m=j+b[0];X=(min(A.o[m],st) if d>0 else max(A.o[m]+.3,st))-d*.05 if m>j else st-d*.05
        R[q]=d*(X-p)/sl
    return R,f
b=A.bt(e.ei.values,e.d.values,e.sl.values,xi=e.xi.values,ov=True);dd=pd.DatetimeIndex(b.t).normalize();sh=lambda r,m:(lambda s:s.mean()/s.std()*252**.5)(pd.Series(r[m]).groupby(dd[m]).sum().reindex(A.D.index[np.isin(A.D.index.year,np.unique(y[m]))],fill_value=0.))
def pr(n,r,f=None): print(f'{n:22s}'+' '.join(f"{Y} {r[y==Y].mean():+.3f}R シャープ{sh(r,y==Y):+.2f}" for Y in(2023,2024,2025))+(f' 約定{f.mean()*100:.0f}% 約定した分{r[f].mean():+.3f}R 取り逃しの成行の成績{b.R.values[~f].mean():+.3f}R' if f is not None else ''))
pr('成行',b.R.values)
for k in(0.,.03,.07,.15):
    for W in(30,90): pr(f'指値 ATR×{k} {W}分',*lim(k,W))
