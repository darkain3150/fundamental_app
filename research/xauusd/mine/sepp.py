"""110巡目: arXiv 2607.19497 の流れの決まり3つ。決めごとは TICK_RESULTS.md"""
import sys,numpy as np,pandas as pd,rb_path,cells,judge,contextlib,io,os
from score import Box
M=rb_path.M;COST=.0086
def signals(s):
    """s: 日ごとの終値。戻り: その日の終値までで決めた持ち高(値幅で割る前)"""
    r=s.pct_change();sg=(r**2).ewm(span=60,adjust=False).mean()**.5;z=(r/sg.shift()).clip(-10,10).fillna(0.);a,b=1-2/251,1-2/21;q=(1/(1-a*a)+1/(1-b*b)-2/(1-a*b))**-.5;e=q/(1-a)*z.ewm(alpha=1-a,adjust=False).mean()-q/(1-b)*z.ewm(alpha=1-b,adjust=False).mean()
    atr=s.diff().abs().rolling(20).mean();d=(s.ewm(span=20,adjust=False).mean()-s.ewm(span=250,adjust=False).mean())/atr;p=0;st=0.;o=[]
    for x,t,g in zip(s,atr,d):
        if not np.isfinite(g): o.append(0);continue
        if p and (st-x)*p>0 and g*p<=5: p=0
        elif p: st=max(st*p,(x-5*t*p)*p)*p
        if p==0 and abs(g)>5: p=int(np.sign(g));st=x-5*t*p
        o.append(p)
    c=np.sign(r).rolling(100).sum()/10;c=c.where(np.arange(len(s))%10==0).ffill();R=pd.DataFrame({'欧州型':e,'米国型':np.array(o,float),'TSMOM':c});R.iloc[:100]=0.;return R.fillna(0.)
def days(B): return pd.to_datetime(B.ms,unit='ms',utc=True).tz_convert('America/New_York').tz_localize(None).__add__(pd.Timedelta('7h')).normalize()
def closes():
    with contextlib.redirect_stdout(io.StringIO()):
        sys.path.insert(0,os.path.dirname(rb_path.HERE));import base,r100;D=base.get()[1];return r100.days(D)[1]
def weights(B,R):
    """前日までの持ち高を、その日の最初の節目から。大きさは、米国型は建てた日の値幅で固定、ほかはその日の最初の値幅"""
    X=days(B);A=R.shift().reindex(X);nd=np.r_[True,X[1:]!=X[:-1]];W={}
    for k in R:
        v=A[k].values;w=np.zeros(len(v));p=0.;last=0.
        for i in range(len(v)):
            if i and B.b[i]!=B.b[i-1]: p=last=0.
            if nd[i] and np.isfinite(v[i]) and B.N[i]>0 and not B.st[i] and not(k=='米国型' and v[i]==last): p=v[i]/B.N[i];last=v[i]
            w[i]=p
        W[k]=w
    return W
if __name__=='__main__':
    s=closes();R=signals(s);print('日数',len(s),s.index[0].date(),s.index[-1].date(),'最大の空き',s.index.to_series().diff().dt.days.max());t=s.copy();t.iloc[2000:]*=1.3;c=signals(t);print('先読みの点検(2000日目より前の食い違い)',int((~np.isclose(c.iloc[:2000],R.iloc[:2000])).sum()))
    B=Box(M+'select.npz');W=weights(B,R);LO=np.load(M+'late.npy');wk=B.wk;db=B.db[wk];D=[db==i for i in range(3)]
    def y(w,late=False,cost=COST): g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(w,LO if late else B.dO,B.fin,B.N,B.sc,B.b,B.mu,B.di,cost,g,k);return g[wk],k[wk]
    sh=lambda v:np.array([v[d].mean()/v[d].std()*252**.5 for d in D]);sd={k:np.subtract(*y(w)).std() for k,w in W.items()};W['平均']=sum(W[k]/sd[k] for k in W);g=np.zeros(B.nd);k=np.zeros(B.nd);cells.parts(judge.cand2(B),B.dO,B.fin,B.N,B.sc,B.b,np.zeros(3),B.di,COST,g,k);g,k=g[wk],k[wk];yc=(g-k)/(g-k).std();b0=sh(yc);print('候補2',b0.round(2));F=np.random.default_rng(12000).choice([-1.,1.],(2000,len(yc)));A=[];U=[];L=[]
    for n,w in W.items():
        g,k=y(w);z=.5/(g-k).std();a=sh(yc+z*(g-k))-b0;gl,kl=y(w,True);l=sh(yc+z*(gl-kl))-b0;u=np.array([(sh(yc+z*(g*f-k))-b0).mean() for f in F]);A.append(a.mean());L.append(l.mean());U.append(u);e=(w!=0);print(n,'上がり幅',a.mean().round(3),'3つ',a.round(2),'5分遅れ',l.mean().round(3),'位置%',round((u<a.mean()).mean()*100,1),'単独',sh(g-k).round(2),'費用0',sh(g).round(2),'相関',np.corrcoef(g-k,yc)[0,1].round(2),'持つ時間 買・売',(w>0).mean().round(2),(w<0).mean().round(2),'変更の数',int((np.diff(w)!=0).sum()))
    i=int(np.argmax(A));mx=np.max(U,0);p=(mx<A[i]).mean()*100;print('4通りの最高',list(W)[i],round(A[i],3),'95%点',np.percentile(mx,95).round(3),'位置%',round(p,1),'★線を越えた' if p>=95 and A[i]>=.2 and L[i]>=.2 else '線に届かない')
