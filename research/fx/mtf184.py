"""184巡目: 183巡目と同じ決まりを、ドルとの7組と金に当てる。決めごとは ../xauusd/TICK_RESULTS.md。使い方: mtf184.py / mtf184.py look"""
import sys,os;sys.argv.append('up');sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))+'/../xauusd/mine',os.path.dirname(os.path.abspath(__file__))]
import numpy as np,pandas as pd,fx,mtf182 as m
from concurrent.futures import ProcessPoolExecutor
def width(d):
    """終わった20日の高安の幅の平均(ニューヨーク17:00区切り)"""
    u=(pd.DatetimeIndex(pd.to_datetime(d.ms.values,unit='ms',utc=True)).tz_convert('America/New_York')+pd.Timedelta('7h')).tz_localize(None).normalize();g=d.groupby(u.values);x=(g.h.max()-g.l.min())[lambda z:z.index.dayofweek<5];return u,x.rolling(20).mean().shift().reindex(u).ffill().values
def pair(j,S):
    c=fx.PAIR[j];t,b,a=fx.raw(c,range(2005,2015) if S=='A' else range(2014,2022));k=np.ones(len(t),bool)
    if S=='B': k=t*60000<pd.Timestamp('2021-07-01').value//10**6
    t,b,a=t[k],b[k],a[k];q=(b+a)/2;d=pd.DataFrame(dict(o=q[:,0],h=q[:,1],l=q[:,2],c=q[:,3],ms=t*60000));u,N=width(d);d['N']=np.nan_to_num(N)
    sp=a[:,0]-b[:,0];yr=pd.to_datetime(d.ms,unit='ms').dt.year.values;p=pd.Series(sp).groupby(yr).transform(lambda z:z.quantile(.9)).values;cost=np.maximum(sp,p)/2+.5*fx.PIP[j];d['kc']=np.where(d.N>0,cost/np.where(d.N>0,d.N,1),0.)
    Z=np.load(m.M+dict(A='past_05.npz',B='past_check.npz')[S]);st=Z['st'].astype(bool);i=np.searchsorted(Z['ms'],d.ms.values);i2=np.minimum(i,len(st)-1);d['st']=np.where(Z['ms'][i2]==d.ms.values,st[i2],False)
    us=fx.asof(*fx.fred(fx.RATE['USD'],1),d.ms.values);ot=fx.asof(*fx.fred(fx.RATE[fx.CUR[j]],60),d.ms.values);base,quo=(us,ot) if fx.INV[j] else (ot,us);gap=np.r_[np.diff(u.values).astype('timedelta64[D]').astype(int),0];x=np.nan_to_num((quo-base)/100/365*gap)*d.c.values;d['fin']=np.maximum(x,0);d['fs']=np.maximum(-x,0);return d
def job(a):
    j,S=a;G=m.engine.Side(m.engine.W+S+'.npz') if j>=0 else None;P=m.Part(S) if j<0 else m.Part(S,pair(j,S),G);o={}
    if j<0: u,N=width(P.d);k=(P.d.N.values>0)&np.isfinite(N);o['N比']=round(float(np.median(N[k]/P.d.N.values[k])),3)
    o['停止']=int(P.d.st.sum());o['費用/N']=round(float(np.median(P.kc[P.d.N.values>0])),4);RV=[('t',1,[2,3]),('t',-1,[2,3]),('r',1,[1,2]),('r',-1,[1,2])]
    for n,q in dict(中心=m.SW,逆=RV,なし=[(k,g,None) for k in'tr' for g in(1,-1)],流れ=[('t',1,[1]),('t',-1,[1])],箱=[('r',1,[3]),('r',-1,[3])],買い=[m.SW[0],m.SW[2]],売り=[m.SW[1],m.SW[3]]).items(): o[n]=m.book(P,q)
    o['ずらし']=[m.book(P,m.SW,shift=7*w)[0] for w in range(1,25)];return a,o
if __name__=='__main__':
    if 'look' in sys.argv:
        d=pair(1,'A');P=m.Part('A',d);cut=400001;C=m.Part('A',d.iloc[:cut].copy());
        for k in P.sig: a,b=[x[x.i<cut-2].reset_index(drop=True) for x in(P.sig[k],C.sig[k])];print(k,len(a),len(b),'食い違い',int((np.abs(a.values.astype(float)-b.values.astype(float))>1e-9).any(axis=1).sum()) if len(a)==len(b) else -1)
        sys.exit()
    with ProcessPoolExecutor(3) as E: R=dict(E.map(job,[(j,s) for s in'AB' for j in range(-1,7)]))
    G=[m.engine.Side(m.engine.W+s+'.npz') for s in'AB'];nm=lambda j:'金' if j<0 else fx.PAIR[j].upper()
    def gain(ys):
        o=[]
        for k in(0,1): z=G[1-k];sd=(z.c[z.wk].std(),ys[1-k][z.wk].std()+1e-12);o.append(round(G[k].gain(ys[k],sd),3))
        return o
    f=lambda v,n=3:[round(float(x),n) for x in v]
    print('金のNとの比(同じ数え方)',[R[-1,s]['N比'] for s in'AB'])
    def show(t,js,kind='中心'):
        ys=[sum(R[j,s][kind][0] for j in js)/len(js) for s in'AB'];ps=[np.concatenate([R[j,s][kind][1] for j in js]) for s in'AB'];v=np.concatenate([y[g.wk] for y,g in zip(ys,G)]);sr=[g.whole(y) for y,g in zip(ys,G)];z=''
        if kind=='中心': B=[[G[i].whole(sum(R[j,s]['ずらし'][w] for j in js)/len(js)) for i,s in enumerate('AB')] for w in range(24)];z=('位置',round(np.mean([min(b)<min(sr) for b in B])*100),'ずらしの中央',f(np.median(B,0),2))
        print(t,kind,'回数',[len(p) for p in ps],'1回(N)',f([p.mean() for p in ps]),'日ごとの平均÷誤差',round(float(v.mean()/v.std()*len(v)**.5),2),'年率',f(sr,2),'候補2への差',gain(ys),*z,flush=True)
    for j in range(-1,7): show(nm(j),[j]);print('   費用/N',[R[j,s]['費用/N'] for s in'AB'],'停止の足',[R[j,s]['停止'] for s in'AB'])
    show('7組',range(7));show('USDJPY・EURUSD・AUDUSD',[1,0,3])
    for k in('中心','逆','なし','流れ','箱','買い','売り'): show('金+7組',range(-1,7),k)
    for k in('逆','なし'): show('7組',range(7),k)
    for n,p in zip('前後',(0,1)): a,b=[np.concatenate([R[j,'AB'[p]][k][1] for j in range(-1,7)]) for k in('中心','逆')];print('切り替えの価値',n,round(a.mean()-b.mean(),4),'誤差',round((a.var()/len(a)+b.var()/len(b))**.5,4))
