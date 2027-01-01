"""171巡目: 単純な売買+機械学習のロット(勝つところで厚く張る)。決めごとは TICK_RESULTS.md。使い方: size171.py A|B (学ぶ側) / size171.py A|B plant(点検: 本物を仕込むと見つかるか)"""
import os,sys,json,numpy as np
from numba import njit
H=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[H+'/../loop',H]
from engine import Side,W,COST,band
from sklearn.ensemble import HistGradientBoostingRegressor as G
P=json.load(open(H+'/lex_parts.json'))['T'];M=os.environ['XAU_WORK'].rstrip('/')+'/mine/'
ID=['単純平均20と50の交差','平均20を値段が越える','平均50での押し目・戻り','ドンチャン20の抜け','RSI 30・70から戻る','MACDの交差','ボリンジャー2σの外から戻る','スーパートレンドの反転','包み足','長いヒゲの反転(ピンバー)'];TF={'30分':16,'2時間':46,'4時間':46,'1日':138}
nm=[p[0] for p in P];FORM=[(a,f,s,tr) for a in range(10) for f in range(4) for s in(1,-1) for tr in(0.,1.)]
@njit(cache=True)
def trades(ix,side,hold,tr,x,N,b,dO,fin):
    """1つの決まりの取引の一覧: 建てた節目、閉じた節目、費用後の損益(建てた時の値幅の倍数)。持っている間は建て直さない(engine.sim と同じ順番)"""
    n=len(x);o=[];f=0
    for i in ix:
        if i<f or N[i]<=0: continue
        u=N[i];p=side/u;pk=x[i]*side;r=p*dO[i]-(p*fin[i] if p>0 else 0.)-COST;j=i+1
        while j<n and b[j]==b[i]:
            v=x[j]*side;pk=max(pk,v)
            if j-i>=hold or (tr>0 and pk-v>=tr*u): break
            r+=p*dO[j]-(p*fin[j] if p>0 else 0.);j+=1
        if j<n and b[j]==b[i]: r-=COST*N[j]/u
        o.append((float(i),float(j),r));f=j
    return o
@njit(cache=True)
def hold_(a,z,p,n):
    d=np.zeros(n+1)
    for i in range(len(a)): d[a[i]]+=p[i];d[z[i]]-=p[i]
    return np.cumsum(d)[:-1]
def table(s):
    """取引の一覧と材料"""
    R=[]
    for k,(a,f,sd,tr) in enumerate(FORM):
        t=2*nm.index(list(TF)[f]+' '+ID[a])+(sd<0);v=np.array(trades(s.TI[t],float(sd),list(TF.values())[f],tr,s.x.astype(float),s.N,s.b,s.dO,s.fin))
        if len(v): R.append(np.c_[v,np.full(len(v),k)])
    R=np.concatenate(R);R=R[np.argsort(R[:,0],kind='stable')];return R[:,0].astype(int),R[:,1].astype(int),R[:,2],R[:,3].astype(int)
def relabel(s,a,z,k):
    c=np.cumsum(np.r_[0.,s.dO]);f=np.cumsum(np.r_[0.,s.fin]);sd=np.array([x[2] for x in FORM])[k];u=s.N[a];e=np.where((z<len(s.N))&(s.b[np.minimum(z,len(s.N)-1)]==s.b[a]),s.N[np.minimum(z,len(s.N)-1)]/u,0);return (sd*(c[z]-c[a])-(sd>0)*(f[z]-f[a]))/u-COST*(1+e)
def mats(s,side):
    Z=np.load(M+f'min1_{side}.npz');D={k:Z[k] for k in Z.files};x=np.log(s.x.astype(float));n=len(x);N=s.N/s.x;v={}
    same=lambda L:np.r_[np.zeros(L,bool),s.b[L:]==s.b[:-L]]
    import pandas as pd
    for L in(2,8,46,230,920):
        r=np.full(n,np.nan);r[L:]=x[L:]-x[:-L];r[~same(L)]=np.nan;v[f'動き{L}']=r/np.where(N>0,N,np.nan)/(L/46)**.5
        if L in(8,46,230): p=pd.Series(np.abs(np.diff(x,prepend=x[0]))).rolling(L).sum().values;v[f'まっすぐさ{L}']=np.abs(r)/np.where(p>0,p,np.nan)
    d=pd.Series(x);v['値幅の比']=(d.diff().rolling(92).std()/d.diff().rolling(920).std()).values;h,l=d.rolling(920).max(),d.rolling(920).min();v['高安の中の位置']=((d-l)/(h-l)).values
    u=pd.to_datetime(s.ms,unit='ms',utc=True).tz_convert('America/New_York');T={'時刻':(u.hour+u.minute/60).values.astype(float),'曜日':u.dayofweek.values.astype(float)}
    g={'分':[k for k in D if k.startswith('分')],'流れ':[k for k in D if k.startswith('流れ')],'強弱':[k for k in D if k.startswith('強弱')],'値動き':list(v),'時刻':list(T)};D.update(v);D.update(T);return D,g
SIGN=lambda k:k.startswith('流れ') or k.startswith('動き') or k=='高安の中の位置'
def X_(D,g,a,k,ag,groups):
    """建てる節目 a の材料。向きのある材料には、そのままの値に加えて売買の向きを掛けた値を足す。売り買いは別の列なので、別々の決まりも学べる"""
    F=np.array([(x[0],x[1],x[2],x[3]) for x in FORM],float)[k];c=[F[:,2],F[:,1],F[:,3],F[:,0]]
    for q in groups:
        for n in g.get(q,()):
            c.append(D[n][a])
            if SIGN(n): c.append((D[n][a]-(.5 if n=='高安の中の位置' else 0))*F[:,2])
    if '並び' in groups: c.append(ag[a]*F[:,2]);c.append(np.abs(ag[a]))
    return np.stack(c,1).astype('f4')
def fit(X,y,seed): 
    rng=np.random.default_rng(seed);i=rng.choice(len(y),min(len(y),80000),replace=False);return G(max_depth=3,learning_rate=.03,max_iter=200,min_samples_leaf=200,early_stopping=False,random_state=seed).fit(X[i],np.clip(y[i],-3,3))
ALL=['分','流れ','強弱','値動き','時刻','並び']
def main(tr,plant=False):
    te='B' if tr=='A' else 'A';S={q:Side(W+q+'.npz') for q in(tr,te)};sr=lambda s,y:[round(float(v),2) for v in s.parts(y)]+[round(s.whole(y),3)];I={}
    for q,s in S.items():
        a,z,r,k=table(s);assert np.abs(relabel(s,a,z,k)-r).max()<1e-6;n=len(s.x);sd=np.array([x[2] for x in FORM])[k];w=hold_(a,z,sd/s.N[a],n);ag=np.r_[0,(w*s.N)[:-1]];D,g=mats(s,q);I[q]=dict(a=a,z=z,r=r,k=k,sd=sd,ag=ag,D=D,g=g,w=w)
        print(q,'取引',len(a),'1回の平均(値幅の倍数)',round(r.mean(),4),'買い',round(r[sd>0].mean(),4),'売り',round(r[sd<0].mean(),4),flush=True)
    e,s=I[te],S[te];sc=1/np.abs(e['w']*s.N).mean();L=I[tr]
    def book(q): y=s.net(band(hold_(e['a'],e['z'],q*e['sd']/s.N[e['a']],len(s.x))*sc,s.N,s.st,s.b,.25));return y
    def size(f,X0,X1): p0=np.sort(f.predict(X0));p=f.predict(X1);F=np.searchsorted(p0,p)/len(p0);return 2*F,(F>.9)*10.
    def show(n,q):
        y=book(q);wn=e['r']>0;return dict(名=n,損益=sr(s,y),量の平均=round(float(q.mean()),2),勝ちの量=round(float(q[wn].mean()/max(q.mean(),1e-9)),3),負けの量=round(float(q[~wn].mean()/max(q.mean(),1e-9)),3),一回=round(float((q*e['r']).sum()/max(q.sum(),1e-9)),4))
    base=show('同じ量',np.ones(len(e['a'])));b0=base['損益'][-1];print(base,flush=True);y0=book(np.ones(len(e['a'])))
    yl=L['r'].copy()
    if plant: h=L['D']['分|直前30分の値幅÷同じ時刻の普段'];yl+=np.where(h[L['a']]>1.3,.1,0.);e['r']=e['r']+np.where(e['D']['分|直前30分の値幅÷同じ時刻の普段'][e['a']]>1.3,.1,0.)
    X=X_(L['D'],L['g'],L['a'],L['k'],L['ag'],ALL);Xt=X_(e['D'],e['g'],e['a'],e['k'],e['ag'],ALL);f=fit(X,yl,0);q1,q2=size(f,X,Xt);o=[show('学んだ量',q1),show('上位1割だけ',q2)]
    for v in o: print(v,'差',round(v['損益'][-1]-b0,3),flush=True)
    if plant: return
    be=s.beta(y0);sd0=(s.c[s.wk].std(),)
    for n,q in(('同じ量',None),('学んだ量',q1),('上位1割',q2)):
        y=y0 if q is None else book(q);print('候補2に足した差',n,round(s.gain(y,(s.c[s.wk].std(),y[s.wk].std())),3),'候補2との相関',round(float(np.corrcoef(s.c[s.wk],y[s.wk])[0,1]),2))
    for G_ in ALL: 
        A0,A1=X_(L['D'],L['g'],L['a'],L['k'],L['ag'],[G_]),X_(e['D'],e['g'],e['a'],e['k'],e['ag'],[G_]);v=show('材料 '+G_,size(fit(A0,yl,0),A0,A1)[0]);print(v,'差',round(v['損益'][-1]-b0,3),flush=True)
    # 候補2の量: 4時間ごとに、次の4時間の損益(値幅の倍数)を学ぶ
    def c2(s_,I_,lab):
        n=len(s_.x);blk=np.flatnonzero(np.r_[True,s_.ms[1:]//14400000!=s_.ms[:-1]//14400000]);blk=blk[(s_.N[blk]>0)&(s_.c2[blk]!=0)];w=s_.c2;u=w*s_.dO-np.where(w>0,w*s_.fin,0);c=np.cumsum(np.r_[0.,u]);en=np.minimum(blk+8,n);y=(c[en]-c[blk])/np.maximum(np.abs(w[blk])*s_.N[blk],.2)
        C=[(w*s_.N)[blk]]+[z for G_ in ALL[:-1] for m in I_['g'][G_] for z in ([I_['D'][m][blk]]+([I_['D'][m][blk]*np.sign(w[blk])] if SIGN(m) else []))];return blk,np.stack(C,1).astype('f4'),y
    def c2size(blk,q): m=np.ones(len(s.x));m[:]=np.nan;m[blk]=q;import pandas as pd;return s.net(band(s.c2*pd.Series(m).ffill(limit=12).fillna(1).values,s.N,s.st,s.b,.1))
    B0,Z0,T0=c2(S[tr],L,0);B1,Z1,T1=c2(s,e,0);cb=s.whole(c2size(B1,np.ones(len(B1))));g0=fit(Z0,T0,0);qa,_=size(g0,Z0,Z1);yc=c2size(B1,qa);print('候補2の量 元',sr(s,c2size(B1,np.ones(len(B1)))),'学んだ量',sr(s,yc),'差',round(s.whole(yc)-cb,3),flush=True);dc=s.whole(yc)-cb
    N=[]
    for i in range(1,21):
        S[tr].world(i);h=fit(X,relabel(S[tr],L['a'],L['z'],L['k']),i);r1,r2=size(h,X,Xt);_,_,t=c2(S[tr],L,0);N.append((s.whole(book(r1))-b0,s.whole(book(r2))-b0,s.whole(c2size(B1,size(fit(Z0,t,i),Z0,Z1)[0]))-cb))
    N=np.array(N);d=(o[0]['損益'][-1]-b0,o[1]['損益'][-1]-b0,dc)
    for j,n in enumerate(('学んだ量','上位1割','候補2の量')): print('入れ替えた世界',n,'本物',round(d[j],3),'中央',round(float(np.median(N[:,j])),3),'95%点',round(float(np.quantile(N[:,j],.95)),3),'位置',round(float((N[:,j]<d[j]).mean()*100),1))
if __name__=='__main__': main(sys.argv[1],sys.argv[2:]==['plant'])
